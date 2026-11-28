"""
Regimecast: HMM-based market regime detection + regime-conditional trading strategy.

Pipeline:
1. Pull real daily price data (yfinance) for a liquid index/ETF (default SPY),
   falling back to realistic synthetic regime-switching data if network/yfinance fails.
2. Build features: daily log returns, rolling realized volatility.
3. Fit a Gaussian HMM (hmmlearn) with N_STATES hidden regimes on (return, vol) features.
4. Decode the most likely regime path (Viterbi).
5. Label regimes by their mean return / vol (bull / bear / choppy).
6. Build a regime-conditional strategy: long when decoded regime is "bull",
   flat in "bear", half-size in "choppy". Compare against buy-and-hold.
7. Report Sharpe, CAGR, max drawdown, hit rate for both.

Run: python regimecast.py
"""
import sys
import numpy as np
import pandas as pd

np.random.seed(42)

TICKER = "SPY"
N_STATES = 3
TRADING_DAYS = 252


def fetch_price_series(ticker=TICKER, period="8y"):
    try:
        import yfinance as yf
        df = yf.download(ticker, period=period, progress=False, auto_adjust=True)
        if df is None or len(df) < 500:
            raise ValueError("insufficient data from yfinance")
        close = df["Close"]
        if isinstance(close, pd.DataFrame):
            close = close.iloc[:, 0]
        close = close.dropna()
        close.name = "close"
        print(f"[data] Pulled {len(close)} real daily bars for {ticker} from yfinance.")
        return close, True
    except Exception as e:
        print(f"[data] yfinance failed ({e}); falling back to synthetic regime-switching data.")
        return synthetic_price_series(), False


def synthetic_price_series(n=2000):
    """Realistic synthetic price series with 3 latent regimes (Markov-switching)."""
    # Transition matrix: sticky regimes
    P = np.array([
        [0.985, 0.010, 0.005],   # bull
        [0.02, 0.96, 0.02],      # bear
        [0.02, 0.02, 0.96],      # choppy
    ])
    mu = np.array([0.0007, -0.0012, 0.0001])
    sigma = np.array([0.008, 0.022, 0.013])

    state = 0
    states = np.zeros(n, dtype=int)
    rets = np.zeros(n)
    for t in range(n):
        states[t] = state
        rets[t] = np.random.normal(mu[state], sigma[state])
        state = np.random.choice(3, p=P[state])

    dates = pd.bdate_range("2017-01-02", periods=n)
    price = 100 * np.exp(np.cumsum(rets))
    s = pd.Series(price, index=dates, name="close")
    return s


def build_features(close):
    log_ret = np.log(close).diff().dropna()
    vol = log_ret.rolling(10).std()
    feat = pd.DataFrame({"ret": log_ret, "vol": vol}).dropna()
    return feat


def fit_hmm(feat, n_states=N_STATES):
    from hmmlearn.hmm import GaussianHMM
    X = feat[["ret", "vol"]].values
    best_model, best_score = None, -np.inf
    for seed in range(5):
        model = GaussianHMM(n_components=n_states, covariance_type="full",
                             n_iter=500, random_state=seed)
        model.fit(X)
        score = model.score(X)
        if score > best_score:
            best_score, best_model = score, model
    hidden_states = best_model.predict(X)
    return best_model, hidden_states


def label_regimes(model, feat, hidden_states):
    means = model.means_[:, 0]  # mean return per state
    vols = feat["vol"].groupby(hidden_states).mean()
    order = np.argsort(means)  # ascending return
    bear_state = order[0]
    bull_state = order[-1]
    choppy_state = order[1]
    label_map = {bull_state: "bull", bear_state: "bear", choppy_state: "choppy"}
    labels = pd.Series(hidden_states, index=feat.index).map(label_map)
    return labels, label_map


def perf_stats(returns, label=""):
    returns = returns.dropna()
    ann_ret = returns.mean() * TRADING_DAYS
    ann_vol = returns.std() * np.sqrt(TRADING_DAYS)
    sharpe = ann_ret / ann_vol if ann_vol > 0 else np.nan
    equity = (1 + returns).cumprod()
    n_years = len(returns) / TRADING_DAYS
    cagr = equity.iloc[-1] ** (1 / n_years) - 1 if n_years > 0 else np.nan
    running_max = equity.cummax()
    dd = (equity / running_max - 1)
    max_dd = dd.min()
    hit_rate = (returns > 0).mean()
    return {
        "label": label,
        "CAGR": cagr,
        "AnnVol": ann_vol,
        "Sharpe": sharpe,
        "MaxDD": max_dd,
        "HitRate": hit_rate,
        "FinalEquity": equity.iloc[-1],
    }


def run_backtest(feat, labels):
    ret = feat["ret"]
    # Regime-conditional strategy weights, applied NEXT day (avoid lookahead)
    weight_map = {"bull": 1.0, "choppy": 0.5, "bear": 0.0}
    weights = labels.map(weight_map).shift(1).fillna(0)
    strat_ret = weights * ret
    bh_stats = perf_stats(ret, "Buy & Hold")
    strat_stats = perf_stats(strat_ret, "Regime-Conditional")
    return bh_stats, strat_stats, strat_ret


def print_table(stats_list):
    df = pd.DataFrame(stats_list).set_index("label")
    df["CAGR"] = (df["CAGR"] * 100).round(2).astype(str) + "%"
    df["AnnVol"] = (df["AnnVol"] * 100).round(2).astype(str) + "%"
    df["MaxDD"] = (df["MaxDD"] * 100).round(2).astype(str) + "%"
    df["HitRate"] = (df["HitRate"] * 100).round(2).astype(str) + "%"
    df["Sharpe"] = df["Sharpe"].round(3)
    df["FinalEquity"] = df["FinalEquity"].round(3)
    print(df.to_string())


def main():
    close, is_real = fetch_price_series()
    feat = build_features(close)
    print(f"[features] {len(feat)} daily observations, features = returns + 10d realized vol")

    model, hidden_states = fit_hmm(feat)
    labels, label_map = label_regimes(model, feat, hidden_states)

    print("\n[HMM] Converged log-likelihood:", round(model.score(feat[["ret", "vol"]].values), 2))
    print("[HMM] State -> label mapping (by mean daily return):")
    for state, lab in sorted(label_map.items(), key=lambda x: x[1]):
        m = model.means_[state]
        print(f"  state {state} -> {lab:7s} | mean daily ret={m[0]:+.5f}, mean vol feat={m[1]:.5f}")

    print("\n[regimes] Time spent in each regime:")
    print((labels.value_counts(normalize=True) * 100).round(1).astype(str) + "%")

    bh_stats, strat_stats, strat_ret = run_backtest(feat, labels)

    print("\n[backtest] Performance comparison (annualized):")
    print_table([bh_stats, strat_stats])

    print(f"\n[data source] {'REAL yfinance data' if is_real else 'synthetic regime-switching data'} used for this run.")

    # Save regime-labeled series for inspection
    out = pd.DataFrame({"price": close.reindex(feat.index), "ret": feat["ret"], "regime": labels})
    out.to_csv("regime_output.csv")
    print("[output] Saved per-day regime labels to regime_output.csv")


if __name__ == "__main__":
    main()
