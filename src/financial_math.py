import numpy as np
from scipy.stats import t


def simple_returns(prices):
    p = np.asarray(prices, dtype=float)
    return p[1:] / p[:-1] - 1


def log_returns(prices):
    p = np.asarray(prices, dtype=float)
    return np.log(p[1:] / p[:-1])


def covariance(returns):
    x = np.asarray(returns, dtype=float)
    centered = x - x.mean(axis=0)
    return centered.T @ centered / (len(x) - 1)


def correlation(returns):
    cov = covariance(returns)
    sd = np.sqrt(np.diag(cov))
    return cov / np.outer(sd, sd)


def beta(asset, market):
    cov = covariance(np.column_stack([asset, market]))
    return cov[0, 1] / cov[1, 1]


def drawdown(returns):
    wealth = np.r_[1, np.cumprod(1 + np.asarray(returns))]
    peak = np.maximum.accumulate(wealth)
    return (wealth / peak - 1)[1:]


def mean_variance(weights, returns):
    w = np.asarray(weights)
    r = np.asarray(returns)

    expected = w @ r.mean(axis=0) * 252
    variance = w @ covariance(r) @ w * 252

    return expected, variance, np.sqrt(variance)


def performance(returns, market=None, rf=0.04):

    r = np.asarray(returns, dtype=float)
    rf_daily = (1 + rf) ** (1 / 252) - 1

    excess = r - rf_daily
    volatility = r.std(ddof=1)
    downside = np.sqrt(np.mean(np.minimum(excess, 0) ** 2))

    annual_return = np.expm1(np.log1p(r).mean() * 252)
    maximum_dd = drawdown(r).min()

    var = np.quantile(r, 0.05)
    cvar = r[r <= var].mean()

    df, loc, scale = t.fit(r)
    t_var = t.ppf(0.05, df, loc=loc, scale=scale)

    return {
        "Annual_Return_%": annual_return * 100,
        "Expected_Return_%": r.mean() * 252 * 100,
        "Daily_Variance": r.var(ddof=1),
        "Annual_Volatility_%": volatility * np.sqrt(252) * 100,
        "Sharpe": excess.mean() / volatility * np.sqrt(252),
        "Sortino": excess.mean() / downside * np.sqrt(252),
        "Max_Drawdown_%": maximum_dd * 100,
        "Calmar": annual_return / abs(maximum_dd),
        "VaR_95_%": var * 100,
        "CVaR_95_%": cvar * 100,
        "T_VaR_95_%": t_var * 100,
        "Beta": beta(r, market) if market is not None else np.nan
    }


def gradient_descent(X, y, lr=0.05, epochs=3000):

    X, y = np.asarray(X), np.asarray(y)
    n, d = X.shape

    w = np.zeros(d)
    b = 0.0
    history = []

    for i in range(epochs):

        error = X @ w + b - y

        w -= lr * (2 / n) * X.T @ error
        b -= lr * (2 / n) * error.sum()

        if i % 25 == 0:
            history.append(np.mean(error ** 2))

    return w, b, history


def bootstrap_sharpe(returns, rf=0.04, block=20,
                     simulations=500, seed=42):

    r = np.asarray(returns, dtype=float)
    rng = np.random.default_rng(seed)

    n = len(r)
    blocks = int(np.ceil(n / block))

    starts = rng.integers(0, n, size=(simulations, blocks))

    indices = (
        starts[..., None] + np.arange(block)
    ) % n

    samples = r[indices.reshape(simulations, -1)[:, :n]]

    rf_daily = (1 + rf) ** (1 / 252) - 1

    sharpe = (
        (samples.mean(axis=1) - rf_daily)
        / samples.std(axis=1, ddof=1)
        * np.sqrt(252)
    )

    return np.quantile(sharpe, [0.025, 0.975])