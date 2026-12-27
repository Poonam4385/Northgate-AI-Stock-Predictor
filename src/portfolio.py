import numpy as np
import pandas as pd

from scipy.optimize import minimize
from sklearn.covariance import LedoitWolf

from src import financial_math as fm


def estimate_moments(history, forecast, alpha=0.20):
    # Blend historical returns with model-predicted returns.
    mu = 252 * (
        (1 - alpha) * history.mean().to_numpy()
        + alpha * np.expm1(forecast)
    )

    cov = LedoitWolf().fit(history).covariance_ * 252

    return mu, cov


def portfolio_statistics(w, mu, cov, rf=0.04):
    expected = w @ mu
    volatility = np.sqrt(w @ cov @ w)

    sharpe = (expected - rf) / max(volatility, 1e-12)

    return expected, volatility, sharpe


def optimize_portfolio(mu, cov, cap=0.30, rf=0.04,
                       objective="sharpe", target=None, initial=None):

    n = len(mu)

    if n * cap < 1:
        raise ValueError("Infeasible portfolio weight constraint.")

    constraints = [
        {"type": "eq", "fun": lambda w: w.sum() - 1}
    ]

    if target is not None:
        constraints.append({
            "type": "eq",
            "fun": lambda w: w @ mu - target
        })

    def loss(w):
        if objective == "variance":
            return w @ cov @ w
        return -portfolio_statistics(w, mu, cov, rf)[2]

    result = minimize(
        loss,
        np.repeat(1 / n, n) if initial is None else initial,
        method="SLSQP",
        bounds=[(0, cap)] * n,
        constraints=constraints,
        options={"maxiter": 500, "ftol": 1e-10}
    )

    if not result.success:
        raise RuntimeError(result.message)

    return result.x


def efficient_frontier(mu, cov, cap, rf, points=30):

    minimum = optimize_portfolio(
        mu, cov, cap, rf, objective="variance"
    )

    maximum = np.zeros(len(mu))

    for i in np.argsort(-mu):
        maximum[i] = min(cap, max(0, 1 - maximum.sum()))

    rows = []

    for f in np.linspace(0, 1, points):

        initial = (1 - f) * minimum + f * maximum

        w = initial if f in (0, 1) else optimize_portfolio(
            mu, cov, cap, rf,
            objective="variance",
            target=initial @ mu,
            initial=initial
        )

        rows.append(portfolio_statistics(w, mu, cov, rf))

    return pd.DataFrame(
        rows, columns=["Expected_Return", "Volatility", "Sharpe"]
    )


def monte_carlo(mu, cov, cap, rf, simulations, seed):

    rng = np.random.default_rng(seed)
    accepted = []

    while sum(len(x) for x in accepted) < simulations:

        w = rng.dirichlet(np.ones(len(mu)), size=max(5000, simulations))

        accepted.append(w[w.max(axis=1) <= cap])

    weights = np.concatenate(accepted)[:simulations]

    expected = weights @ mu

    volatility = np.sqrt(
        np.einsum("ij,jk,ik->i", weights, cov, weights)
    )

    return pd.DataFrame({
        "Expected_Return": expected,
        "Volatility": volatility,
        "Sharpe": (expected - rf) / volatility
    })


def run_portfolio(cleaned, signals, cfg, root,
                  rf=0.04, alpha=0.20, cost_bps=10):

    tickers = cfg["tickers"]
    cap = cfg["portfolio"]["max_weight"]
    simulations = cfg["portfolio"]["simulations"]

    prices = cleaned.pivot(
        index="Date", columns="Ticker", values="Adj Close"
    ).sort_index()

    returns = prices.pct_change(fill_method=None).dropna()

    signal = signals.pivot(
        index="Date", columns="Ticker", values="Predicted_Return"
    )[tickers].sort_index()

    targets = signals.groupby("Date")["Target_Date"].first()

    assert signal.notna().all().all()

    strategies = ["Max_Sharpe", "Min_Variance", "Equal_Weight"]

    books = {s: np.zeros(len(tickers)) for s in strategies}

    equal = np.repeat(1 / len(tickers), len(tickers))

    records, trades = [], []
    previous_month = None

    for date, forecast in signal.iterrows():

        history = returns.loc[:date, tickers].tail(252)

        assert len(history) == 252

        target = pd.Timestamp(targets.loc[date])

        assert target == prices.index[
            prices.index.get_loc(date) + 1
        ]

        actual = returns.loc[target, tickers].to_numpy()

        rebalance = date.to_period("M") != previous_month

        allocations = {}

        if rebalance:
            mu, cov = estimate_moments(
                history, forecast.to_numpy(), alpha
            )

            allocations = {
                "Max_Sharpe": optimize_portfolio(mu, cov, cap, rf),
                "Min_Variance": optimize_portfolio(
                    mu, cov, cap, rf, objective="variance"
                ),
                "Equal_Weight": equal
            }

        row = {
            "Date": target,
            "Signal_Date": date,
            "Benchmark": returns.loc[target, cfg["benchmark"]]
        }

        for strategy in strategies:

            w = books[strategy]
            fee = 0.0

            if rebalance:
                new = allocations[strategy]

                turnover = np.abs(new - w)

                fee = turnover.sum() * cost_bps / 10000

                trades.extend({
                    "Date": date,
                    "Strategy": strategy,
                    "Ticker": ticker,
                    "Weight": weight,
                    "Traded_Fraction": traded
                } for ticker, weight, traded in zip(
                    tickers, new, turnover
                ))

                w = new

            gross = w @ actual

            row[strategy] = (1 - fee) * (1 + gross) - 1

            # Allow portfolio weights to drift between rebalances.
            books[strategy] = w * (1 + actual) / (1 + gross)

        records.append(row)
        previous_month = date.to_period("M")

    backtest = pd.DataFrame(records)
    rebalances = pd.DataFrame(trades)

    metrics = pd.DataFrame({
        s: fm.performance(backtest[s], backtest["Benchmark"], rf=rf)
        for s in strategies + ["Benchmark"]
    }).T

    for strategy in metrics.index:

        ci = fm.bootstrap_sharpe(
            backtest[strategy].to_numpy(), rf=rf
        )

        metrics.loc[strategy, "Sharpe_CI_Lower"] = ci[0]
        metrics.loc[strategy, "Sharpe_CI_Upper"] = ci[1]

        backtest[f"NAV_{strategy}"] = (
            1 + backtest[strategy]
        ).cumprod()

    # Final historical portfolio snapshot.
    date = signal.index[-1]

    history = returns.loc[:date, tickers].tail(252)

    mu, cov = estimate_moments(
        history, signal.iloc[-1].to_numpy(), alpha
    )

    weights = pd.DataFrame({
        "Ticker": tickers,
        "Max_Sharpe": optimize_portfolio(mu, cov, cap, rf),
        "Min_Variance": optimize_portfolio(
            mu, cov, cap, rf, objective="variance"
        ),
        "Equal_Weight": equal,
        "Expected_Return_%": mu * 100,
        "Annual_Volatility_%": np.sqrt(np.diag(cov)) * 100
    })

    frontier = efficient_frontier(mu, cov, cap, rf)

    simulated = monte_carlo(
        mu, cov, cap, rf, simulations, cfg["seed"]
    )

    weights.to_csv(root / "reports/portfolio_weights.csv", index=False)

    metrics.to_csv(root / "reports/portfolio_backtest_metrics.csv")

    frontier.to_csv(root / "reports/portfolio_frontier.csv", index=False)

    rebalances.to_csv(
        root / "reports/portfolio_rebalances.csv", index=False
    )

    backtest.to_parquet(
        root / "data/processed/portfolio_backtest.parquet", index=False
    )

    simulated.to_parquet(
        root / "data/processed/portfolio_monte_carlo.parquet", index=False
    )

    return weights, frontier, simulated, backtest, metrics, rebalances