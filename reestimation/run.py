"""Value at Risk and Expected Shortfall for four Vietnamese bank stocks, 2020-2023.

Usage: python run.py [--data ../data/weekly_prices_2020_2023.csv] [--out results]

Conventions: log returns in % per week, losses reported as positive numbers,
equal-weight portfolio = average of the four log returns (weekly rebalancing).
"""
from __future__ import annotations

import os
import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from arch import arch_model
from scipy import stats
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch

TICKERS = ["ACB", "HDB", "BID", "TCB"]
LEVELS = (0.90, 0.95, 0.975, 0.99)
WINDOW = 104          # weeks used in each rolling re-estimation
LAMBDA = 0.94         # RiskMetrics decay
SEED = 2023


# ---------------------------------------------------------------- data
def load_returns(path: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not os.path.exists(path):
        raise SystemExit(f"{path} not found. The price data are not distributed: see data/README.md")
    prices = pd.read_csv(path, parse_dates=["date"]).set_index("date").sort_index()
    if prices.index.has_duplicates or prices[TICKERS].isna().any().any() or (prices[TICKERS] <= 0).any().any():
        raise ValueError("prices must be positive, complete and unique by date")
    ret = 100 * np.log(prices[TICKERS]).diff().dropna()
    ret["PORT"] = ret[TICKERS].mean(axis=1)
    return prices, ret


# ---------------------------------------------------------------- VaR / ES
def var_es_normal(r: np.ndarray, c: float) -> tuple[float, float]:
    mu, sd, z = r.mean(), r.std(ddof=1), stats.norm.ppf(c)
    return -mu + z * sd, -mu + sd * stats.norm.pdf(z) / (1 - c)


def var_es_hist(r: np.ndarray, c: float) -> tuple[float, float]:
    q = np.quantile(r, 1 - c)
    return -q, -r[r <= q].mean()


def var_es_t(r: np.ndarray, c: float, params=None) -> tuple[float, float, float]:
    nu, loc, scale = params or stats.t.fit(r)
    q = stats.t.ppf(1 - c, nu)
    es = -loc + scale * stats.t.pdf(q, nu) / (1 - c) * (nu + q * q) / (nu - 1)
    return -loc - scale * q, es, nu


def fit_garch(r: np.ndarray, dist: str = "t", p: int = 1, q: int = 1):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return arch_model(r, mean="Constant", vol="GARCH", p=p, q=q, dist=dist).fit(disp="off")


def ewma_sigma(r: np.ndarray, lam: float = LAMBDA) -> np.ndarray:
    h = np.empty(len(r)); h[0] = r[:20].var(ddof=1)
    for i in range(1, len(r)):
        h[i] = lam * h[i - 1] + (1 - lam) * r[i - 1] ** 2
    return np.sqrt(h)


# ---------------------------------------------------------------- backtests
def _ll(x: int, n: int, p: float) -> float:
    return (x * np.log(p) if x else 0.0) + ((n - x) * np.log(1 - p) if n > x else 0.0)


def coverage_tests(viol: np.ndarray, p: float) -> dict:
    """Kupiec (1995) unconditional and Christoffersen (1998) independence / joint tests."""
    n, x = len(viol), int(viol.sum())
    lu = -2 * (_ll(x, n, p) - _ll(x, n, x / n)) if 0 < x < n else -2 * _ll(x, n, p)
    a, b = viol[:-1], viol[1:]
    n00, n01 = int(((a == 0) & (b == 0)).sum()), int(((a == 0) & (b == 1)).sum())
    n10, n11 = int(((a == 1) & (b == 0)).sum()), int(((a == 1) & (b == 1)).sum())
    pooled = (n01 + n11) / (n - 1)
    ll1 = _ll(n01, n00 + n01, n01 / max(n00 + n01, 1)) + (_ll(n11, n10 + n11, n11 / (n10 + n11)) if n10 + n11 else 0)
    li = max(-2 * (_ll(n01 + n11, n - 1, pooled) - ll1), 0.0)
    return {"x": x, "n": n, "expected": n * p, "p_uc": float(stats.chi2.sf(lu, 1)),
            "p_ind": float(stats.chi2.sf(li, 1)), "p_cc": float(stats.chi2.sf(lu + li, 2))}


def tick_loss(r: np.ndarray, var: np.ndarray, p: float) -> np.ndarray:
    """Quantile (tick) loss of the p-quantile forecast q = -VaR; lower is better."""
    u = r + var
    return (p - (u < 0)) * u


def fz0_loss(r: np.ndarray, var: np.ndarray, es: np.ndarray, p: float) -> np.ndarray:
    """Joint VaR-ES loss of Patton, Ziegel and Chen (2019), with v = -VaR and e = -ES."""
    v, e = -var, -es
    return -1.0 * (r <= v) * (v - r) / (p * e) + v / e + np.log(-e) - 1


def diebold_mariano(d: np.ndarray) -> dict:
    """One-step DM test with the Harvey-Leybourne-Newbold correction (t with n-1 df)."""
    n = len(d); s = d.std(ddof=0) / np.sqrt(n)
    t = d.mean() / s * np.sqrt((n - 1) / n)
    return {"t": float(t), "p": float(2 * stats.t.sf(abs(t), n - 1))}


def rolling_forecasts(r: np.ndarray) -> dict:
    n = len(r) - WINDOW
    out = {m: {c: {"var": np.empty(n), "es": np.empty(n)} for c in (0.95, 0.99)} for m in ("norm", "hs", "garch")}
    for i in range(n):
        w = r[i:i + WINDOW]
        fit = fit_garch(w)
        s = float(np.sqrt(fit.forecast(horizon=1).variance.values[-1, 0]))
        mu, nu = fit.params["mu"], fit.params["nu"]
        k = np.sqrt((nu - 2) / nu)
        for c in (0.95, 0.99):
            out["norm"][c]["var"][i], out["norm"][c]["es"][i] = var_es_normal(w, c)
            out["hs"][c]["var"][i], out["hs"][c]["es"][i] = var_es_hist(w, c)
            out["garch"][c]["var"][i], out["garch"][c]["es"][i], _ = var_es_t(w, c, (nu, mu, s * k))
    return out


def kupiec_power(n: int, p: float, true_p: float, alpha: float = 0.05) -> float:
    """Exact probability that the Kupiec test rejects at `alpha` when the violation rate is `true_p`."""
    rej = [x for x in range(n + 1)
           if stats.chi2.sf(-2 * (_ll(x, n, p) - (_ll(x, n, x / n) if 0 < x < n else 0)), 1) < alpha]
    return float(stats.binom.pmf(rej, n, true_p).sum())


def bootstrap_ci(r: np.ndarray, c: float, draws: int = 10_000) -> dict:
    rng = np.random.default_rng(SEED)
    x = np.sort(r[rng.integers(0, len(r), (draws, len(r)))], axis=1)
    q = np.quantile(x, 1 - c, axis=1)
    mask = x <= q[:, None]
    es = -(x * mask).sum(1) / mask.sum(1)
    mu, sd, z = x.mean(1), x.std(1, ddof=1), stats.norm.ppf(c)
    ci = lambda v: [float(a) for a in np.percentile(v, [2.5, 97.5])]
    return {"hs_var": ci(-q), "hs_es": ci(es), "norm_var": ci(-mu + z * sd),
            "norm_es": ci(-mu + sd * stats.norm.pdf(z) / (1 - c)), "es_ratio": ci(es / (-mu + sd * stats.norm.pdf(z) / (1 - c)))}


# ---------------------------------------------------------------- main
def main(data: str, out: str) -> None:
    prices, ret = load_returns(data)
    cols = TICKERS + ["PORT"]
    res: dict = {"n": len(ret), "first": str(ret.index[0].date()), "last": str(ret.index[-1].date())}

    res["desc"], res["tab"], res["garch"], res["boot"] = {}, {}, {}, {}
    for k in cols:
        r = ret[k].to_numpy(); sd = r.std(ddof=1)
        jb = stats.jarque_bera(r)
        res["desc"][k] = {
            "mean": r.mean(), "sd": sd, "skew": stats.skew(r, bias=False), "exkurt": stats.kurtosis(r, bias=False),
            "min": r.min(), "min_date": str(ret[k].idxmin().date()), "max": r.max(), "max_date": str(ret[k].idxmax().date()),
            "jb": jb.statistic, "jb_p": jb.pvalue,
            "lb10_p": float(acorr_ljungbox(r, [10]).lb_pvalue.iloc[0]),
            "arch_lm5_p": float(het_arch(r - r.mean(), nlags=5, result_object=False)[1]),
            "below_2sd": int((r < r.mean() - 2 * sd).sum()), "below_3sd": int((r < r.mean() - 3 * sd).sum()),
        }
        if k != "PORT":
            lvl = prices[k] / prices[k].cummax() - 1
            res["desc"][k]["max_drawdown"] = 100 * float(lvl.min())
        gt, gn, ar = fit_garch(r), fit_garch(r, "normal"), fit_garch(r, "normal", 1, 0)
        s = np.asarray(gt.conditional_volatility); z = (r - gt.params["mu"]) / s
        fc = float(np.sqrt(gt.forecast(horizon=1).variance.values[-1, 0]))
        ew = ewma_sigma(r)
        ql = lambda h: float(np.mean(np.log(h) + r ** 2 / h))
        a, b = gt.params["alpha[1]"], gt.params["beta[1]"]
        res["garch"][k] = {"mu": gt.params["mu"], "omega": gt.params["omega"], "alpha": a, "beta": b, "nu": gt.params["nu"],
                           "persistence": a + b, "p_alpha": gt.pvalues["alpha[1]"], "aic_t": gt.aic, "aic_normal": gn.aic,
                           "aic_arch1": ar.aic, "sigma_next": fc,
                           "qlike": {"garch": ql(s ** 2), "arch": ql(np.asarray(ar.conditional_volatility) ** 2), "ewma": ql(ew ** 2)}}
        res["tab"][k] = {}
        par = stats.t.fit(r)
        for c in LEVELS:
            nv, ne = var_es_normal(r, c); hv, he = var_es_hist(r, c); tv, te, nu = var_es_t(r, c, par)
            qz = np.quantile(z, 1 - c)
            res["tab"][k][str(c)] = {"normal": [nv, ne], "hist": [hv, he], "t": [tv, te], "nu": nu,
                                     "fhs": [-gt.params["mu"] - fc * qz, -gt.params["mu"] - fc * z[z <= qz].mean()]}
        res["boot"][k] = {str(c): bootstrap_ci(r, c) for c in (0.95, 0.99)}

    cov = ret[TICKERS].cov().to_numpy(); w = np.full(4, 0.25); sp = float(np.sqrt(w @ cov @ w)); sd = np.sqrt(np.diag(cov))
    res["portfolio"] = {"corr": ret[TICKERS].corr().to_numpy(), "sd": sp, "avg_sd": float(w @ sd),
                        "div_ratio": float(w @ sd) / sp, "risk_share": w * (cov @ w) / sp ** 2}

    res["backtest"], pooled = {}, {}
    for k in cols:
        r = ret[k].to_numpy(); f = rolling_forecasts(r); y = r[WINDOW:]
        res["backtest"][k] = {}
        for c in (0.95, 0.99):
            p = 1 - c; cell = {}
            for m in f:
                v, e = f[m][c]["var"], f[m][c]["es"]; hit = (y < -v).astype(int)
                cell[m] = coverage_tests(hit, p) | {
                    "tick": float(tick_loss(y, v, p).mean()), "fz0": float(fz0_loss(y, v, e, p).mean()),
                    "mean_var": float(v.mean()), "es_forecast_on_hits": float(e[hit == 1].mean()) if hit.any() else None,
                    "loss_on_hits": float(-y[hit == 1].mean()) if hit.any() else None}
                pooled.setdefault((c, m), []).append(tick_loss(y, v, p))
            for m in ("hs", "garch"):
                cell[m]["dm_vs_normal"] = diebold_mariano(tick_loss(y, f[m][c]["var"], p) - tick_loss(y, f["norm"][c]["var"], p))
                cell[m]["dm_fz0_vs_normal"] = diebold_mariano(
                    fz0_loss(y, f[m][c]["var"], f[m][c]["es"], p) - fz0_loss(y, f["norm"][c]["var"], f["norm"][c]["es"], p))
            res["backtest"][k][str(c)] = cell
    n = len(ret) - WINDOW
    res["power"] = {"n": n, "p01_true02": kupiec_power(n, .01, .02), "p01_true03": kupiec_power(n, .01, .03),
                    "p05_true10": kupiec_power(n, .05, .10), "size01": kupiec_power(n, .01, .01), "size05": kupiec_power(n, .05, .05)}

    # does a high EWMA volatility state signal a riskier next week?
    # (the first 20 weeks, used to initialise the EWMA recursion, are excluded)
    r = ret["PORT"].to_numpy(); s = ewma_sigma(r)[20:]; r = r[20:]; hi = s > np.median(s)
    lev = stats.levene(r[hi], r[~hi], center="median")
    res["regime"] = {"sd_high": r[hi].std(ddof=1), "sd_low": r[~hi].std(ddof=1), "levene_p": lev.pvalue,
                     "worst10_in_high": int(hi[np.argsort(r)[:10]].sum())}

    def conv(o):
        if isinstance(o, dict): return {k: conv(v) for k, v in o.items()}
        if isinstance(o, (list, tuple, np.ndarray)): return [conv(v) for v in o]
        if isinstance(o, (bool, np.bool_)): return bool(o)
        return round(float(o), 6) if isinstance(o, (float, np.floating)) else int(o) if isinstance(o, np.integer) else o

    Path(out).mkdir(parents=True, exist_ok=True)
    Path(out, "var_es_results.json").write_text(json.dumps(conv(res), indent=1), encoding="utf-8")
    print("written", Path(out, "var_es_results.json"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="../data/weekly_prices_2020_2023.csv"); ap.add_argument("--out", default="results")
    a = ap.parse_args(); main(a.data, a.out)
