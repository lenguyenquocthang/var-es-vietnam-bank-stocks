# Tail Risk of Vietnamese Bank Stocks: VaR and Expected Shortfall, 2020–2023

One-week Value at Risk (VaR) and Expected Shortfall (ES) for **ACB, HDB, BID, TCB and an equal-weight portfolio (206 weekly returns, 2020–2023)**: four estimation methods, bootstrap intervals and out-of-sample tests. Group study; part of my [quant portfolio](https://github.com/lenguyenquocthang/quant-portfolio).

**Pages:** [Landing](https://lenguyenquocthang.github.io/var-es-vietnam-bank-stocks/) · [Scroll presentation](https://lenguyenquocthang.github.io/var-es-vietnam-bank-stocks/presentation/) · [Research report](https://lenguyenquocthang.github.io/var-es-vietnam-bank-stocks/report/)

## Method

$$\mathrm{VaR}_c=-F^{-1}(1-c),\qquad \mathrm{ES}_c=-\frac{1}{1-c}\int_0^{1-c}F^{-1}(u)\,du$$

Normal, Student-t, historical simulation (HS) and filtered historical simulation (FHS, GARCH(1,1)-t). Out of sample, the normal, HS and GARCH-t models are re-estimated on a rolling window of 104 weeks for 102 one-week forecasts and tested with Kupiec and Christoffersen tests. Forecasts are compared by quantile loss with Diebold–Mariano tests.

## Main findings

| Item | Result |
|---|---|
| Distribution | Left skew and fat tails in all series; weeks below −3σ are 7–11 times the normal count |
| Volatility | No ARCH effect at weekly frequency (p from 0.14 to 0.94); Student-t improves AIC by 19–30 for three of four stocks |
| Portfolio VaR 95% | 6.49% (normal), 5.80% (Student-t), 4.93% (FHS), 5.71% (HS) |
| Portfolio VaR 99% | 9.27% (normal), 10.07% (Student-t), 11.97% (FHS), 13.81% (HS; 95% interval 7.5–20.1%) |
| Portfolio ES 99% | 10.66% (normal), 13.56% (Student-t), 13.24% (FHS), 16.39% (HS) |
| Coverage tests | 2 of 30 cases rejected (5 series × 3 models × 2 confidence levels): HS at 99% for ACB and HDB, p = 0.024 |
| Forecast comparison | One of 20 differences from the normal survives Bonferroni: HS for the portfolio at 95% (p = 0.002) |
| Severity | In 26 of 30 cases the average loss in weeks beyond VaR exceeds the ES forecast |
| Diversification | Portfolio σ 4.08% against an average of 4.78%; ratio 1.17 |

## Limitations

The 1% tail holds 3 observations; the Kupiec test at 99% detects a true violation rate of 3% only about 37% of the time; the 30 cases are correlated; the portfolio assumes weekly rebalancing without transaction costs.

## Repository

| Path | Content |
|---|---|
| `presentation/` | Scroll presentation (VI/EN, light/dark) |
| `report/` | Research report (VI/EN) |
| `data/` | How to obtain the data (files not included) |
| `code/` | Python code, results (JSON) and figure |
| `SUMMARY.md` | One-page summary |

Save the data file in `data/` first (see `data/README.md`), then:

```bash
cd code && pip install -r requirements.txt
python run.py
python make_figures.py
```

The MIT licence covers the code and text only. Price data belong to their providers and are not included; see `data/README.md`.

Academic analysis, not investment advice.
