# Reproducing the results

```bash
pip install -r requirements.txt
python run.py            # reads ../data/weekly_prices_2020_2023.csv, writes results/var_es_results.json
python make_figures.py   # writes results/figures/
```

`run.py` covers descriptive statistics and tests, GARCH(1,1)-t estimation, VaR and ES under four methods, bootstrap intervals (10,000 draws, seed 2023), 102 rolling out-of-sample forecasts per series, Kupiec and Christoffersen tests, exact power of the Kupiec test, and quantile and joint VaR–ES losses with Diebold–Mariano tests.
