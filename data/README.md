# Data

The price data are **not included** in this repository, because they belong to their providers. To run the code, obtain them yourself from a source whose terms allow it and save them here as `weekly_prices_2020_2023.csv`.

| Item | Content |
|---|---|
| Series | Weekly closing prices of ACB, HDB, BID and TCB (VND, adjusted for stock dividends), 207 weeks, 2020-01-05 to 2023-12-24 |
| Source used in the study | Public market data compiled in April 2024 |
| Columns | `date,ACB,HDB,BID,TCB` |
| Format | `date` is the Sunday that starts the trading week; the week of 2022-01-30 is absent (Lunar New Year) |

A later download can differ slightly from the data used in the study because providers revise and adjust their series. The published results are in `../reestimation/results/`.
