# Input data

The market data used in the thesis is licensed (EPEX SPOT, EEX), so it is not in
this repository. Put the files below in this folder with exactly these names and
sub-folders; `data.check_data_files()` (first cell of the notebook) lists what is
found and what is missing.

```
data/
├── power_spot_prices.csv
├── TTF EU.csv
├── ETS.csv
├── ID/
│   └── ID1_DE_2025.csv
└── CSS Germany Evolution/
    ├── DE_Peak_Quarter_CSS.csv
    ├── css_2025.csv
    └── css_2024.csv          # only needed to re-run the Monte Carlo
```

| File | Content | Format |
|---|---|---|
| `power_spot_prices.csv` | EPEX day-ahead price, Germany (EUR/MWh) | first column timestamp, column `DE_B`; hourly or 15-min (resampled to hourly) |
| `ID/ID1_DE_2025.csv` | EPEX intraday ID1 index, Germany (EUR/MWh) | first column timestamp, column `DE_ID1_B`; 15-min (resampled to hourly) |
| `TTF EU.csv` | Dutch TTF natural gas, front month (EUR/MWh) | Investing.com export: `Date` (MM/DD/YYYY), `Price`, … |
| `ETS.csv` | EU ETS allowance price (EUR/t) | one title row, then `Date`, `Primary Market`, `Secondary Market`, … |
| `CSS Germany Evolution/DE_Peak_Quarter_CSS.csv` | Daily settlement of the German **peak** clean-spark-spread for quarterly contracts (EUR/MWh) | first column date, columns `DE_Q0{q}{year}_P`, e.g. `DE_Q012025_P` |
| `CSS Germany Evolution/css_{year}.csv` | Same, for monthly contracts | first column date, columns `DE_M{mm}{year}_P`, e.g. `DE_M052025_P` |

Forward CSS are in the futures convention used throughout the code:
`CSS = power − gas / 0.50 − 0.185 · carbon`.

To run another delivery year, set `config.DELIVERY_YEAR` and supply the matching
`ID1_DE_{year}.csv`, `css_{year}.csv` and quarterly columns.
