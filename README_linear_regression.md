# Linear regression price model (James Leone)

## 1. Install
```
pip install -r requirements.txt
```

## 2. Get the data (not included: the files are several GB)
Download HMDA Snapshot loan-level data for North Carolina, South Carolina and Texas, 2021-2024,
from the FFIEC HMDA Data Browser (https://ffiec.cfpb.gov/data-browser/), one CSV per state and year.
Put them in this layout. Any name works as long as it contains `state_<XX>` and the year:

```
data/raw/NC/state_NC 2021.csv  ...  state_NC 2024.csv
data/raw/SC/state_SC 2021.csv  ...  state_SC 2024.csv
data/raw/TX/state_TX 2021.csv  ...  state_TX 2024.csv
```

## 3. Run
Folders are passed on the command line, so they can be anywhere.
```
python linear_regression_model.py all --raw data/raw --pq data/pq --out outputs
python linear_regression_model.py demographics --pq data/pq --out outputs --names lender_names.json
python slide_charts.py --out outputs
```
`all` runs prep, fit and by-year. `--names` (optional) is a JSON {LEI: name} or CSV lei,name file
used only to print lender names. Expect a few minutes per step on a laptop with 16 GB RAM.

## 4. Outputs (in `outputs/`)
| File | Used in report |
|---|---|
| slopes_results.json | Table 1 (fit, NC/SC/TX), cross-validation numbers |
| ols_coefficients.csv | Table 2 (feature effects) |
| price_results_by_year.csv | per-year results |
| demographics_results.json, price_gaps_by_group.csv | Table 3 (price gaps) |
| lender_evenness.csv, price_gaps_by_lender.csv | least-even lenders |
| slide_chart_*.png | presentation charts |

Random split seed is fixed (0), so numbers should match the report.
Code written with the help of Claude (Anthropic), as permitted by the course.
