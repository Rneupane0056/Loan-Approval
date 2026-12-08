# Mortgage approval and lender fairness (HMDA: train NC 2021-2024, test NC/SC/TX 2025)

DATA 780 final project: Roshan Neupane, Brady Middleton, James Leone, Justin Ferguson.

## Run it on a fresh computer

```bash
git clone <repo-url>
cd mortgage-fairness
pip install -r requirements.txt          # or: conda install --file requirements.txt
jupyter lab notebooks/rf_fairness_audit.ipynb    # Run All
```

That's all you need: the data are already in the repo (`data/pq/`, about 80 MB). Full run time is about 20 minutes on
2 CPU cores and less on a typical laptop. Set `quick = True` in the first code cell for a 4-minute test run.

Every figure is written to `figures/figNN_*.png` and every table to `outputs/tabNN_*.csv`. The number matches the
notebook section that makes it, so each figure in the report can be traced to one cell.

## Repository layout

```
data/pq/<STATE>/state_<STATE>_<YEAR>.parquet   home-purchase rows, project columns (committed)
data/lender_names_NC_2024.csv                  LEI -> lender name
src/prepare_data.py                            rebuilds data/pq from raw CSVs or the CFPB API
src/linear_regression_model.py                 price model (James)
notebooks/grouplogisticregression.ipynb        logistic approval model (Justin; add here; reads its own CSVs)
notebooks/rf_fairness_audit.ipynb              approval model + fairness audit (Roshan)
figures/, outputs/                             written by the notebook
EXECUTIVE_SUMMARY.md                           plain-language summary of the notebook
```

## Data: where it comes from and how it is shared

Source: HMDA Modified LAR from the CFPB HMDA Data Browser (<https://ffiec.cfpb.gov/data-browser/>). It is public
and needs no login.

The raw state-year CSVs are 100-400 MB each, so they are **not** committed (`.gitignore` blocks `data/raw/`).
`src/prepare_data.py` keeps only home-purchase rows (`loan_purpose = 1`) and the columns the project uses. That
leaves 4-18 MB parquet files. Each is under GitHub's 25 MB browser-upload limit, so they live in the repo.

| File | Home-purchase rows | Size |
|---|---|---|
| NC 2021 / 2022 / 2023 / 2024 / 2025 | 343k / 304k / 258k / 259k / 271k | 8.9 / 8.0 / 6.8 / 6.7 / 7.0 MB |
| SC 2024 / 2025 | 157k / 167k | 3.8 / 4.1 MB |
| TX 2024 / 2025 | 738k / 735k | 18.0 / 18.1 MB |

Design: train on NC 2021-2024, test on NC, SC and TX 2025. SC and TX 2024 are kept from the earlier design. The price model's SC/TX test loads 2021-2024 for those states, and SC/TX 2021-2023 are not extracted yet.

To rebuild them:

```bash
# from raw CSVs (named state_NC_2024.csv etc.) in any folder
python src/prepare_data.py --raw-dir "C:/path/to/raw_csvs" --out data/pq

# or straight from the CFPB API (internet needed)
python src/prepare_data.py --download NC:2021,2022,2023,2024,2025 SC:2024,2025 TX:2024,2025 --out data/pq
```

To add a state or year, use the same command with that state and year, then add it to `train_sets` or `test_sets` in the
notebook's settings cell. If the raw CSVs are ever needed, keep one copy in a shared team folder (OneDrive or Google
Drive) called `HMDA_raw/`. Don't commit them.

**Note for the price model:** `linear_regression_model.py prep` writes its own, smaller parquet files to the same
`data/pq/<STATE>/state_<STATE>_<YEAR>.parquet` paths. If you run it with `--pq data/pq` it overwrites these extracts, and the
notebook loses columns it needs. The committed extracts already contain every column the price model loads, so skip its
`prep` step, or point it at a different folder such as `--pq data/pq_price`.

## Shared data rules (the random-forest notebook)

- One row = one home-purchase application with a decision: approved (`action_taken` 1 or 2) or denied (3).
  Withdrawn, incomplete, purchased and preapproval-only rows are dropped.
- A lender is kept in a state-year if it decided at least 100 home-purchase applications there.
- Debt-to-income ranges become midpoints (`<20%` = 15, `20%-<30%` = 25, `30%-<36%` = 33, `50%-60%` = 55, `>60%` = 65).
- Model inputs never include fields filled in after the decision (denial reasons, AUS, rate, fees), demographics,
  lender identity (except in the "lender signal" test), or tract minority share.

## AI use

The code in this repository was written with help from Claude (Anthropic). The authors reviewed and ran it.
