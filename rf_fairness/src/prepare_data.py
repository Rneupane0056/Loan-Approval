"""Build the small parquet extracts the notebook reads (home-purchase rows, needed columns only).

The raw HMDA state-year CSVs are 100-400 MB each, too big for GitHub. The extracts are
5-25 MB each, so they are committed to the repo and a fresh computer needs no download.

Two ways to rebuild them:

  1. From raw CSVs you already downloaded from the CFPB HMDA Data Browser
     (https://ffiec.cfpb.gov/data-browser/, "state_NC_2024.csv" etc.):
         python src/prepare_data.py --raw-dir "path/to/csvs" --out data/pq

  2. Straight from the CFPB Data Browser API (needs internet; home-purchase rows only):
         python src/prepare_data.py --download NC:2021,2022,2023,2024 SC:2024 TX:2024 --out data/pq

Output layout (same as Jimmy's prep.py, so src/price_linear.py reads it too):
    data/pq/<STATE>/state_<STATE>_<YEAR>.parquet
"""
import argparse
import glob
import io
import os
import re
import urllib.request

import pandas as pd

# Jimmy's columns (prep.py) plus the ones the random-forest notebook needs.
KEEP = [
    # ids and outcome
    "activity_year", "lei", "state_code", "county_code", "census_tract", "derived_msa-md",
    "action_taken", "loan_purpose", "denial_reason-1",
    # loan and applicant risk features
    "loan_amount", "income", "loan_to_value_ratio", "property_value", "debt_to_income_ratio",
    "loan_type", "lien_status", "preapproval", "reverse_mortgage", "open-end_line_of_credit",
    "business_or_commercial_purpose", "occupancy_type", "total_units", "construction_method",
    "conforming_loan_limit", "derived_loan_product_type", "derived_dwelling_category",
    "applicant_credit_score_type", "co-applicant_credit_score_type",
    "submission_of_application", "initially_payable_to_institution",
    # census-tract context
    "tract_population", "tract_minority_population_percent", "tract_to_msa_income_percentage",
    "ffiec_msa_md_median_family_income", "tract_owner_occupied_units",
    "tract_one_to_four_family_homes", "tract_median_age_of_housing_units",
    # demographics (used only for the fairness audit, never as model inputs)
    "derived_ethnicity", "derived_race", "derived_sex", "applicant_age", "co-applicant_age",
    "applicant_age_above_62", "applicant_race-1", "applicant_ethnicity-1", "applicant_sex",
    "co-applicant_sex", "applicant_race_observed",
    # price (originated loans only; used by the price model)
    "interest_rate", "rate_spread", "total_loan_costs", "loan_term",
]

# Converted to numbers exactly as in Jimmy's prep.py ('Exempt' -> NaN), so his code still works.
NUMERIC = [
    "activity_year", "action_taken", "preapproval", "loan_type", "loan_purpose",
    "lien_status", "reverse_mortgage", "open-end_line_of_credit",
    "business_or_commercial_purpose", "loan_amount", "loan_to_value_ratio",
    "interest_rate", "rate_spread", "total_loan_costs", "loan_term",
    "property_value", "occupancy_type", "total_units", "income",
    "construction_method", "tract_population", "tract_minority_population_percent",
    "tract_to_msa_income_percentage", "ffiec_msa_md_median_family_income",
    "tract_owner_occupied_units", "tract_one_to_four_family_homes",
    "tract_median_age_of_housing_units",
]

API = "https://ffiec.cfpb.gov/v2/data-browser-api/view/csv?states={state}&years={year}&loan_purposes=1"


def to_extract(chunks):
    """Keep home-purchase rows and the KEEP columns; return one tidy frame."""
    df = pd.concat([c[c["loan_purpose"] == "1"] for c in chunks], ignore_index=True)
    for c in NUMERIC:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def read_csv_chunks(source):
    return pd.read_csv(source, usecols=lambda c: c in KEEP, dtype=str, chunksize=300_000,
                       na_values=["NA"], keep_default_na=False)


def save(df, out_dir, state, year):
    folder = os.path.join(out_dir, state)
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, f"state_{state}_{year}.parquet")
    df.to_parquet(path, index=False, compression="zstd")
    print(f"{path}: {len(df):,} home-purchase rows, {os.path.getsize(path) / 1e6:.1f} MB", flush=True)


def from_raw(raw_dir, out_dir):
    for path in sorted(glob.glob(os.path.join(raw_dir, "*.csv"))):
        match = re.search(r"state_([A-Z]{2})_(\d{4})", os.path.basename(path))
        if match:                                     # skips non-HMDA CSVs such as lender name lists
            save(to_extract(read_csv_chunks(path)), out_dir, *match.groups())


def from_api(requests, out_dir):
    for request in requests:                          # e.g. "NC:2021,2022"
        state, years = request.split(":")
        for year in years.split(","):
            print(f"downloading {state} {year} ...", flush=True)
            with urllib.request.urlopen(API.format(state=state, year=year)) as response:
                save(to_extract(read_csv_chunks(io.BytesIO(response.read()))), out_dir, state, year)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw-dir", help="folder of raw state_XX_YYYY.csv files")
    parser.add_argument("--download", nargs="+", help="STATE:YEAR[,YEAR] items to fetch from the CFPB API")
    parser.add_argument("--out", default="data/pq")
    args = parser.parse_args()
    if args.raw_dir:
        from_raw(args.raw_dir, args.out)
    if args.download:
        from_api(args.download, args.out)
