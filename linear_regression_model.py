"""Linear regression price model for North Carolina home-purchase loans (DATA 780, James Leone).

WHAT IT PREDICTS
    The rate spread of an originated loan: its APR minus the average prime offer rate, in
    percentage points. Removing the market rate leaves what the borrower and lender add.

THE MODEL
    spread = year effect + pooled effect of loan features      (same for every lender)
           + a[lender]                                         (the lender's price level)
           + b[lender] . z(x)                                  (how that lender reacts to this loan)
    Fitted by ordinary least squares (OLS); a ridge version that shrinks a and b toward zero is
    fitted as a check. For one applicant the first line is identical across lenders, so lenders
    are ranked by  score = a[lender] + b[lender] . z(x)   (lower = cheaper).

DATA
    HMDA state files for NC, SC and TX, 2021-2024. Trained on NC only; SC and TX are test-only.

HOW TO RUN (one file, one command per step)
    pip install pandas numpy scipy scikit-learn pyarrow

    python linear_regression_model.py prep    --raw data/raw --pq data/pq
    python linear_regression_model.py fit     --pq data/pq --out outputs
    python linear_regression_model.py by-year --pq data/pq --out outputs
    python linear_regression_model.py demographics --pq data/pq --out outputs [--names lender_names.csv]
    python linear_regression_model.py all     --raw data/raw --pq data/pq --out outputs   (all steps)

    data/raw/NC, data/raw/SC, data/raw/TX hold the unzipped HMDA files, named like "state_NC 2024.csv".

SECTIONS OF THIS FILE
    1 Settings   2 Data prep (CSV -> parquet)   3 Data definitions   4 Model   5 Analyses
    6 Results by year   6b With and without demographics   7 Commands

Written with the help of Claude (Anthropic), as permitted by the course.
"""
import argparse
import glob
import json
import os
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
import scipy.linalg
import scipy.sparse as sp
from scipy.stats import spearmanr
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# ========================================================================================
# 1. SETTINGS: every choice that moves the results lives here
# ========================================================================================
STATES = ["NC", "SC", "TX"]
YEARS = [2021, 2022, 2023, 2024]        # team decision: 2020 (COVID year) and 2025 left out
TEST_SHARE = 0.2                        # 80/20 train/test split, same share of each year in both
SPLIT_SEED = 0
MIN_LOANS = 100                         # originations a lender needs in a year to be modelled
SPREAD_RANGE = (-5, 10)                 # rate spreads outside this range are treated as errors

SLOPE_FEATURES = ["log_loan_amount", "ltv", "dti", "log_income", "is_gov"]   # lender-specific slopes
ALPHA = 10.0                            # ridge penalty on the pooled coefficients
INTERCEPT_SCALES = [0.5, 1, 2, 4]       # ridge only: larger = less shrinkage of a[lender]
SLOPE_SCALES = [0.25, 0.5, 1, 2, 4]     # ridge only: larger = less shrinkage of b[lender]
MIN_BUCKET_LOANS = 30                   # loans a lender needs in an applicant's bucket to be recommended
OOD_STATES = {"SC": 1.0, "TX": 0.15}    # test-only states and the share of their rows used
PROFILES = {                            # example applicants (income in $ thousands, as in HMDA)
    "A_conventional_250k_LTV80": dict(amount=250_000, ltv=80.0, dti=36, income=90, gov=0),
    "B_FHA_180k_LTV96":          dict(amount=180_000, ltv=96.5, dti=45, income=60, gov=1),
    "C_conventional_600k_LTV70": dict(amount=600_000, ltv=70.0, dti=30, income=220, gov=0),
}

# Model inputs. Numeric ones are standardized; categorical ones are one-hot encoded.
NUMERIC = ["log_loan_amount", "log_income", "ltv", "dti", "tract_minority", "tract_income_pct"]
CATEGORICAL = ["activity_year", "loan_type", "occupancy_type", "total_units_c", "term_c",
               "construction_method", "age", "county_code"]
# Note: "age" (applicant age band) is a protected characteristic; consider moving it out for a
# demographic comparison. Race, ethnicity and sex are carried in the data but never used as inputs.

# HMDA reports DTI as exact integers from 36 to 49 and as bins elsewhere; bins get a midpoint.
DTI_BIN_MIDPOINT = {"<20%": 15, "20%-<30%": 25, "30%-<36%": 33, "50%-60%": 55, ">60%": 65}


# ========================================================================================
# 2. DATA PREP: raw HMDA CSVs -> parquet files of home-purchase applications (run once)
# ========================================================================================
RAW_COLUMNS = [
    "activity_year", "lei", "state_code", "county_code", "census_tract",
    "derived_loan_product_type", "derived_dwelling_category",
    "derived_ethnicity", "derived_race", "derived_sex",
    "action_taken", "preapproval", "loan_type", "loan_purpose", "lien_status",
    "reverse_mortgage", "open-end_line_of_credit", "business_or_commercial_purpose",
    "loan_amount", "loan_to_value_ratio", "interest_rate", "rate_spread",
    "total_loan_costs", "loan_term", "property_value", "occupancy_type",
    "total_units", "income", "debt_to_income_ratio", "applicant_age",
    "conforming_loan_limit", "construction_method",
    "tract_population", "tract_minority_population_percent",
    "tract_to_msa_income_percentage", "ffiec_msa_md_median_family_income",
]
RAW_NUMERIC = [
    "activity_year", "action_taken", "preapproval", "loan_type", "loan_purpose",
    "lien_status", "reverse_mortgage", "open-end_line_of_credit",
    "business_or_commercial_purpose", "loan_amount", "loan_to_value_ratio",
    "interest_rate", "rate_spread", "total_loan_costs", "loan_term",
    "property_value", "occupancy_type", "total_units", "income",
    "construction_method", "tract_population", "tract_minority_population_percent",
    "tract_to_msa_income_percentage", "ffiec_msa_md_median_family_income",
]


def prep_state(raw_dir, pq_dir, state, years=YEARS):
    """Convert one state's CSVs ("state_NC 2024.csv") to parquet ("<pq_dir>/NC/state_NC_2024.parquet")."""
    out_dir = os.path.join(pq_dir, state)
    os.makedirs(out_dir, exist_ok=True)
    for year in years:
        matches = glob.glob(os.path.join(raw_dir, state, f"state_{state}*{year}.csv"))
        if not matches:
            raise FileNotFoundError(f"No CSV for {state} {year} in {os.path.join(raw_dir, state)}")
        parts, n_all = [], 0
        for chunk in pd.read_csv(matches[0], usecols=RAW_COLUMNS, dtype=str, chunksize=400_000,
                                 na_values=["NA"], keep_default_na=False):
            n_all += len(chunk)
            parts.append(chunk[chunk["loan_purpose"] == "1"])          # home purchase only
        df = pd.concat(parts, ignore_index=True)
        for c in RAW_NUMERIC:
            df[c] = pd.to_numeric(df[c], errors="coerce")               # "Exempt" -> missing
        df.to_parquet(os.path.join(out_dir, f"state_{state}_{year}.parquet"), index=False)
        print(f"{state} {year}: {n_all:,} rows read -> {len(df):,} home-purchase rows", flush=True)


# ========================================================================================
# 3. DATA DEFINITIONS: load, split, clean, lender rule, model inputs
# ========================================================================================
LOAD_COLUMNS = [
    "activity_year", "lei", "county_code", "action_taken", "loan_type", "lien_status",
    "reverse_mortgage", "open-end_line_of_credit", "business_or_commercial_purpose",
    "loan_amount", "loan_to_value_ratio", "interest_rate", "rate_spread", "loan_term",
    "occupancy_type", "total_units", "income", "debt_to_income_ratio", "applicant_age",
    "construction_method", "tract_minority_population_percent", "tract_to_msa_income_percentage",
    "derived_race", "derived_ethnicity", "derived_sex",
]


def load_applications(pq_dir, state, years=YEARS, originated_only=False):
    """Home-purchase applications for one state. `originated_only` saves memory for large states."""
    frames = []
    for year in years:
        df = pd.read_parquet(os.path.join(pq_dir, state, f"state_{state}_{year}.parquet"), columns=LOAD_COLUMNS)
        frames.append(df[df.action_taken == 1] if originated_only else df)
    return pd.concat(frames, ignore_index=True)


def add_split(applications, test_share=TEST_SHARE, seed=SPLIT_SEED):
    """Label every application 'train' or 'test', before any filtering (same share of each year in both)."""
    row = np.arange(len(applications))
    _, test_rows = train_test_split(row, test_size=test_share, random_state=seed,
                                    stratify=applications.activity_year)
    applications = applications.copy()
    applications["split"] = "train"
    applications.iloc[test_rows, applications.columns.get_loc("split")] = "test"
    return applications


def clean_originations(applications):
    """Originated consumer, first-lien, closed-end, non-reverse loans with a plausible interest rate."""
    a = applications
    keep = (
        (a.action_taken == 1)
        & (a.lien_status == 1)
        & (a.reverse_mortgage == 2)
        & (a["open-end_line_of_credit"] == 2)
        & (a.business_or_commercial_purpose == 2)
        & a.interest_rate.between(0.5, 15)       # drops junk codes such as 0 and 999
        & (a.loan_amount > 0)
    )
    return a[keep].copy()


def qualifying_lender_years(clean_loans, min_loans=MIN_LOANS):
    """Set of (lei, year) pairs with at least `min_loans` cleaned originations."""
    counts = clean_loans.groupby(["lei", "activity_year"]).size()
    return set(counts[counts >= min_loans].index)


def keep_high_volume_lender_years(clean_loans, min_loans=MIN_LOANS):
    loans_in_lender_year = clean_loans.groupby(["lei", "activity_year"]).lei.transform("size")
    return clean_loans[loans_in_lender_year >= min_loans]


def build_features(loans):
    """Model table: lender id, inputs, demographics, split label and the target `spread`.

    Rows missing the target or a numeric input are dropped.
    """
    as_code = lambda s: s.astype("Int64").astype(str)          # 1.0 -> "1", missing -> "<NA>"
    dti, term = loans.debt_to_income_ratio, loans.loan_term
    f = pd.DataFrame({
        "lei": loans.lei.fillna("MISSING"),
        # numeric inputs
        "log_loan_amount": np.log(loans.loan_amount.where(loans.loan_amount > 0)),
        "log_income": np.log(loans.income.where(loans.income > 0)),      # income is in $ thousands
        "ltv": loans.loan_to_value_ratio.where(loans.loan_to_value_ratio.between(1, 200)),
        "dti": pd.to_numeric(dti, errors="coerce").fillna(dti.map(DTI_BIN_MIDPOINT)),
        "tract_minority": loans.tract_minority_population_percent,
        "tract_income_pct": loans.tract_to_msa_income_percentage,
        # categorical inputs
        "activity_year": as_code(loans.activity_year),
        "loan_type": as_code(loans.loan_type),                  # 1 conventional, 2 FHA, 3 VA, 4 USDA
        "occupancy_type": as_code(loans.occupancy_type),
        "total_units_c": as_code(loans.total_units.clip(upper=4)),
        "term_c": np.select([term == 360, term == 180, term.isna()], ["360", "180", "NA"], "other"),
        "construction_method": as_code(loans.construction_method),
        "age": loans.applicant_age.fillna("NA"),
        "county_code": loans.county_code.fillna("NA").astype(str),
        # demographics (carried along, not model inputs)
        "race": loans.derived_race.fillna("NA"),
        "ethnicity": loans.derived_ethnicity.fillna("NA"),
        "sex": loans.derived_sex.fillna("NA"),
    }, index=loans.index)
    f["is_gov"] = (f.loan_type != "1").astype(float)            # government-backed loan flag
    if "split" in loans:
        f["split"] = loans["split"]
    f["spread"] = loans.rate_spread.where(loans.rate_spread.between(*SPREAD_RANGE))
    return f.dropna(subset=NUMERIC + ["spread"])


def build_nc_sample(pq_dir):
    """NC price sample (cleaned originations at high-volume lender-years) with the train/test label."""
    applications = add_split(load_applications(pq_dir, "NC"))
    loans = keep_high_volume_lender_years(clean_originations(applications))
    lenders_active_2024 = set(loans[loans.activity_year == 2024].lei.dropna())
    return build_features(loans), lenders_active_2024


# ========================================================================================
# 4. MODEL: design matrix, OLS and ridge solvers, clustered standard errors
# ========================================================================================
class LenderDesign:
    """Learns encodings on the training rows, then turns any table into the sparse matrix

        X = [ pooled features | lender dummies | lender dummies x slope features ]

    `extra_categorical` adds inputs to the pooled part (used to add demographics in section 6b).
    """

    def __init__(self, train, extra_categorical=()):
        self.pooled = ColumnTransformer([
            ("num", StandardScaler(), NUMERIC),
            ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=20),
             CATEGORICAL + list(extra_categorical)),
        ]).fit(train)
        self.lender_onehot = OneHotEncoder(handle_unknown="ignore").fit(train[["lei"]])
        self.lenders = self.lender_onehot.categories_[0]
        self.slope_mean = train[SLOPE_FEATURES].mean().values
        self.slope_sd = train[SLOPE_FEATURES].std().values

        n_pooled = self.pooled.transform(train.iloc[:1]).shape[1]
        n_lenders, n_slopes = len(self.lenders), len(SLOPE_FEATURES)
        self.pooled_cols = np.arange(n_pooled)
        self.intercept_cols = n_pooled + np.arange(n_lenders)
        self.slope_cols = n_pooled + n_lenders + np.arange(n_lenders * n_slopes)

    def z(self, df):
        """Standardized slope features, one row per loan."""
        return (df[SLOPE_FEATURES].values - self.slope_mean) / self.slope_sd

    def transform(self, df):
        pooled = sp.csr_matrix(self.pooled.transform(df))
        lender = self.lender_onehot.transform(df[["lei"]]).tocsr()
        z = self.z(df)
        slopes = [lender.multiply(z[:, [k]]) for k in range(z.shape[1])]   # dummy x feature k
        return sp.hstack([pooled, lender] + slopes).tocsr()


@dataclass
class Gram:
    """Centered X'X and X'y, computed once. X has only ~1,500 columns, so solving the normal
    equations directly is exact and fast; trying another ridge penalty is a millisecond solve."""
    xtx: np.ndarray
    xty: np.ndarray
    x_mean: np.ndarray
    y_mean: float

    @classmethod
    def from_data(cls, X, y):
        y = np.asarray(y, dtype=float)
        n = X.shape[0]
        x_mean = np.asarray(X.mean(axis=0)).ravel()
        xtx = (X.T @ X).toarray() - n * np.outer(x_mean, x_mean)
        xty = X.T @ y - n * x_mean * y.mean()
        return cls(xtx, xty, x_mean, y.mean())


@dataclass
class PriceModel:
    design: LenderDesign
    weights: np.ndarray         # one weight per column of X (zeros for columns a model does not use)
    constant: float

    def predict(self, X):
        return X @ self.weights + self.constant

    @property
    def lender_intercepts(self):                       # a[lender]
        return self.weights[self.design.intercept_cols]

    @property
    def lender_slopes(self):                           # b[lender, feature]
        n_lenders = len(self.design.lenders)
        return self.weights[self.design.slope_cols].reshape(len(SLOPE_FEATURES), n_lenders).T

    def lender_scores(self, z):
        """Lender part of the price for applicants z: rows = applicants, columns = lenders."""
        return self.lender_intercepts[None, :] + np.atleast_2d(z) @ self.lender_slopes.T


def model_columns(design, lender_intercepts=True, lender_slopes=False):
    """Column numbers of X used by a model: pooled only, + lender intercepts, + lender slopes."""
    cols = [design.pooled_cols]
    if lender_intercepts:
        cols.append(design.intercept_cols)
    if lender_slopes:
        cols.append(design.slope_cols)
    return np.concatenate(cols)


def fit_ols(design, gram, lender_intercepts=True, lender_slopes=False):
    """Ordinary least squares: minimize the sum of squared errors, no penalty.

    One-hot columns are collinear with the constant, so a pseudo-inverse is used. Predictions
    and differences between categories are unaffected by that choice.
    """
    use = model_columns(design, lender_intercepts, lender_slopes)
    weights = np.zeros(len(gram.xty))
    weights[use] = scipy.linalg.pinvh(gram.xtx[np.ix_(use, use)]) @ gram.xty[use]
    return PriceModel(design, weights, gram.y_mean - gram.x_mean @ weights)


def fit_ridge(design, gram, intercept_scale, slope_scale=None):
    """Ridge check: (X'X + diag(penalty)) w = X'y. slope_scale=None fits lender intercepts only."""
    penalty = np.full(len(gram.xty), ALPHA)
    penalty[design.intercept_cols] = ALPHA / intercept_scale ** 2
    if slope_scale is not None:
        penalty[design.slope_cols] = ALPHA / slope_scale ** 2
    use = model_columns(design, lender_slopes=slope_scale is not None)
    weights = np.zeros(len(gram.xty))
    lhs = gram.xtx[np.ix_(use, use)] + np.diag(penalty[use])
    weights[use] = scipy.linalg.solve(lhs, gram.xty[use], assume_a="pos")
    return PriceModel(design, weights, gram.y_mean - gram.x_mean @ weights)


def clustered_covariance(X, y, model, gram, use, cluster_onehot):
    """Covariance of OLS weights (columns `use`), robust to correlated errors within a lender.

    Sandwich formula: inv(X'X) * [sum over lenders of s_g s_g'] * inv(X'X), where s_g is
    lender g's sum of (centered x) * residual.
    """
    residual = np.asarray(y) - model.predict(X)
    per_lender = (cluster_onehot.T @ X.multiply(residual[:, None])).toarray()
    per_lender -= np.outer(cluster_onehot.T @ residual, gram.x_mean)      # centering
    scores = per_lender[:, use]
    bread = scipy.linalg.pinvh(gram.xtx[np.ix_(use, use)])
    n, groups = X.shape[0], cluster_onehot.shape[1]
    rank = np.linalg.matrix_rank(gram.xtx[np.ix_(use, use)]) + 1          # +1 for the constant
    correction = groups / (groups - 1) * (n - 1) / (n - rank)
    return correction * bread @ (scores.T @ scores) @ bread


def rmse(y, pred):
    return float(np.sqrt(np.mean((np.asarray(y) - pred) ** 2)))


def score_predictions(y, pred, year_mean_pred):
    """RMSE, MAE, R-squared, and the share of within-year variance explained (vs predicting the year mean)."""
    y = np.asarray(y)
    model_rmse, year_rmse = rmse(y, pred), rmse(y, year_mean_pred)
    return dict(n=len(y), rmse=model_rmse, mae=float(np.mean(np.abs(y - pred))),
                r2=float(1 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2)),
                year_only_rmse=year_rmse,
                within_year_var_explained=1 - model_rmse ** 2 / year_rmse ** 2)


# ========================================================================================
# 5. ANALYSES: tuning, other states, best lender, stability, coefficients
# ========================================================================================
def tune_shrinkage(train):
    """Ridge check only: pick the two shrinkage scales on a validation slice of the training rows."""
    fit_part, val_part = train_test_split(train, test_size=0.15, random_state=1)
    design = LenderDesign(fit_part)
    gram = Gram.from_data(design.transform(fit_part), fit_part.spread)
    X_val = design.transform(val_part)
    val_rmse = lambda a_scale, b_scale: rmse(val_part.spread, fit_ridge(design, gram, a_scale, b_scale).predict(X_val))
    intercept_curve = {s: val_rmse(s, None) for s in INTERCEPT_SCALES}
    best_a = min(intercept_curve, key=intercept_curve.get)
    slope_curve = {s: val_rmse(best_a, s) for s in SLOPE_SCALES}
    best_b = min(slope_curve, key=slope_curve.get)
    return best_a, best_b, dict(intercept_only=intercept_curve, slope=slope_curve)


def evaluate_other_state(pq_dir, state, sample_frac, design, models, year_mean):
    """Test-only: score NC-trained models on another state's loans from lenders seen in NC.

    Reported twice: all such loans, and only lender-years with >= MIN_LOANS originations in
    that state (the same volume rule the NC sample uses).
    """
    loans = clean_originations(load_applications(pq_dir, state, originated_only=True))
    qualifying = qualifying_lender_years(loans)
    if sample_frac < 1.0:
        loans = pd.concat([year_loans.sample(frac=sample_frac, random_state=2)
                           for _, year_loans in loans.groupby("activity_year")])
    high_volume = pd.Series([key in qualifying for key in zip(loans.lei, loans.activity_year)], index=loans.index)
    rows = build_features(loans)
    seen = rows[rows.lei.isin(set(design.lenders))]
    samples = {"all_loans_from_nc_lenders": seen,
               "lender_years_with_min_loans_in_state": seen[high_volume.loc[seen.index]]}
    result = dict(rows_all=len(rows))
    for label, sample in samples.items():
        X = design.transform(sample)
        result[label] = dict(n=len(sample), lenders=sample.lei.nunique())
        for name, model in models.items():
            result[label][name] = score_predictions(sample.spread, model.predict(X), year_mean(sample))
    return result


class Eligibility:
    """Which lenders may be recommended to an applicant.

    A lender must be active in 2024 and have >= MIN_BUCKET_LOANS training loans in the
    applicant's bucket (loan-amount quintile x government/conventional), so the model never
    recommends a lender for a product it barely sells.
    """

    def __init__(self, design, train, lenders_active_2024):
        self.amount_edges = np.quantile(train.log_loan_amount, [0.2, 0.4, 0.6, 0.8])
        lender_idx = pd.Index(design.lenders).get_indexer(train.lei)
        buckets = self.bucket(train.log_loan_amount.values, train.is_gov.values)
        self.loans = np.zeros((len(design.lenders), 10))        # lender x bucket loan counts
        np.add.at(self.loans, (lender_idx, buckets), 1)
        self.active = np.array([lei in lenders_active_2024 for lei in design.lenders])

    def bucket(self, log_amount, is_gov):
        return np.digitize(log_amount, self.amount_edges) * 2 + np.asarray(is_gov).astype(int)

    def mask(self, log_amount, is_gov):
        """Boolean table: rows = applicants, columns = lenders."""
        enough = self.loans[:, self.bucket(np.atleast_1d(log_amount), np.atleast_1d(is_gov))] >= MIN_BUCKET_LOANS
        return enough.T & self.active[None, :]


def compare_best_lenders(test, design, models, eligibility, n_applicants=30_000):
    """For sampled test applicants, find each model's cheapest eligible lender and compare."""
    applicants = test.sample(n_applicants, random_state=3)
    eligible = eligibility.mask(applicants.log_loan_amount.values, applicants.is_gov.values)
    z = design.z(applicants)
    slope_scores = models["slope"].lender_scores(z)
    best = {name: np.where(eligible, model.lender_scores(z), np.inf).argmin(axis=1)
            for name, model in models.items()}

    def summarize(winners):
        wins = np.bincount(winners, minlength=len(design.lenders))
        return dict(distinct_best_lenders=int((wins > 0).sum()), modal_lender_share=wins.max() / len(winners))

    row = np.arange(n_applicants)
    # Model-implied saving: slope-model price of the intercept model's pick minus its own pick.
    saving = slope_scores[row, best["intercept_only"]] - slope_scores[row, best["slope"]]
    return dict(n_applicants=n_applicants,
                intercept_only=summarize(best["intercept_only"]), slope=summarize(best["slope"]),
                share_best_differs=float((best["intercept_only"] != best["slope"]).mean()),
                savings_vs_intercept_only_best=dict(mean=saving.mean(), median=np.median(saving),
                                                    p90=np.quantile(saving, 0.9)),
                mean_eligible_lenders_per_applicant=eligible.sum(axis=1).mean())


def profile_inputs(design, eligibility, profile):
    """Standardized slope features and eligible-lender mask for one example applicant."""
    raw = pd.DataFrame([dict(log_loan_amount=np.log(profile["amount"]), ltv=profile["ltv"], dti=profile["dti"],
                             log_income=np.log(profile["income"]), is_gov=profile["gov"])])
    return design.z(raw)[0], eligibility.mask(np.log(profile["amount"]), profile["gov"])[0]


def rank_for_profiles(design, models, eligibility):
    """Five cheapest lenders for each example applicant, priced relative to the median eligible lender."""
    out, top3 = {}, {}
    for name, profile in PROFILES.items():
        z, eligible = profile_inputs(design, eligibility, profile)
        scores = np.where(eligible, models["slope"].lender_scores(z)[0], np.inf)
        flat = models["intercept_only"].lender_intercepts
        order = np.argsort(scores)[:5]
        top3[name] = set(order[:3])
        out[name] = dict(eligible=int(eligible.sum()), top5=[
            dict(lei=str(design.lenders[i]), vs_median_lender=scores[i] - np.median(scores[eligible]),
                 intercept_only_vs_median=flat[i] - np.median(flat[eligible])) for i in order])
    names = list(PROFILES)
    overlap = {f"{a}|{b}": len(top3[a] & top3[b]) for i, a in enumerate(names) for b in names[i + 1:]}
    return out, overlap


def split_half_reliability(design, X_train, y_train, eligibility, fitters):
    """Refit on two disjoint random halves of training; do the lender scores agree?

    `fitters` maps a model name to a function gram -> PriceModel.
    """
    order = np.random.RandomState(5).permutation(X_train.shape[0])
    halves = [order[: len(order) // 2], order[len(order) // 2:]]
    grams = [Gram.from_data(X_train[h], y_train[h]) for h in halves]
    out = {}
    for name, fitter in fitters.items():
        fits = [fitter(g) for g in grams]
        out[name] = {}
        for pname, profile in PROFILES.items():
            z, eligible = profile_inputs(design, eligibility, profile)
            s1, s2 = (m.lender_scores(z)[0] for m in fits)
            top = lambda s: set(np.argsort(np.where(eligible, s, np.inf))[:3])
            out[name][pname] = dict(spearman_halves=spearmanr(s1[eligible], s2[eligible]).correlation,
                                    top3_overlap=len(top(s1) & top(s2)))
    return out


def ols_coefficient_table(design, X_train, train, gram, model):
    """Readable effects from the OLS model with lender intercepts, with lender-clustered 95% intervals."""
    use = model_columns(design)
    cov = clustered_covariance(X_train, train.spread, model, gram, use, X_train[:, design.intercept_cols])
    names = list(design.pooled.get_feature_names_out())
    sd = dict(zip(NUMERIC, design.pooled.named_transformers_["num"].scale_))
    col = lambda name: names.index(name)

    def effect(label, contrast):
        """Estimate and interval for a weighted sum of coefficients."""
        vec = np.zeros(len(use))
        for name, weight in contrast.items():
            vec[col(name)] = weight
        est, se = vec @ model.weights[use], float(np.sqrt(vec @ cov @ vec))
        return dict(effect=label, estimate=est, std_error=se, ci_low=est - 1.96 * se, ci_high=est + 1.96 * se)

    rows = [
        effect("Loan amount doubles", {"num__log_loan_amount": np.log(2) / sd["log_loan_amount"]}),
        effect("Income doubles", {"num__log_income": np.log(2) / sd["log_income"]}),
        effect("LTV +10 points", {"num__ltv": 10 / sd["ltv"]}),
        effect("DTI +10 points", {"num__dti": 10 / sd["dti"]}),
        effect("Tract minority share +10 points", {"num__tract_minority": 10 / sd["tract_minority"]}),
        effect("Tract income (% of area median) +10 points", {"num__tract_income_pct": 10 / sd["tract_income_pct"]}),
    ]
    for code, label in [("2", "FHA"), ("3", "VA"), ("4", "USDA")]:
        rows.append(effect(f"{label} vs conventional", {f"cat__loan_type_{code}": 1, "cat__loan_type_1": -1}))
    for code, label in [("2", "Second home"), ("3", "Investment property")]:
        rows.append(effect(f"{label} vs primary residence", {f"cat__occupancy_type_{code}": 1, "cat__occupancy_type_1": -1}))
    return rows


def residual_checks(test, pred):
    """Mean test residual (actual - predicted) by group; values near zero mean the linear form fits."""
    resid = test.spread.values - pred
    by = lambda keys: {str(k): float(v) for k, v in pd.Series(resid).groupby(np.asarray(keys)).mean().items()}
    decile = pd.qcut(pred, 10, labels=False)
    return dict(by_year=by(test.activity_year), by_loan_type=by(test.loan_type), by_prediction_decile=by(decile))


def lender_table(design, train, models, lenders_active_2024):
    """One row per lender: training loans, active in 2024, intercepts and the five slopes."""
    table = pd.DataFrame({
        "lei": design.lenders,
        "n_train": train.groupby("lei").size().reindex(design.lenders).values,
        "active_2024": [lei in lenders_active_2024 for lei in design.lenders],
        "a_intercept_only": models["intercept_only"].lender_intercepts,
        "a_slope": models["slope"].lender_intercepts,
    })
    for k, feature in enumerate(SLOPE_FEATURES):
        table["b_" + feature] = models["slope"].lender_slopes[:, k]
    return table


def run_fit(pq_dir, out_dir):
    """Fit OLS and ridge models, test on NC, SC and TX, and write every result to out_dir."""
    start = time.time()
    log = lambda *msg: print(f"[{time.time() - start:5.0f}s]", *msg, flush=True)

    # Sample and split
    nc, lenders_active_2024 = build_nc_sample(pq_dir)
    train, test = nc[nc.split == "train"], nc[nc.split == "test"]
    year_means = train.groupby("activity_year").spread.mean()
    year_mean = lambda df: df.activity_year.map(year_means).fillna(train.spread.mean()).values
    log(f"NC sample: {len(nc):,} loans, {nc.lei.nunique()} lenders")

    # Ridge shrinkage (check only)
    a_scale, b_scale, tuning = tune_shrinkage(train)
    log(f"ridge scales chosen: intercept {a_scale}, slope {b_scale}")

    # Fit all models on the training rows; test on NC, then SC and TX
    design = LenderDesign(train)
    X_train, X_test = design.transform(train), design.transform(test)
    gram = Gram.from_data(X_train, train.spread)
    models = {"ols_pooled": fit_ols(design, gram, lender_intercepts=False),
              "ols_intercept_only": fit_ols(design, gram),
              "ols_slope": fit_ols(design, gram, lender_slopes=True),
              "intercept_only": fit_ridge(design, gram, a_scale),           # ridge versions
              "slope": fit_ridge(design, gram, a_scale, b_scale)}
    preds = {name: m.predict(X_test) for name, m in models.items()}
    nc_test = {name: score_predictions(test.spread, p, year_mean(test)) for name, p in preds.items()}
    gain = (test.spread.values - preds["intercept_only"]) ** 2 - (test.spread.values - preds["slope"]) ** 2
    nc_test["paired_mse_gain"] = dict(mean=gain.mean(), se=gain.std() / np.sqrt(len(gain)))
    log("NC test RMSE:", {k: round(v["rmse"], 4) for k, v in nc_test.items() if "rmse" in v})

    ood = {state: evaluate_other_state(pq_dir, state, frac, design, models, year_mean)
           for state, frac in OOD_STATES.items()}
    log("SC/TX done")

    # Does the best lender change with the applicant?
    eligibility = Eligibility(design, train, lenders_active_2024)
    ranking = compare_best_lenders(test, design, models, eligibility)
    ols_pair = {"intercept_only": models["ols_intercept_only"], "slope": models["ols_slope"]}
    ranking_ols = compare_best_lenders(test, design, ols_pair, eligibility)
    profiles, profile_overlap = rank_for_profiles(design, models, eligibility)

    # Stability of lender scores
    fitters = {"intercept_only": lambda g: fit_ridge(design, g, a_scale),
               "slope": lambda g: fit_ridge(design, g, a_scale, b_scale),
               "ols_intercept_only": lambda g: fit_ols(design, g),
               "ols_slope": lambda g: fit_ols(design, g, lender_slopes=True)}
    reliability = split_half_reliability(design, X_train, train.spread.values, eligibility, fitters)
    log("ranking and stability done")

    # Coefficient table and residual checks
    coefficients = ols_coefficient_table(design, X_train, train, gram, models["ols_intercept_only"])
    residuals = residual_checks(test, preds["ols_intercept_only"])

    results = dict(
        sample=dict(rows=len(nc), lenders=nc.lei.nunique(), train=len(train), test=len(test),
                    active_2024_lenders=len(lenders_active_2024)),
        tuning={k: {str(s): v for s, v in curve.items()} for k, curve in tuning.items()},
        chosen=dict(intercept_scale=a_scale, slope_scale=b_scale, alpha=ALPHA, slope_features=SLOPE_FEATURES),
        NC_test=nc_test, OOD=ood,
        spread_of_lender_effects=dict(
            sd_a_intercept_only=models["intercept_only"].lender_intercepts.std(),
            sd_a_slope=models["slope"].lender_intercepts.std(),
            sd_b=dict(zip(SLOPE_FEATURES, models["slope"].lender_slopes.std(axis=0)))),
        ranking=ranking, ranking_ols=ranking_ols, ols_coefficients=coefficients, ols_residual_means=residuals,
        profiles=profiles, profile_top3_overlap=profile_overlap,
        split_half_reliability=reliability)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "slopes_results.json"), "w") as fh:
        json.dump(results, fh, indent=2, default=float)
    pd.DataFrame(coefficients).to_csv(os.path.join(out_dir, "ols_coefficients.csv"), index=False)
    lender_table(design, train, models, lenders_active_2024).to_csv(
        os.path.join(out_dir, "lender_params.csv"), index=False)
    log("saved to", out_dir)


# ========================================================================================
# 6. RESULTS BY YEAR: one model for all years vs a separate model per year
# ========================================================================================
def share_explained(y, pred, year_mean):
    """1 - MSE(model) / MSE(predicting the year's mean spread), in percent."""
    return 100 * (1 - np.mean((y - pred) ** 2) / np.mean((y - year_mean) ** 2))


def run_by_year(pq_dir, out_dir):
    """Score the OLS models year by year, plus a lender-slope model fitted on each year alone."""
    nc, _ = build_nc_sample(pq_dir)
    train, test = nc[nc.split == "train"], nc[nc.split == "test"]
    year_means = train.groupby("activity_year").spread.mean()

    design = LenderDesign(train)
    gram = Gram.from_data(design.transform(train), train.spread)
    X_test = design.transform(test)
    pooled = {"features_only": fit_ols(design, gram, lender_intercepts=False),
              "plus_lender_intercepts": fit_ols(design, gram),
              "plus_lender_slopes": fit_ols(design, gram, lender_slopes=True)}
    preds = {name: m.predict(X_test) for name, m in pooled.items()}

    rows = []
    for year in sorted(test.activity_year.unique()):
        in_year = (test.activity_year == year).values
        y, base = test.spread.values[in_year], year_means[year]
        row = {"year": year, "test_loans": int(in_year.sum())}
        for name, p in preds.items():
            row[name] = share_explained(y, p[in_year], base)
        train_year = train[train.activity_year == year]
        d = LenderDesign(train_year)
        m = fit_ols(d, Gram.from_data(d.transform(train_year), train_year.spread), lender_slopes=True)
        own = m.predict(d.transform(test[in_year]))
        row["slopes_fitted_per_year"] = share_explained(y, own, base)
        row["rmse_one_model"] = rmse(y, preds["plus_lender_slopes"][in_year])
        row["rmse_per_year_model"] = rmse(y, own)
        rows.append(row)

    table = pd.DataFrame(rows)
    os.makedirs(out_dir, exist_ok=True)
    table.to_csv(os.path.join(out_dir, "price_results_by_year.csv"), index=False)
    pd.set_option("display.width", 200)
    print(table.round(3).to_string(index=False))


# ========================================================================================
# 6b. WITH AND WITHOUT DEMOGRAPHICS
#     A. Does adding race, ethnicity and sex as inputs change the fit or the lender ranking?
#     B. Price gaps by group: raw, and after loan features and lender are held fixed.
#     C. Lender by lender: do Black borrowers pay more than White borrowers at the same lender?
#     D. Which lenders price most and least evenly across all groups (and is that stable)?
#   Not proof of discrimination: HMDA has no credit score.
# ========================================================================================
DEMOGRAPHIC_INPUTS = ["race", "ethnicity", "sex"]
GROUP_CONTRASTS = [  # (column, group, reference group)
    ("race", "Black or African American", "White"),
    ("race", "Asian", "White"),
    ("race", "American Indian or Alaska Native", "White"),
    ("ethnicity", "Hispanic or Latino", "Not Hispanic or Latino"),
    ("sex", "Female", "Male"),
]
MIN_GROUP_LOANS = 100            # loans from each group a lender needs for the lender-by-lender view


def shrink(estimate, se):
    """Partial pooling: pull each lender's estimate toward the average, more so when it is noisy."""
    centre = np.average(estimate, weights=1 / se ** 2)
    tau2 = max(np.var(estimate) - np.mean(se ** 2), 1e-9)
    return centre + tau2 / (tau2 + se ** 2) * (estimate - centre)


def load_lender_names(path):
    """LEI -> name from a JSON object {lei: name} or a CSV with columns lei,name. None if no file given."""
    if not path:
        return None
    if path.endswith(".json"):
        return pd.Series(json.load(open(path)))
    return pd.read_csv(path).set_index("lei")["name"]


EVENNESS_GROUPS = ["Black or African American", "Hispanic or Latino", "Asian", "Female"]


def lender_gaps(nc, col, grp, ref, min_loans=MIN_GROUP_LOANS):
    """Per lender: mean leftover price for `grp` minus for `ref` (percentage points), with its
    standard error and a shrunk value. Lenders need >= min_loans loans from each group."""
    s = nc[nc[col].isin([grp, ref])].assign(in_group=lambda x: x[col] == grp)
    st = s.groupby(["lei", "in_group"]).leftover.agg(["mean", "var", "size"]).unstack()
    t = pd.DataFrame({"n_group": st["size"][True], "n_reference": st["size"][False],
                      "gap": st["mean"][True] - st["mean"][False],
                      "gap_se": np.sqrt(st["var"][True] / st["size"][True] + st["var"][False] / st["size"][False])})
    t = t[(t.n_group >= min_loans) & (t.n_reference >= min_loans)].dropna()
    if len(t) >= 5:
        t["gap_shrunk"] = shrink(t.gap.values, t.gap_se.values)
    return t


def evenness_scores(nc, min_loans=MIN_GROUP_LOANS):
    """Fairness on price across groups, one score per lender.

    For each lender with enough loans from every group in EVENNESS_GROUPS: the average size
    (ignoring direction) of its shrunk price gaps in basis points. 0 = every group pays the same
    as its reference group at that lender; larger = bigger differences between groups.
    """
    contrasts = {g: (c, r) for c, g, r in GROUP_CONTRASTS if g in EVENNESS_GROUPS}
    gaps = pd.DataFrame({g: lender_gaps(nc, c, g, r, min_loans).get("gap_shrunk") for g, (c, r) in contrasts.items()})
    gaps = 100 * gaps.dropna()                                   # percentage points -> basis points
    out = gaps.rename(columns=lambda g: f"gap_bp_{g.split()[0].lower()}")
    out["mean_abs_gap_bp"] = gaps.abs().mean(axis=1)
    out["largest_gap_bp"] = gaps.abs().max(axis=1)
    return out.sort_values("mean_abs_gap_bp")


def run_demographics(pq_dir, out_dir, names_path=None):
    """Fit the price model with and without race, ethnicity and sex, and compare."""
    os.makedirs(out_dir, exist_ok=True)
    nc, _ = build_nc_sample(pq_dir)
    train, test = nc[nc.split == "train"], nc[nc.split == "test"]
    year_means = train.groupby("activity_year").spread.mean()
    year_mean = test.activity_year.map(year_means).values
    out = {}

    # A. Fit and lender ranking, without vs with demographic inputs
    designs = {"without": LenderDesign(train), "with": LenderDesign(train, DEMOGRAPHIC_INPUTS)}
    fitted = {}
    for label, d in designs.items():
        X_train = d.transform(train)
        gram = Gram.from_data(X_train, train.spread)
        X_test = d.transform(test)
        fitted[label] = dict(design=d, X_train=X_train, gram=gram,
                             levels=fit_ols(d, gram), slopes=fit_ols(d, gram, lender_slopes=True))
        out[f"fit_{label}_demographics"] = {
            m: score_predictions(test.spread, fitted[label][m].predict(X_test), year_mean)
            for m in ["levels", "slopes"]}
    a0, a1 = fitted["without"]["levels"].lender_intercepts, fitted["with"]["levels"].lender_intercepts
    cheapest = lambda a: set(np.argsort(a)[:10])
    out["lender_ranking_change"] = dict(
        spearman_lender_levels=float(spearmanr(a0, a1).correlation),
        cheapest_10_overlap=len(cheapest(a0) & cheapest(a1)))

    # B. Price gaps by group: raw difference, and the OLS coefficient with lender-clustered 95% interval
    f = fitted["with"]
    use = model_columns(f["design"])
    cov = clustered_covariance(f["X_train"], train.spread, f["levels"], f["gram"], use,
                               f["X_train"][:, f["design"].intercept_cols])
    names = list(f["design"].pooled.get_feature_names_out())
    gaps = []
    for col, grp, ref in GROUP_CONTRASTS:
        vec = np.zeros(len(use))
        vec[names.index(f"cat__{col}_{grp}")], vec[names.index(f"cat__{col}_{ref}")] = 1, -1
        est, se = vec @ f["levels"].weights[use], float(np.sqrt(vec @ cov @ vec))
        gaps.append(dict(group=grp, reference=ref, loans_in_group=int((nc[col] == grp).sum()),
                         raw_gap=float(nc.spread[nc[col] == grp].mean() - nc.spread[nc[col] == ref].mean()),
                         adjusted_gap=float(est), ci_low=float(est - 1.96 * se), ci_high=float(est + 1.96 * se)))
    out["price_gaps_by_group"] = gaps

    # C. Lender by lender: leftover price from the model WITHOUT demographics, compared between groups
    d0 = fitted["without"]["design"]
    nc = nc.assign(leftover=nc.spread.values - fitted["without"]["slopes"].predict(d0.transform(nc)))
    lender_names = load_lender_names(names_path)
    frames, summary = [], {}
    for col, grp, ref in GROUP_CONTRASTS:
        t = lender_gaps(nc, col, grp, ref)
        if len(t) < 5:
            continue
        t["group"], t["reference"] = grp, ref
        if lender_names is not None:
            t["name"] = t.index.map(lender_names)
        summary[grp] = dict(lenders=len(t), median_gap=float(t.gap.median()),
                            group_pays_more_clearly=int((t.gap - 1.96 * t.gap_se > 0).sum()),
                            group_pays_less_clearly=int((t.gap + 1.96 * t.gap_se < 0).sum()))
        frames.append(t.reset_index())
    out["lender_by_lender_summary"] = summary

    # D. Which lenders price most evenly across groups? Plus a stability check on two random halves.
    even = evenness_scores(nc)
    even["loans"] = nc.groupby("lei").size().reindex(even.index)
    if lender_names is not None:
        even["name"] = even.index.map(lender_names)
    half = np.random.RandomState(5).rand(len(nc)) < 0.5
    a, b = evenness_scores(nc[half], MIN_GROUP_LOANS // 2), evenness_scores(nc[~half], MIN_GROUP_LOANS // 2)
    both = a.mean_abs_gap_bp.to_frame("a").join(b.mean_abs_gap_bp.rename("b"), how="inner").loc[lambda d: d.index.isin(even.index)]
    k = 10
    out["evenness"] = dict(
        lenders_ranked=len(even), groups=EVENNESS_GROUPS,
        median_mean_abs_gap_bp=float(even.mean_abs_gap_bp.median()),
        split_half_spearman=float(spearmanr(both.a, both.b).correlation),
        most_even_10_overlap_between_halves=len(set(both.a.nsmallest(k).index) & set(both.b.nsmallest(k).index)),
        least_even_10_overlap_between_halves=len(set(both.a.nlargest(k).index) & set(both.b.nlargest(k).index)))
    even.reset_index().to_csv(os.path.join(out_dir, "lender_evenness.csv"), index=False)

    with open(os.path.join(out_dir, "demographics_results.json"), "w") as fh:
        json.dump(out, fh, indent=2, default=float)
    pd.DataFrame(gaps).to_csv(os.path.join(out_dir, "price_gaps_by_group.csv"), index=False)
    pd.concat(frames).to_csv(os.path.join(out_dir, "price_gaps_by_lender.csv"), index=False)

    pd.set_option("display.width", 200)
    for label in ["without", "with"]:
        r = out[f"fit_{label}_demographics"]
        print(f"{label:7s} demographics: within-year variance explained  levels "
              f"{100 * r['levels']['within_year_var_explained']:.2f}%  slopes {100 * r['slopes']['within_year_var_explained']:.2f}%")
    print("lender ranking change:", out["lender_ranking_change"])
    print(pd.DataFrame(gaps).round(3).to_string(index=False))
    print(json.dumps(summary, indent=1))


# ========================================================================================
# 7. COMMANDS
# ========================================================================================
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p_prep = sub.add_parser("prep", help="convert raw HMDA CSVs to parquet (run once)")
    p_fit = sub.add_parser("fit", help="fit and test the price models")
    p_year = sub.add_parser("by-year", help="results by year, and a model per year")
    p_demo = sub.add_parser("demographics", help="price model with and without race, ethnicity and sex")
    p_all = sub.add_parser("all", help="prep, fit and by-year in order")
    for p in (p_prep, p_all):
        p.add_argument("--raw", required=True, help="folder with NC/, SC/, TX/ subfolders of HMDA CSVs")
    for p in (p_prep, p_fit, p_year, p_demo, p_all):
        p.add_argument("--pq", required=True, help="folder for the parquet files (<pq>/NC/state_NC_2024.parquet)")
    for p in (p_fit, p_year, p_demo, p_all):
        p.add_argument("--out", default="outputs", help="folder for the result files")
    for p in (p_demo, p_all):
        p.add_argument("--names", default=None, help="optional lender names: JSON {lei: name} or CSV lei,name")
    args = parser.parse_args()

    if args.command in ("prep", "all"):
        for state in STATES:
            prep_state(args.raw, args.pq, state)
    if args.command in ("fit", "all"):
        run_fit(args.pq, args.out)
    if args.command in ("by-year", "all"):
        run_by_year(args.pq, args.out)
    if args.command in ("demographics", "all"):
        run_demographics(args.pq, args.out, args.names)


if __name__ == "__main__":
    main()
