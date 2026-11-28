# Fraud Risk Model: exact code reference (what we actually wrote and ran)

Source: GitHub repo dpathriya8-maker/cost-sensitive-fraud-risk-model, the same notebook DP ran on Kaggle on 17 Nov 2026 (the laptop copy only adds `%pip install` cells). Use this doc to quote real code. Explanations of WHY are in `claude/fraud-knowledge-pack.md`. Every line comment (# ...) was written for DP.

## Contents
1. notebooks/fraud_pipeline.ipynb (§0–§10, code + section notes)
2. src/fraud_service.py
3. api/main.py
4. tests/test_api.py
5. Dockerfile + requirements-serve.txt
6. notebooks/concepts_playground.ipynb (by-hand demos)


---

# 1. notebooks/fraud_pipeline.ipynb

# Cost-Sensitive Fraud Risk Model: main pipeline notebook
This ONE notebook grows step by step: each step adds a new section (§1, §2, ...).
**Kaggle:** attach the competition data "IEEE-CIS Fraud Detection", then Run All.
**Laptop:** works on `data/sample/sample_50k.parquet` (made in §1 on Kaggle) or on the full CSVs in `data/raw/`.
Every line has a comment: `#` starts a comment, and Python ignores everything after it on that line.

## §0 Setup: where am I running, and where is the data?

```python
# [code cell 1]
from pathlib import Path          # Python built-in: Path = an object for file/folder paths (works on Windows + Linux)
import json                       # Python built-in: read/write .json files (text files holding dicts)
import numpy as np                # NumPy library, nickname "np": fast arrays + maths (np.log1p, np.nan)
import pandas as pd               # pandas library, nickname "pd": tables called DataFrames
import matplotlib.pyplot as plt   # matplotlib's plotting part, nickname "plt": draws charts

ON_KAGGLE = Path("/kaggle/input").exists()   # .exists() → True/False; this folder exists only inside Kaggle

if ON_KAGGLE:                                                   # if True → we are on Kaggle
    csv_path = next(Path("/kaggle/input").rglob("train_transaction.csv"))  # rglob = search all subfolders; next() = take the first match
    DATA_DIR = csv_path.parent                                  # .parent = the folder that contains that file
    OUT_DIR = Path("/kaggle/working")                           # Kaggle lets you save files only in this folder
else:                                                           # otherwise → we are on the laptop
    PROJECT_DIR = Path.cwd().parent                             # cwd = current folder (notebooks/); .parent = one level up = project folder
    DATA_DIR = PROJECT_DIR / "data" / "raw"                     # "/" between Paths joins them → project/data/raw
    OUT_DIR = PROJECT_DIR                                       # outputs go into the project folder itself

FIGURES_DIR = OUT_DIR / "reports" / "figures"                   # where plots get saved
FIGURES_DIR.mkdir(parents=True, exist_ok=True)                  # mkdir = make folder; parents=True: also make missing parent folders; exist_ok=True: no error if it exists
(OUT_DIR / "data" / "sample").mkdir(parents=True, exist_ok=True)  # same for the sample-data folder
RANDOM_SEED = 42                                                # fixed seed → the same "random" results every run (reproducible)
print("On Kaggle:", ON_KAGGLE, "| data folder:", DATA_DIR)      # print = show text; commas put spaces between items
```

```python
# [code cell 2]
def save_metrics(step_name, numbers):                            # def = define a function; step_name and numbers are its inputs
    """Add this step's numbers to reports/metrics.json (your REAL results file)."""  # docstring = description of the function
    file_name = "metrics_DEMO.json" if DEMO_MODE else "metrics.json"  # demo numbers are fake → keep them in a separate file
    metrics_path = OUT_DIR / "reports" / file_name                # path of the results file
    if metrics_path.exists():                                     # file already there from an earlier step?
        all_metrics = json.loads(metrics_path.read_text())        # read_text = file → string; json.loads = string → dict
    else:                                                         # first time
        all_metrics = {}                                          # {} = empty dict
    all_metrics[step_name] = numbers                              # dict[key] = value → add/replace this step's numbers
    metrics_path.write_text(json.dumps(all_metrics, indent=2))    # json.dumps = dict → text (indent=2 makes it readable); write_text saves it
    print("saved →", metrics_path)                                # confirm where it was saved
```

## §1 Load, merge, EDA: what does the data look like, and why does accuracy lie?

```python
# [code cell 3]
def shrink_floats(df):                                           # input: a DataFrame; output: the same table using less RAM
    """float64 (8 bytes per number) → float32 (4 bytes): halves RAM; precision is still plenty."""
    float_columns = df.select_dtypes("float64").columns           # select_dtypes = keep only columns of that type; .columns = their names
    df[float_columns] = df[float_columns].astype("float32")       # .astype = convert type; write the converted columns back
    return df                                                     # return = give the result back to whoever called the function

def make_demo_data(n_rows=40_000):                                # FAKE data with the same column names as IEEE-CIS (practice only)
    rng = np.random.default_rng(RANDOM_SEED)                      # NumPy random generator (seeded → same fake data every run)
    demo = pd.DataFrame({
        "TransactionID": np.arange(2_987_000, 2_987_000 + n_rows),  # ids like the real data
        "TransactionDT": np.sort(rng.integers(86_400, 86_400 * 183, n_rows)),  # seconds over ~6 months, sorted in time
        "TransactionAmt": np.round(rng.lognormal(4, 1, n_rows), 2).astype("float32"),  # skewed amounts (many small, few big)
        "ProductCD": rng.choice(list("WCRHS"), n_rows, p=[0.74, 0.12, 0.06, 0.05, 0.03]),  # product code
        "card1": rng.integers(1000, 18000, n_rows),               # card id-like number
        "card4": rng.choice(["visa", "mastercard", "discover", None], n_rows, p=[0.6, 0.3, 0.05, 0.05]),  # card brand (some missing)
        "P_emaildomain": rng.choice(["gmail.com", "yahoo.com", "hotmail.com", None], n_rows),  # email domain
    })
    for v in range(1, 6):                                         # 5 numeric "V" columns, 70% missing like the real ones
        values = rng.normal(size=n_rows).astype("float32")
        values[rng.random(n_rows) < 0.7] = np.nan
        demo[f"V{v}"] = values
    demo["id_01"] = np.where(rng.random(n_rows) < 0.25, rng.normal(size=n_rows), np.nan).astype("float32")  # identity: ~25% present
    demo["DeviceType"] = np.where(demo["id_01"].notna(), rng.choice(["mobile", "desktop"], n_rows), None)
    risk = (0.9 * (demo["ProductCD"] == "C") + 0.6 * np.log1p(demo["TransactionAmt"]) / 5   # a made-up pattern so models can learn something
            + 0.5 * demo["id_01"].notna() + rng.normal(0, 0.6, n_rows))
    demo["isFraud"] = (risk > np.quantile(risk, 0.965)).astype(int)  # top 3.5% "risk" → fraud = 1
    return demo

DEMO_MODE = False                                                 # becomes True only if no real data is found
sample_file = OUT_DIR / "data" / "sample" / "sample_50k.parquet"  # .parquet = compact, fast table file format
if (DATA_DIR / "train_transaction.csv").exists():                 # full data available? (always on Kaggle)
    transactions_df = shrink_floats(pd.read_csv(DATA_DIR / "train_transaction.csv"))  # pd.read_csv = CSV file → DataFrame
    identity_df = shrink_floats(pd.read_csv(DATA_DIR / "train_identity.csv"))        # second table: device/browser info
    print("transactions:", transactions_df.shape, "| identity:", identity_df.shape)  # .shape = (rows, columns)
    fraud_df = transactions_df.merge(                             # .merge = join two tables (like SQL JOIN)
        identity_df,                                              # the right-hand table
        on="TransactionID",                                       # on = the shared key column used to match rows
        how="left")                                               # how="left" = keep EVERY transaction; NaN where no identity row
    del transactions_df, identity_df                              # del = delete these names → frees RAM (we only need fraud_df now)
elif sample_file.exists():                                        # laptop: the 50K sample downloaded from Kaggle
    fraud_df = pd.read_parquet(sample_file)                       # pd.read_parquet = .parquet file → DataFrame
else:                                                             # laptop with NO data at all → practice mode
    DEMO_MODE = True                                              # from here on, numbers are FAKE (saved to metrics_DEMO.json)
    print("⚠ No data found → DEMO MODE: making a small FAKE fraud-like table so you can run and study every cell.")
    print("  For REAL numbers: run this notebook on Kaggle, or put the Kaggle sample in data/sample/.")
    fraud_df = make_demo_data()                                   # function defined just above
n_merged_columns = fraud_df.shape[1]                              # shape[1] = number of columns; remember it before we add new ones
print("merged table:", fraud_df.shape)                            # expected on full data ≈ (590540, 434)
```

```python
# [code cell 4]
fraud_rate = fraud_df["isFraud"].mean()                           # df["col"] = one column; .mean() of 0/1 values = share of 1s = fraud rate
print(fraud_df["isFraud"].value_counts())                         # .value_counts() = how many rows have each value (0s and 1s)
print(f"fraud rate = {fraud_rate:.2%}")                           # f-string: {x:.2%} prints 0.035 as 3.50%

always_legit_accuracy = 1 - fraud_rate                            # a "model" that always says 0 (legit) is right on every legit row
print(f"'never fraud' model → accuracy = {always_legit_accuracy:.2%}, frauds caught = 0")  # high accuracy, zero value
```

```python
# [code cell 5]
has_identity_share = fraud_df["id_01"].notna().mean()             # .notna() = True where NOT missing; mean = share of rows with identity info
missing_share = fraud_df.isna().mean()                            # .isna() on the whole table → True where missing; mean per column = share missing
missing_share = missing_share.sort_values(ascending=False)        # sort from most-missing to least-missing
n_mostly_empty = int((missing_share > 0.5).sum())                 # (x > 0.5) → True/False per column; .sum() counts the Trues; int() = plain integer
print(f"rows with identity info: {has_identity_share:.1%}")       # .1% = percent with 1 decimal
print("columns more than 50% empty:", n_mostly_empty, "of", n_merged_columns)
missing_share.head(8)                                             # .head(8) = first 8 rows; the last line of a cell gets displayed
```

```python
# [code cell 6]
fraud_by_product = (fraud_df                                      # brackets ( ) let one statement run over several lines
    .groupby("ProductCD")["isFraud"]                              # split rows by product code, look at isFraud inside each group
    .agg(["mean", "count"])                                       # .agg = several summaries at once: mean (= fraud rate) and count (= rows)
    .sort_values("mean", ascending=False))                        # highest fraud rate first
fraud_by_product                                                  # display the small table
```

```python
# [code cell 7]
figure, axis = plt.subplots(figsize=(7, 4))                       # plt.subplots = new empty chart; figsize = (width, height) in inches
for label_value, label_name in [(0, "legit"), (1, "fraud")]:      # loop twice: first (0, "legit"), then (1, "fraud")
    is_this_class = fraud_df["isFraud"] == label_value            # == gives True/False per row (a "mask")
    amounts = fraud_df.loc[is_this_class, "TransactionAmt"]       # .loc[rows, column] = pick the rows where mask is True, amount column
    axis.hist(np.log1p(amounts),                                  # hist = histogram; np.log1p(x) = log(1 + x), squashes huge amounts
              bins=60,                                            # 60 bars
              alpha=0.5,                                          # 50% see-through, so both colours are visible
              density=True,                                       # scale each class to area 1, so fraud (rare) and legit are comparable
              label=label_name)                                   # name used in the legend
axis.set_xlabel("log(1 + TransactionAmt)")                        # x-axis title
axis.set_ylabel("density (each class scaled to area 1)")          # y-axis title
axis.legend()                                                     # show the colour key
figure.savefig(FIGURES_DIR / "01_amount_by_class.png", dpi=120, bbox_inches="tight")  # save the picture; dpi = sharpness
```

```python
# [code cell 8]
SECONDS_PER_DAY = 24 * 60 * 60                                    # 86,400 seconds in a day
fraud_df["day"] = fraud_df["TransactionDT"] // SECONDS_PER_DAY    # TransactionDT is in seconds; // = whole-number division → day number
daily_fraud_rate = fraud_df.groupby("day")["isFraud"].mean()      # fraud rate for each day
n_days = int(fraud_df["day"].max() - fraud_df["day"].min()) + 1   # .max()/.min() = largest/smallest day → how many days of data
print("data covers", n_days, "days")                              # expected ≈ 182 days (about 6 months)
weekly_average = daily_fraud_rate.rolling(7).mean()               # .rolling(7).mean() = average of each 7-day window (smooths noise)
axis = weekly_average.plot(figsize=(7, 3), title="fraud rate, 7-day average")  # pandas .plot() draws a line chart directly
axis.figure.savefig(FIGURES_DIR / "01_fraud_rate_over_time.png", dpi=120, bbox_inches="tight")
```

```python
# [code cell 9]
if ON_KAGGLE:                                                     # only on Kaggle: make the small file for the laptop
    laptop_sample = fraud_df.sample(n=50_000, random_state=RANDOM_SEED)  # .sample(n=...) = pick random rows; 50_000 is just 50000 (underscore for readability)
    laptop_sample.to_parquet(sample_file)                         # save it; download it from Kaggle's Output panel into data/sample/

save_metrics("step01_eda", {                                      # save this step's REAL numbers
    "n_rows": int(len(fraud_df)),                                 # len(table) = number of rows
    "n_columns_after_merge": int(n_merged_columns),
    "fraud_rate": round(float(fraud_rate), 5),                    # round(x, 5) = keep 5 decimals; float() = plain Python number
    "always_legit_accuracy": round(float(always_legit_accuracy), 5),
    "share_rows_with_identity": round(float(has_identity_share), 4),
    "n_columns_over_50pct_missing": n_mostly_empty,
    "n_days": n_days,
})
```

## §2 Time-based split: train on the past, check on the future
train = first 70% of time · valid = next 15% (tuning, early stopping, calibration) · test = last 15% (touched ONCE, at the end)

```python
# [code cell 10]
NOT_FEATURES = ["TransactionID",                                  # just a row ID: no meaning, the model would memorise it
                "isFraud",                                        # the answer (label): must never be an input!
                "TransactionDT",                                  # raw time: keeps growing, so future values never appear in training
                "day"]                                            # also time (we made it in §1)
feature_columns = [column for column in fraud_df.columns          # list comprehension: go through every column name...
                   if column not in NOT_FEATURES]                 # ...and keep it only if it is not in the NOT_FEATURES list
text_columns = [column for column in feature_columns              # same pattern: keep columns...
                if not pd.api.types.is_numeric_dtype(fraud_df[column])]  # ...whose type is NOT a number (e.g. "visa", "gmail.com")
for column in text_columns:                                       # loop over each text column
    fraud_df[column] = fraud_df[column].astype("category")        # "category" type = text stored as codes; LightGBM/XGBoost/CatBoost can use it directly
print(len(feature_columns), "features,", len(text_columns), "of them text/category")  # len(list) = number of items
```

```python
# [code cell 11]
time_values = fraud_df["TransactionDT"]                           # the time column (seconds)
valid_start_time = time_values.quantile(0.70)                     # .quantile(0.70) = the time before which 70% of transactions happened
test_start_time = time_values.quantile(0.85)                      # the time before which 85% happened

is_train = time_values < valid_start_time                         # True for the oldest 70% of rows
is_valid = (time_values >= valid_start_time) & (time_values < test_start_time)  # & = AND (both conditions True) → the middle 15%
is_test = time_values >= test_start_time                          # True for the newest 15%

train_df = fraud_df[is_train]                                     # df[mask] = keep only the rows where the mask is True
valid_df = fraud_df[is_valid]
test_df = fraud_df[is_test]

for split_name, split_df in [("train", train_df), ("valid", valid_df), ("test", test_df)]:  # loop over 3 (name, table) pairs
    first_day, last_day = int(split_df["day"].min()), int(split_df["day"].max())  # first and last day number in this split
    print(f"{split_name:5s} rows={len(split_df):>7,} days {first_day}-{last_day} "  # :5s = pad name to 5 chars; :>7, = right-align with commas
          f"fraud rate={split_df['isFraud'].mean():.2%}")       # fraud rate inside this split
```

```python
# [code cell 12]
X_train, y_train = train_df[feature_columns], train_df["isFraud"]  # X = inputs (features table), y = answers (0/1 labels)
X_valid, y_valid = valid_df[feature_columns], valid_df["isFraud"]  # a, b = c, d → assigns c to a and d to b in one line
X_test, y_test = test_df[feature_columns], test_df["isFraud"]
print("X_train", X_train.shape, "| X_valid", X_valid.shape, "| X_test", X_test.shape)
```

### Leakage demo (optional, ~5 min on Kaggle): random split vs time split
Same model, same amount of data. The ONLY difference is how we split.
AUC = how well the model ranks fraud above legit (1.0 = perfect, 0.5 = coin toss). Full meaning in Step 7.

```python
# [code cell 13]
RUN_LEAKAGE_DEMO = True                                           # set to False to skip this slow cell

if RUN_LEAKAGE_DEMO:
    import lightgbm as lgb                                        # LightGBM library (Step 6 explains it); nickname lgb
    from sklearn.model_selection import train_test_split          # scikit-learn helper: RANDOM split of rows
    from sklearn.metrics import roc_auc_score                     # scikit-learn: computes ROC-AUC from labels + scores

    def quick_model_auc(X_fit, y_fit, X_check, y_check):          # train on (X_fit, y_fit), measure AUC on (X_check, y_check)
        quick_model = lgb.LGBMClassifier(n_estimators=300,        # 300 small trees
                                         learning_rate=0.05,      # how big each correction step is
                                         num_leaves=64,           # how complex each tree may be
                                         random_state=RANDOM_SEED,
                                         verbose=-1)              # -1 = don't print training logs
        quick_model.fit(X_fit, y_fit)                             # .fit = learn from data
        fraud_scores = quick_model.predict_proba(X_check)[:, 1]   # predict_proba → [P(legit), P(fraud)] per row; [:, 1] = all rows, column 1 = P(fraud)
        return roc_auc_score(y_check, fraud_scores)               # compare true labels with scores → one number

    time_split_auc = quick_model_auc(X_train, y_train, X_valid, y_valid)  # honest: learn on the past, check on the future

    past_rows = pd.concat([train_df, valid_df])                   # pd.concat = stack tables on top of each other (same 85% of rows)
    random_fit_df, random_check_df = train_test_split(            # shuffle those rows randomly and cut them into two parts
        past_rows,
        test_size=len(valid_df),                                  # check part has the SAME size as valid_df → a fair comparison
        random_state=RANDOM_SEED,
        stratify=past_rows["isFraud"])                            # stratify = keep the same fraud % in both parts
    random_split_auc = quick_model_auc(random_fit_df[feature_columns], random_fit_df["isFraud"],
                                       random_check_df[feature_columns], random_check_df["isFraud"])  # leaky: future rows mixed into training

    print(f"time split AUC   = {time_split_auc:.4f}  (honest)")
    print(f"random split AUC = {random_split_auc:.4f}  (usually HIGHER = too optimistic)")
```

```python
# [code cell 14]
split_numbers = {                                                 # this step's REAL numbers
    "train_rows": int(len(train_df)), "valid_rows": int(len(valid_df)), "test_rows": int(len(test_df)),
    "train_fraud_rate": round(float(y_train.mean()), 5),
    "valid_fraud_rate": round(float(y_valid.mean()), 5),
    "test_fraud_rate": round(float(y_test.mean()), 5),
    "n_features": len(feature_columns),
}
if RUN_LEAKAGE_DEMO:                                              # add the demo results only if the demo ran
    split_numbers["leakage_demo_time_split_auc"] = round(float(time_split_auc), 4)
    split_numbers["leakage_demo_random_split_auc"] = round(float(random_split_auc), 4)
save_metrics("step02_split", split_numbers)
```

## §3 Three boosters on the time split: LightGBM vs XGBoost vs CatBoost (+ class imbalance)
All three: same X_train / X_valid from §2 · early stopping on VALID PR-AUC · test set still untouched.

```python
# [code cell 15]
import time                                                       # Python built-in: measure how long training takes
import joblib                                                     # save / load trained models as files
import lightgbm as lgb                                            # LightGBM library, nickname lgb
import xgboost as xgb                                             # XGBoost library, nickname xgb
from catboost import CatBoostClassifier                           # CatBoost: import just the classifier class
from sklearn.metrics import average_precision_score, roc_auc_score  # sklearn: PR-AUC (average precision) and ROC-AUC

FAST_MODE = True                                                  # True = quicker first run (bigger steps, fewer rounds); False = slower, usually a bit better
LEARNING_RATE = 0.1 if FAST_MODE else 0.03                        # one-line if/else: step size of each tree
MAX_ROUNDS = 1000 if FAST_MODE else 5000                          # upper limit on trees; early stopping usually stops sooner
PATIENCE = 100 if FAST_MODE else 200                              # stop if valid PR-AUC hasn't improved for this many rounds

n_fraud = int(y_train.sum())                                      # y is 0/1, so the sum = number of fraud rows
n_legit = int(len(y_train) - n_fraud)                             # everything else is legit
imbalance_ratio = n_legit / n_fraud                               # ≈ 27: legit rows per fraud row
USE_CLASS_WEIGHT = False                                          # False = keep natural ratio (honest probabilities); True = weight fraud rows ×ratio
positive_weight = imbalance_ratio if USE_CLASS_WEIGHT else 1.0    # passed to every model as scale_pos_weight
(OUT_DIR / "models").mkdir(parents=True, exist_ok=True)           # folder for saved models
print(f"fraud={n_fraud:,} legit={n_legit:,} ratio={imbalance_ratio:.1f} | weight used={positive_weight:.1f} | FAST_MODE={FAST_MODE}")
```

```python
# [code cell 16]
start = time.time()                                               # time.time() = seconds since 1970; difference = duration
lgb_model = lgb.LGBMClassifier(                                   # MAKE: an empty LightGBM model with its settings
    n_estimators=MAX_ROUNDS,                                      # max number of trees
    learning_rate=LEARNING_RATE,                                  # shrinkage per tree
    num_leaves=256,                                               # leaf-wise growth → cap the number of leaves per tree
    min_child_samples=100,                                        # each leaf needs ≥100 rows (stops tiny, memorised leaves)
    subsample=0.8, subsample_freq=1,                              # each tree sees a random 80% of rows (bagging inside boosting)
    colsample_bytree=0.5,                                         # each tree sees a random 50% of columns (de-correlates trees)
    scale_pos_weight=positive_weight,                             # class-imbalance weight (1.0 = off)
    metric="average_precision",                                   # the score to watch = PR-AUC
    random_state=RANDOM_SEED, verbose=-1)
lgb_model.fit(X_train, y_train,                                   # FIT: learn from train...
              eval_set=[(X_valid, y_valid)],                      # ...while scoring on valid after every tree
              callbacks=[lgb.early_stopping(PATIENCE),            # stop when valid PR-AUC stops improving
                         lgb.log_evaluation(100)])                # print progress every 100 trees
lgb_seconds = time.time() - start
print(f"LightGBM best round = {lgb_model.best_iteration_}, time = {lgb_seconds:.0f}s")
```

```python
# [code cell 17]
start = time.time()
xgb_model = xgb.XGBClassifier(                                    # MAKE: XGBoost model
    n_estimators=MAX_ROUNDS,
    learning_rate=LEARNING_RATE,
    max_depth=8,                                                  # level-wise growth → cap the depth instead of leaves
    min_child_weight=5,                                           # minimum hessian sum in a leaf (XGBoost's "min rows")
    subsample=0.8, colsample_bytree=0.5,
    tree_method="hist",                                           # histogram binning = fast
    enable_categorical=True,                                      # use our "category" columns directly
    scale_pos_weight=positive_weight,
    eval_metric="aucpr",                                          # XGBoost's name for PR-AUC
    early_stopping_rounds=PATIENCE,                               # in XGBoost ≥2.0 this goes in the constructor
    random_state=RANDOM_SEED)
xgb_model.fit(X_train, y_train, eval_set=[(X_valid, y_valid)], verbose=100)  # FIT with valid monitoring
xgb_seconds = time.time() - start
print(f"XGBoost best round = {xgb_model.best_iteration}, time = {xgb_seconds:.0f}s")
```

```python
# [code cell 18]
def to_catboost_format(features_df):                              # CatBoost wants text categories as plain strings, no NaN
    catboost_df = features_df.copy()                              # .copy() so we don't change X_train itself
    for column in text_columns:                                   # text_columns was made in §2
        catboost_df[column] = (catboost_df[column]
                               .astype("object")                  # category → plain Python objects (so we can add a new value)
                               .fillna("missing"))                # NaN → the text "missing" = its own category
    return catboost_df

start = time.time()
cat_model = CatBoostClassifier(                                   # MAKE: CatBoost model
    iterations=MAX_ROUNDS,
    learning_rate=LEARNING_RATE,
    depth=8,                                                      # symmetric trees of depth 8
    eval_metric="PRAUC",                                          # CatBoost's name for PR-AUC
    early_stopping_rounds=PATIENCE,
    scale_pos_weight=positive_weight,
    cat_features=text_columns,                                    # tell CatBoost which columns are categories
    random_seed=RANDOM_SEED,
    verbose=100)
cat_model.fit(to_catboost_format(X_train), y_train,
              eval_set=(to_catboost_format(X_valid), y_valid),
              use_best_model=True)                                # keep the trees up to the best valid round
cat_seconds = time.time() - start
print(f"CatBoost best round = {cat_model.get_best_iteration()}, time = {cat_seconds:.0f}s")
```

```python
# [code cell 19]
valid_scores = {                                                  # dict: model name → P(fraud) for every valid row
    "LightGBM": lgb_model.predict_proba(X_valid)[:, 1],          # [:, 1] = column 1 = P(fraud)
    "XGBoost": xgb_model.predict_proba(X_valid)[:, 1],
    "CatBoost": cat_model.predict_proba(to_catboost_format(X_valid))[:, 1],
}
train_seconds = {"LightGBM": lgb_seconds, "XGBoost": xgb_seconds, "CatBoost": cat_seconds}

comparison_rows = []                                              # one dict per model → becomes a table
for model_name, fraud_scores in valid_scores.items():             # .items() = (key, value) pairs of the dict
    comparison_rows.append({
        "model": model_name,
        "valid_pr_auc": round(float(average_precision_score(y_valid, fraud_scores)), 4),  # PR-AUC: main metric
        "valid_roc_auc": round(float(roc_auc_score(y_valid, fraud_scores)), 4),           # ROC-AUC: for comparison
        "mean_predicted_p": round(float(fraud_scores.mean()), 4),  # vs real fraud rate → hint about calibration (Step 9)
        "train_seconds": round(train_seconds[model_name]),
    })
comparison_df = pd.DataFrame(comparison_rows).sort_values("valid_pr_auc", ascending=False)  # list of dicts → table, best first
print(f"real valid fraud rate = {y_valid.mean():.4f}")
comparison_df
```

```python
# [code cell 20]
joblib.dump(lgb_model, OUT_DIR / "models" / "lightgbm.joblib")    # joblib.dump(object, path) = save to disk
joblib.dump(xgb_model, OUT_DIR / "models" / "xgboost.joblib")
cat_model.save_model(str(OUT_DIR / "models" / "catboost.cbm"))     # CatBoost has its own save format
save_metrics("step03_models", {
    "fast_mode": FAST_MODE,
    "use_class_weight": USE_CLASS_WEIGHT,
    "imbalance_ratio": round(imbalance_ratio, 2),
    "models": comparison_df.to_dict(orient="records"),           # table → list of dicts (JSON-friendly)
    "best_rounds": {"LightGBM": int(lgb_model.best_iteration_),
                    "XGBoost": int(xgb_model.best_iteration),
                    "CatBoost": int(cat_model.get_best_iteration())},
})
```

## §4 Metrics: confusion matrix, precision / recall / F1, ROC curve vs PR curve (on VALID)
Test set still untouched. Uses valid_scores (dict of P(fraud) per model) from §3.

```python
# [code cell 21]
from sklearn.metrics import (confusion_matrix, precision_score, recall_score, f1_score,  # brackets ( ) let one import span lines
                             precision_recall_curve, roc_curve)

best_model_name = comparison_df.iloc[0]["model"]                  # .iloc[0] = first row of the table (sorted best PR-AUC first)
best_scores = valid_scores[best_model_name]                       # its P(fraud) for every valid row
predicted_at_half = (best_scores >= 0.5).astype(int)              # the "default" 0.5 threshold (Step 10 replaces it with a cost-based one)

tn, fp, fn, tp = confusion_matrix(y_valid, predicted_at_half).ravel()  # sklearn: [[TN, FP], [FN, TP]] → .ravel() flattens to 4 numbers
print(f"{best_model_name} @ threshold 0.5 → TP={tp:,} FP={fp:,} FN={fn:,} TN={tn:,}")
print(f"precision={precision_score(y_valid, predicted_at_half):.3f}  "
      f"recall={recall_score(y_valid, predicted_at_half):.3f}  "
      f"F1={f1_score(y_valid, predicted_at_half):.3f}  "
      f"FPR={fp / (fp + tn):.4f}")                                  # FPR = false alarms ÷ all real legit
```

```python
# [code cell 22]
figure, (roc_axis, pr_axis) = plt.subplots(1, 2, figsize=(12, 4.5))  # 1 row, 2 charts side by side
for model_name, fraud_scores in valid_scores.items():                # one line per model on each chart
    fpr_values, tpr_values, _ = roc_curve(y_valid, fraud_scores)      # ROC: for every threshold → (FPR, TPR=recall)
    roc_axis.plot(fpr_values, tpr_values, label=f"{model_name} (ROC-AUC {roc_auc_score(y_valid, fraud_scores):.3f})")
    precision_values, recall_values, _ = precision_recall_curve(y_valid, fraud_scores)  # PR: for every threshold → (precision, recall)
    pr_axis.plot(recall_values, precision_values, label=f"{model_name} (PR-AUC {average_precision_score(y_valid, fraud_scores):.3f})")

roc_axis.plot([0, 1], [0, 1], linestyle="--", color="grey", label="coin toss (0.5)")  # the ROC baseline
roc_axis.set_xlabel("FPR (share of legit flagged)"); roc_axis.set_ylabel("TPR = recall"); roc_axis.legend()
pr_axis.axhline(y_valid.mean(), linestyle="--", color="grey", label=f"baseline = fraud rate {y_valid.mean():.3f}")  # PR baseline
pr_axis.set_xlabel("recall"); pr_axis.set_ylabel("precision"); pr_axis.legend()
figure.savefig(FIGURES_DIR / "04_roc_vs_pr_curves.png", dpi=120, bbox_inches="tight")
```

```python
# [code cell 23]
def recall_at_precision(labels, scores, min_precision=0.5):       # business question: "if 50% of flags must be real, how much fraud do we catch?"
    precision_values, recall_values, _ = precision_recall_curve(labels, scores)
    ok = precision_values >= min_precision                        # True where precision is high enough
    return float(recall_values[ok].max()) if ok.any() else 0.0    # best recall among those points

metric_rows = []
for model_name, fraud_scores in valid_scores.items():
    metric_rows.append({
        "model": model_name,
        "pr_auc": round(float(average_precision_score(y_valid, fraud_scores)), 4),
        "roc_auc": round(float(roc_auc_score(y_valid, fraud_scores)), 4),
        "recall_at_precision_50": round(recall_at_precision(y_valid, fraud_scores, 0.5), 4),
    })
metrics_df = pd.DataFrame(metric_rows).sort_values("pr_auc", ascending=False)
save_metrics("step04_metrics", {
    "best_model": best_model_name,
    "at_threshold_0_5": {"tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
                         "precision": round(float(precision_score(y_valid, predicted_at_half)), 4),
                         "recall": round(float(recall_score(y_valid, predicted_at_half)), 4)},
    "per_model": metrics_df.to_dict(orient="records"),
})
metrics_df
```

## §5 Optuna tuning (TPE): best settings by VALID PR-AUC · test still untouched
Default: tune LightGBM only (fast). Set TUNE_ALL_THREE = True to also tune XGBoost and CatBoost (slower).

```python
# [code cell 24]
import optuna                                                     # Optuna library: automatic hyperparameter search
optuna.logging.set_verbosity(optuna.logging.WARNING)              # hide one-line-per-trial logs (we print our own summary)

N_TRIALS = 20 if FAST_MODE else 60                                # how many settings to try per model
TUNE_ALL_THREE = False                                            # True = also tune XGBoost + CatBoost

def lightgbm_objective(trial):                                    # Optuna calls this once per trial, passing a `trial` object
    settings = {                                                  # dict: setting name → value
        "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.2, log=True),   # number in [0.02, 0.2], log scale
        "num_leaves": trial.suggest_int("num_leaves", 16, 512, log=True),              # whole number in [16, 512]
        "min_child_samples": trial.suggest_int("min_child_samples", 20, 500, log=True),  # bigger = simpler trees
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.3, 1.0),         # share of columns per tree
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),                       # share of rows per tree
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),         # L2 penalty on leaf values
    }
    model = lgb.LGBMClassifier(n_estimators=MAX_ROUNDS, subsample_freq=1, metric="average_precision",
                               random_state=RANDOM_SEED, verbose=-1,
                               **settings)                        # ** = "unpack the dict" → learning_rate=..., num_leaves=..., ...
    model.fit(X_train, y_train, eval_set=[(X_valid, y_valid)],
              callbacks=[lgb.early_stopping(PATIENCE, verbose=False)])  # early stopping INSIDE every trial
    trial.set_user_attr("best_round", int(model.best_iteration_))      # remember how many trees this trial used
    fraud_scores = model.predict_proba(X_valid)[:, 1]
    return average_precision_score(y_valid, fraud_scores)          # the number Optuna tries to MAXIMISE

start = time.time()
lgb_study = optuna.create_study(direction="maximize",              # higher PR-AUC = better
                                sampler=optuna.samplers.TPESampler(seed=RANDOM_SEED),  # TPE = Bayesian search; seed = reproducible
                                study_name="lightgbm_valid_pr_auc")
lgb_study.optimize(lightgbm_objective, n_trials=N_TRIALS)          # run the search
print(f"LightGBM: {N_TRIALS} trials in {time.time() - start:.0f}s")
print("best valid PR-AUC:", round(lgb_study.best_value, 4), "| baseline from §3:",
      float(comparison_df.loc[comparison_df["model"] == "LightGBM", "valid_pr_auc"].iloc[0]))
print("best settings:", lgb_study.best_params)
```

```python
# [code cell 25]
trial_scores = np.array([t.value for t in lgb_study.trials])      # PR-AUC of every trial, in order
best_so_far = np.maximum.accumulate(trial_scores)                 # running max: best score seen up to each trial
figure, axis = plt.subplots(figsize=(7, 3.5))
axis.plot(trial_scores, "o", alpha=0.5, label="each trial")      # dots = individual trials
axis.plot(best_so_far, "-", label="best so far")                 # line = how the search improves
axis.set_xlabel("trial number"); axis.set_ylabel("valid PR-AUC"); axis.legend()
figure.savefig(FIGURES_DIR / "05_optuna_history.png", dpi=120, bbox_inches="tight")
```

```python
# [code cell 26]
def xgboost_objective(trial):                                     # same idea, XGBoost's setting names
    model = xgb.XGBClassifier(
        n_estimators=MAX_ROUNDS, tree_method="hist", enable_categorical=True,
        eval_metric="aucpr", early_stopping_rounds=PATIENCE, random_state=RANDOM_SEED,
        learning_rate=trial.suggest_float("learning_rate", 0.02, 0.2, log=True),
        max_depth=trial.suggest_int("max_depth", 4, 12),          # level-wise → tune depth
        min_child_weight=trial.suggest_float("min_child_weight", 1, 50, log=True),
        colsample_bytree=trial.suggest_float("colsample_bytree", 0.3, 1.0),
        subsample=trial.suggest_float("subsample", 0.5, 1.0),
        reg_lambda=trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True))
    model.fit(X_train, y_train, eval_set=[(X_valid, y_valid)], verbose=False)
    return average_precision_score(y_valid, model.predict_proba(X_valid)[:, 1])

def catboost_objective(trial):                                    # CatBoost's setting names
    model = CatBoostClassifier(
        iterations=MAX_ROUNDS, eval_metric="PRAUC", early_stopping_rounds=PATIENCE,
        cat_features=text_columns, random_seed=RANDOM_SEED, verbose=False,
        learning_rate=trial.suggest_float("learning_rate", 0.02, 0.2, log=True),
        depth=trial.suggest_int("depth", 4, 10),                  # symmetric trees → tune depth
        l2_leaf_reg=trial.suggest_float("l2_leaf_reg", 1, 30, log=True))
    model.fit(to_catboost_format(X_train), y_train, eval_set=(to_catboost_format(X_valid), y_valid), use_best_model=True)
    return average_precision_score(y_valid, model.predict_proba(to_catboost_format(X_valid))[:, 1])

tuned_studies = {"LightGBM": lgb_study}                           # model name → its finished study
if TUNE_ALL_THREE:
    for name, objective in [("XGBoost", xgboost_objective), ("CatBoost", catboost_objective)]:
        study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=RANDOM_SEED))
        study.optimize(objective, n_trials=max(10, N_TRIALS // 2))  # fewer trials: these are slower
        tuned_studies[name] = study
        print(f"{name}: best valid PR-AUC = {study.best_value:.4f}")
```

```python
# [code cell 27]
best_params = lgb_study.best_params                               # dict of the winning settings
final_model = lgb.LGBMClassifier(n_estimators=lgb_study.best_trial.user_attrs["best_round"] + 1,  # +1: rounds are counted from 0
                                 subsample_freq=1, random_state=RANDOM_SEED, verbose=-1, **best_params)
final_model.fit(X_train, y_train)                                 # retrain with the best settings and the best number of trees
final_model_name = "LightGBM (Optuna-tuned)"
final_valid_scores = final_model.predict_proba(X_valid)[:, 1]     # used by calibration (Step 9) and threshold (Step 10)
print(f"{final_model_name}: valid PR-AUC = {average_precision_score(y_valid, final_valid_scores):.4f}")
joblib.dump(final_model, OUT_DIR / "models" / "final_lightgbm_tuned.joblib")
save_metrics("step05_optuna", {
    "n_trials": N_TRIALS,
    "tuned": {name: {"best_valid_pr_auc": round(float(s.best_value), 4), "best_params": s.best_params}
              for name, s in tuned_studies.items()},            # dict comprehension: one entry per tuned model
    "final_model": final_model_name,
    "final_valid_pr_auc": round(float(average_precision_score(y_valid, final_valid_scores)), 4),
})
```

## §6 Calibration: are the fraud scores HONEST probabilities? (Brier, reliability curve, isotonic vs Platt)
Valid is cut in two by TIME: the earlier half fits the calibrator, the later half checks it.
Test is used only for the final report. Uses final_model and final_valid_scores from §5.

```python
# [code cell 28]
from sklearn.isotonic import IsotonicRegression                   # sklearn: a "staircase that only goes up" (monotonic fit)
from sklearn.linear_model import LogisticRegression               # sklearn: Platt scaling = logistic regression on the score
from sklearn.metrics import brier_score_loss                      # sklearn: Brier score = mean of (p - y)^2
from sklearn.calibration import calibration_curve                 # sklearn: the points of a reliability diagram

valid_middle_time = valid_df["TransactionDT"].median()            # pandas: the time that cuts valid into two equal halves
is_calib_part = (valid_df["TransactionDT"] < valid_middle_time).to_numpy()  # True = earlier half → fit the calibrator here
is_check_part = ~is_calib_part                                    # ~ = NOT (flip True/False) → later half → check here

raw_valid = np.asarray(final_valid_scores)                        # raw P(fraud) of the tuned LightGBM on valid (from §5)
labels_valid = y_valid.to_numpy()                                 # pandas Series → NumPy array of 0/1
raw_test = final_model.predict_proba(X_test)[:, 1]                # raw P(fraud) on test: column 1 = fraud
labels_test = y_test.to_numpy()

isotonic = IsotonicRegression(out_of_bounds="clip")               # clip = a score outside the seen range gets the edge value
isotonic.fit(raw_valid[is_calib_part], labels_valid[is_calib_part])  # learn the mapping raw score → honest probability
platt = LogisticRegression()                                      # learns 2 numbers a, b in p = 1 / (1 + e^-(a*score + b))
platt.fit(raw_valid[is_calib_part].reshape(-1, 1),                # .reshape(-1, 1) = turn a flat list into a 1-column table (sklearn wants 2-D X)
          labels_valid[is_calib_part])

def calibrated_versions(raw_scores):                              # the same scores in 3 versions, in a dict
    return {"raw": raw_scores,
            "platt": platt.predict_proba(raw_scores.reshape(-1, 1))[:, 1],
            "isotonic": isotonic.predict(raw_scores)}             # IsotonicRegression uses .predict (it's a regression)

check_versions = calibrated_versions(raw_valid[is_check_part])    # versions on the CHECK half (never used for fitting)
test_versions = calibrated_versions(raw_test)                     # versions on TEST (final report)
check_labels = labels_valid[is_check_part]
base_rate = labels_valid[is_calib_part].mean()                    # fraud rate of the calib half, e.g. ~0.035

calibration_rows = []
for version_name in ["raw", "platt", "isotonic"]:
    calibration_rows.append({
        "version": version_name,
        "check_brier": brier_score_loss(check_labels, check_versions[version_name]),          # lower = more honest
        "check_pr_auc": average_precision_score(check_labels, check_versions[version_name]),  # ranking quality
        "test_brier": brier_score_loss(labels_test, test_versions[version_name]),
        "test_pr_auc": average_precision_score(labels_test, test_versions[version_name]),
    })
always_base_rate = np.full(len(labels_test), base_rate)          # np.full = array of one repeated value: the "know-nothing" model
calibration_rows.append({"version": "always say base rate",
                         "check_brier": brier_score_loss(check_labels, np.full(len(check_labels), base_rate)),
                         "check_pr_auc": np.nan,                  # NaN: ranking is meaningless when every score is equal
                         "test_brier": brier_score_loss(labels_test, always_base_rate),
                         "test_pr_auc": np.nan})
calibration_df = pd.DataFrame(calibration_rows).round(5)
print("lower check Brier → better calibrated:",
      calibration_df.iloc[:3].sort_values("check_brier")["version"].tolist())
calibration_df
```

```python
# [code cell 29]
figure, axis = plt.subplots(figsize=(6, 5))
for version_name in ["raw", "isotonic"]:
    actual_rate, mean_predicted = calibration_curve(check_labels, check_versions[version_name],
                                                    n_bins=10, strategy="quantile")  # quantile = equal-count bins (fair under imbalance)
    axis.plot(mean_predicted, actual_rate, "o-", label=version_name)  # x = what the model said, y = what really happened
max_value = float(max(check_versions["raw"].max(), 0.05))
axis.plot([0, max_value], [0, max_value], "--", color="grey", label="perfect (diagonal)")
axis.set_xlabel("mean predicted P(fraud) in bin"); axis.set_ylabel("actual fraud rate in bin"); axis.legend()
axis.set_title("Reliability diagram on the check half of valid")
figure.savefig(FIGURES_DIR / "06_reliability_diagram.png", dpi=120, bbox_inches="tight")

calibrator = isotonic                                             # the CV's choice; the table above shows if Platt would be close
joblib.dump(calibrator, OUT_DIR / "models" / "isotonic_calibrator.joblib")  # the API (Step 11) loads this
save_metrics("step06_calibration", {
    "fit_rows": int(is_calib_part.sum()), "check_rows": int(is_check_part.sum()),
    "table": calibration_df.to_dict(orient="records"),
})
```

## §7 Expected-cost threshold: flag when p × amount > (1 − p) × false-alarm cost
Compare 4 decision rules by REAL dollars lost: flag nothing, threshold 0.5, max-F1 threshold, expected-cost rule.

```python
# [code cell 30]
FALSE_ALARM_COST = 10.0                                           # $ per good customer flagged (review + annoyance). A business ASSUMPTION: change it and re-run.

check_amounts = valid_df["TransactionAmt"].to_numpy()[is_check_part]  # $ amount of each check-half transaction
test_amounts = test_df["TransactionAmt"].to_numpy()

def total_cost(labels, flags, amounts):                           # $ lost by a set of flag / pass decisions
    missed_fraud = (labels == 1) & (~flags)                       # FN: fraud we let pass → we lose its amount
    false_alarm = (labels == 0) & flags                           # FP: good customer flagged → we pay FALSE_ALARM_COST
    return float(amounts[missed_fraud].sum() + FALSE_ALARM_COST * false_alarm.sum())

def cost_rule_flags(probs, amounts):                              # the expected-cost rule, one threshold per transaction
    return probs * amounts > (1 - probs) * FALSE_ALARM_COST       # same as: p > C_FP / (C_FP + amount)

check_probs = check_versions["isotonic"]                          # HONEST probabilities on the check half
precision_values, recall_values, thresholds = precision_recall_curve(check_labels, check_probs)
f1_values = 2 * precision_values * recall_values / (precision_values + recall_values + 1e-12)  # F1 at every threshold
best_f1_threshold = float(thresholds[np.argmax(f1_values[:-1])])  # [:-1]: the last P/R point has no threshold

def make_flags(policy, probs, amounts):                           # policy name → True/False per transaction
    if policy == "flag nothing":
        return np.zeros(len(probs), dtype=bool)                   # all False: let everything pass
    if policy == "threshold 0.5":
        return probs >= 0.5
    if policy == "max-F1 threshold":
        return probs >= best_f1_threshold
    return cost_rule_flags(probs, amounts)                        # "expected cost" (calibrated or raw)

policy_rows = []
for policy, version_name in [("flag nothing", "isotonic"), ("threshold 0.5", "isotonic"),
                             ("max-F1 threshold", "isotonic"), ("expected cost", "raw"),
                             ("expected cost", "isotonic")]:
    test_flags = make_flags(policy, test_versions[version_name], test_amounts)
    policy_rows.append({
        "rule": f"{policy} ({version_name} p)",
        "check_cost_$": round(total_cost(check_labels, make_flags(policy, check_versions[version_name], check_amounts), check_amounts)),
        "test_cost_$": round(total_cost(labels_test, test_flags, test_amounts)),
        "test_flagged": int(test_flags.sum()),
        "test_fraud_caught": int((test_flags & (labels_test == 1)).sum()),
    })
cost_df = pd.DataFrame(policy_rows).sort_values("check_cost_$")
print(f"max-F1 threshold = {best_f1_threshold:.3f} | false-alarm cost = ${FALSE_ALARM_COST:.0f}")
cost_df
```

```python
# [code cell 31]
average_fraud_amount = float(valid_df["TransactionAmt"].to_numpy()[is_calib_part & (labels_valid == 1)].mean())
formula_threshold = FALSE_ALARM_COST / (FALSE_ALARM_COST + average_fraud_amount)  # p* = C_FP / (C_FP + C_FN)
scan_thresholds = np.linspace(0.005, 0.6, 120)                    # 120 thresholds to try
scan_costs = [((check_probs < t) & (check_labels == 1)).sum() * average_fraud_amount   # missed frauds × average amount
              + ((check_probs >= t) & (check_labels == 0)).sum() * FALSE_ALARM_COST    # false alarms × false-alarm cost
              for t in scan_thresholds]                           # list comprehension: one total cost per threshold
best_scan_threshold = float(scan_thresholds[int(np.argmin(scan_costs))])
figure, axis = plt.subplots(figsize=(7, 3.5))
axis.plot(scan_thresholds, scan_costs)
axis.axvline(formula_threshold, linestyle="--", color="grey", label=f"formula p* = {formula_threshold:.3f}")
axis.axvline(best_scan_threshold, linestyle=":", color="black", label=f"scan minimum = {best_scan_threshold:.3f}")
axis.set_xlabel("one fixed threshold"); axis.set_ylabel("total $ cost (check half)"); axis.legend()
figure.savefig(FIGURES_DIR / "07_cost_vs_threshold.png", dpi=120, bbox_inches="tight")
print("calibrated p → the formula threshold should sit close to the scan minimum")

save_metrics("step07_cost", {
    "false_alarm_cost": FALSE_ALARM_COST, "max_f1_threshold": round(best_f1_threshold, 4),
    "average_fraud_amount": round(average_fraud_amount, 2),
    "formula_threshold": round(formula_threshold, 4), "scan_threshold": round(best_scan_threshold, 4),
    "policies": cost_df.to_dict(orient="records"),
})
```

## §8 SHAP: WHY did the model give this score? (TreeSHAP on the tuned LightGBM, on test rows)
Base value + all SHAP values = the model's output in log-odds, for every row (additivity).

```python
# [code cell 32]
try:
    import shap                                                   # SHAP library (explanations); Kaggle has it
except ImportError:
    raise ImportError("Run this once in a cell:  %pip install shap   then restart the kernel")

shap_sample = X_test.sample(n=min(2000, len(X_test)), random_state=RANDOM_SEED)  # 2,000 random test rows (all rows = slow)
explainer = shap.TreeExplainer(final_model)                       # TreeSHAP: exact and fast for tree models
shap_values = explainer(shap_sample)                              # Explanation object: .values, .base_values, .data
values_matrix = shap_values.values                                # NumPy array: rows × features, one push per feature
if values_matrix.ndim == 3:                                       # some shap versions return one block per class
    values_matrix = values_matrix[:, :, 1]                        # keep the "fraud" class block
base_value = float(np.ravel(shap_values.base_values)[0])          # the starting point, E[f(x)], in log-odds
print(f"base value = {base_value:.3f} log-odds ≈ {1 / (1 + np.exp(-base_value)):.3%} fraud")

raw_margin = final_model.predict(shap_sample, raw_score=True)     # LightGBM output in log-odds (before the sigmoid)
rebuilt = base_value + values_matrix.sum(axis=1)                  # base + sum of pushes, per row
print("additivity check, max |model − (base + SHAP sum)| =", float(np.abs(raw_margin - rebuilt).max()))  # ≈ 0
```

```python
# [code cell 33]
mean_abs_shap = (pd.Series(np.abs(values_matrix).mean(axis=0),   # average size of each feature's push
                           index=shap_sample.columns)
                 .sort_values(ascending=False))                   # biggest first
split_importance = (pd.Series(final_model.booster_.feature_importance(importance_type="split"),  # LightGBM: how often a feature is used to split
                              index=X_train.columns)
                    .sort_values(ascending=False))
importance_df = pd.DataFrame({"SHAP rank": list(mean_abs_shap.index[:10]),
                              "mean |SHAP|": mean_abs_shap.values[:10].round(4),
                              "split-count rank": list(split_importance.index[:10])})
print("SHAP and split-count rankings usually differ → split counts favour features with many unique values")
importance_df
```

```python
# [code cell 34]
shap.plots.beeswarm(shap_values, max_display=15, show=False)      # global: one dot per row per feature
plt.savefig(FIGURES_DIR / "08_shap_beeswarm.png", dpi=120, bbox_inches="tight"); plt.show()

riskiest_row = int(np.argmax(raw_margin))                          # position of the highest-scored row in the sample
shap.plots.waterfall(shap_values[riskiest_row], max_display=10, show=False)  # local: why THIS row got its score
plt.savefig(FIGURES_DIR / "08_shap_waterfall_riskiest.png", dpi=120, bbox_inches="tight"); plt.show()

row_pushes = pd.Series(values_matrix[riskiest_row], index=shap_sample.columns).sort_values(ascending=False)
reason_codes = [f"{name} = {shap_sample.iloc[riskiest_row][name]} (+{push:.2f})" for name, push in row_pushes.head(3).items()]
print("top-3 reason codes for the riskiest row:", reason_codes)
save_metrics("step08_shap", {
    "base_value_log_odds": round(base_value, 4),
    "additivity_max_error": float(np.abs(raw_margin - rebuilt).max()),
    "top10_mean_abs_shap": {name: round(float(v), 4) for name, v in mean_abs_shap.head(10).items()},
    "riskiest_row_reason_codes": reason_codes,
})
```

## §9 Drift: is the "future" (test period) different from training? PSI + KS on top SHAP features and on the score
PSI < 0.10 stable · 0.10–0.25 watch · > 0.25 major shift. KS = biggest gap between the two cumulative curves.

```python
# [code cell 35]
from scipy.stats import ks_2samp                                  # SciPy: two-sample Kolmogorov–Smirnov test

def psi_numeric(expected_values, actual_values, n_bins=10):      # PSI for a number column
    expected_values = expected_values[~np.isnan(expected_values)] # drop missing values (NaN)
    actual_values = actual_values[~np.isnan(actual_values)]
    edges = np.unique(np.quantile(expected_values, np.linspace(0, 1, n_bins + 1)))  # decile edges from TRAIN only
    if len(edges) < 3:                                            # almost constant column → nothing to compare
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf                         # open-ended first and last bins
    expected_share = np.histogram(expected_values, bins=edges)[0] / len(expected_values)  # % of train per bin
    actual_share = np.histogram(actual_values, bins=edges)[0] / len(actual_values)        # % of new data per bin
    expected_share = np.clip(expected_share, 1e-4, None)          # avoid log(0) and ÷0
    actual_share = np.clip(actual_share, 1e-4, None)
    return float(np.sum((actual_share - expected_share) * np.log(actual_share / expected_share)))

def psi_categorical(expected_series, actual_series):              # PSI for a text column: each category = one bin
    expected_share = expected_series.astype(str).value_counts(normalize=True)  # share of each category in train
    actual_share = actual_series.astype(str).value_counts(normalize=True)
    categories = expected_share.index.union(actual_share.index)   # every category seen in either period
    e = expected_share.reindex(categories, fill_value=0).clip(lower=1e-4)
    a = actual_share.reindex(categories, fill_value=0).clip(lower=1e-4)
    return float(((a - e) * np.log(a / e)).sum())

def verdict(psi_value):
    return "stable" if psi_value < 0.10 else ("watch" if psi_value <= 0.25 else "MAJOR")

drift_rows = []
for feature in mean_abs_shap.index[:10]:                          # the 10 features the model leans on most
    if feature in text_columns:
        value = psi_categorical(X_train[feature], X_test[feature])
        ks_stat, ks_p = np.nan, np.nan                            # KS needs numbers, so skip it for text
    else:
        train_numbers = X_train[feature].to_numpy(dtype=float)
        test_numbers = X_test[feature].to_numpy(dtype=float)
        value = psi_numeric(train_numbers, test_numbers)
        ks_result = ks_2samp(train_numbers[~np.isnan(train_numbers)], test_numbers[~np.isnan(test_numbers)])
        ks_stat, ks_p = float(ks_result.statistic), float(ks_result.pvalue)
    drift_rows.append({"feature": feature, "psi": round(value, 4), "ks": ks_stat, "ks_p_value": ks_p,
                       "verdict": verdict(value)})

honest_valid_scores = isotonic.predict(raw_valid)                  # calibrated scores on valid (out-of-sample)
honest_test_scores = test_versions["isotonic"]                     # calibrated scores on test
score_psi = psi_numeric(honest_valid_scores, honest_test_scores)
score_ks = ks_2samp(honest_valid_scores, honest_test_scores)
drift_rows.append({"feature": "MODEL SCORE (valid → test)", "psi": round(score_psi, 4), "ks": float(score_ks.statistic),
                   "ks_p_value": float(score_ks.pvalue), "verdict": verdict(score_psi)})
drift_df = pd.DataFrame(drift_rows).sort_values("psi", ascending=False)
drift_df
```

```python
# [code cell 36]
worst_numeric = next(f for f in drift_df["feature"] if f in X_train.columns and f not in text_columns)  # most-drifted number column
figure, axis = plt.subplots(figsize=(7, 3.5))
axis.hist(X_train[worst_numeric].dropna(), bins=50, density=True, alpha=0.5, label="train (expected)")
axis.hist(X_test[worst_numeric].dropna(), bins=50, density=True, alpha=0.5, label="test (actual)")
axis.set_title(f"{worst_numeric}: PSI = {drift_df.set_index('feature').loc[worst_numeric, 'psi']:.3f}")
axis.legend()
figure.savefig(FIGURES_DIR / "09_drift_worst_feature.png", dpi=120, bbox_inches="tight")

drift_reference = {}                                              # saved for the API (Step 11): train bins per number feature
for feature in mean_abs_shap.index[:10]:
    if feature in text_columns:
        continue                                                  # API drift check covers number columns
    train_numbers = X_train[feature].dropna().to_numpy(dtype=float)
    edges = np.unique(np.quantile(train_numbers, np.linspace(0, 1, 11)))   # decile edges from TRAIN
    if len(edges) < 3:
        continue                                                  # nearly constant column: skip
    open_edges = edges.copy()
    open_edges[0], open_edges[-1] = -np.inf, np.inf               # open-ended first/last bins
    expected_share = np.histogram(train_numbers, bins=open_edges)[0] / len(train_numbers)
    drift_reference[feature] = {"inner_edges": edges[1:-1].tolist(),          # JSON can't store infinity, so keep the inner edges
                                "expected_share": expected_share.tolist()}
(OUT_DIR / "models" / "drift_reference.json").write_text(json.dumps(drift_reference, indent=1))
save_metrics("step09_drift", {"rows": drift_df.replace({np.nan: None}).to_dict(orient="records")})
```

## §10 Export everything the API needs (Step 11)
models/ must hold 4 files: final_lightgbm_tuned.joblib (§5), isotonic_calibrator.joblib (§6),
drift_reference.json (§9) and feature_info.json (here). The API in api/main.py loads them once at startup.

```python
# [code cell 37]
import importlib.metadata                                         # Python built-in: read installed library versions
import platform                                                   # Python built-in: Python version

feature_info = {
    "feature_columns": list(X_train.columns),                     # EXACT column order the model was trained on
    "text_columns": list(text_columns),                           # these must become 'category' dtype at serving time
    "false_alarm_cost": FALSE_ALARM_COST,                         # $ per good customer flagged (from §7)
    "model_version": "lgbm-tuned-v1",                             # a name to return with every answer
}
(OUT_DIR / "models" / "feature_info.json").write_text(json.dumps(feature_info, indent=1))

serving_libraries = ["numpy", "pandas", "scikit-learn", "lightgbm", "shap", "scipy", "joblib"]
pinned_lines = [f"{name}=={importlib.metadata.version(name)}" for name in serving_libraries]  # e.g. "lightgbm==4.7.0"
(OUT_DIR / "reports" / "serving_versions.txt").write_text(
    f"# Python {platform.python_version()} trained this model. Copy these pins into requirements-serve.txt\n"
    + "\n".join(pinned_lines) + "\n")
print("\n".join(pinned_lines))
print("files in models/:", sorted(path.name for path in (OUT_DIR / "models").iterdir()))
```


---

# 2. src/fraud_service.py
```python
"""Fraud scoring logic used by the API (api/main.py).

Loads the 4 trained files ONCE, then:
  score(transaction)  -> honest fraud probability + FLAG/PASS decision + top-3 SHAP reasons
  drift(transactions) -> PSI per monitored feature against the training distribution
"""
import json                                    # read the .json files made in the notebook
from pathlib import Path                       # file paths that work on Windows and Linux

import joblib                                  # load the saved model / calibrator
import numpy as np                             # number arrays
import pandas as pd                            # tables (the model expects a DataFrame)
import shap                                    # TreeSHAP explanations


def psi_verdict(psi_value):
    """Rule of thumb: < 0.10 stable, 0.10-0.25 watch, > 0.25 major shift."""
    if psi_value < 0.10:
        return "stable"
    if psi_value <= 0.25:
        return "watch"
    return "MAJOR"


def to_json_value(value):
    """Turn NumPy / pandas values into plain Python values that JSON can carry."""
    if value is None or (isinstance(value, float) and np.isnan(value)) or pd.isna(value):
        return None
    if isinstance(value, (np.floating, float)):
        return float(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    return str(value)


class FraudScorer:
    """Everything the service needs, loaded once and kept in memory."""

    def __init__(self, model_dir):
        model_dir = Path(model_dir)
        self.model = joblib.load(model_dir / "final_lightgbm_tuned.joblib")        # tuned LightGBM (notebook §5)
        self.calibrator = joblib.load(model_dir / "isotonic_calibrator.joblib")    # isotonic translator (§6)
        info = json.loads((model_dir / "feature_info.json").read_text())           # column order etc. (§10)
        self.feature_columns = info["feature_columns"]
        self.text_columns = set(info["text_columns"])
        self.false_alarm_cost = float(info["false_alarm_cost"])
        self.model_version = info["model_version"]
        reference = json.loads((model_dir / "drift_reference.json").read_text())   # train bins (§9)
        self.drift_reference = {}
        for feature, value in reference.items():
            if isinstance(value, list):                    # older §9 format: a plain list of 11 decile edges
                n_bins = len(value) - 1
                value = {"inner_edges": value[1:-1], "expected_share": [1 / n_bins] * n_bins}
            self.drift_reference[feature] = value
        self.explainer = shap.TreeExplainer(self.model)                             # built once, reused per request

    def to_table(self, transactions):
        """List of dicts -> DataFrame with the EXACT training columns and types."""
        table = pd.DataFrame(transactions).reindex(columns=self.feature_columns)  # missing columns -> NaN, extra ones dropped
        for column in self.feature_columns:
            if column in self.text_columns:
                table[column] = table[column].astype("category")      # LightGBM maps these to its training categories
            else:
                table[column] = pd.to_numeric(table[column], errors="coerce").astype("float32")  # text like "abc" -> NaN
        return table

    def score(self, transaction):
        """One transaction (dict) -> decision dict."""
        table = self.to_table([transaction])
        raw_score = float(self.model.predict_proba(table)[:, 1][0])          # LightGBM's raw P(fraud)
        probability = float(self.calibrator.predict([raw_score])[0])         # honest P(fraud) after isotonic
        amount = float(transaction.get("TransactionAmt") or 0.0)
        flag = probability * amount > (1 - probability) * self.false_alarm_cost  # expected-cost rule from §7

        explanation = self.explainer(table)                                  # TreeSHAP for this one row
        pushes = np.asarray(explanation.values)[0]
        if pushes.ndim == 2:                                                 # some shap versions: one column per class
            pushes = pushes[:, 1]
        top_positions = np.argsort(-np.abs(pushes))[:3]                     # 3 biggest pushes (either direction)
        reasons = [{"feature": self.feature_columns[i],
                    "value": to_json_value(table.iloc[0, i]),
                    "shap": round(float(pushes[i]), 4),
                    "direction": "toward fraud" if pushes[i] > 0 else "toward legit"}
                   for i in top_positions]

        return {"fraud_probability": round(probability, 4),
                "raw_score": round(raw_score, 4),
                "decision": "FLAG" if flag else "PASS",
                "threshold_for_this_amount": round(self.false_alarm_cost / (self.false_alarm_cost + amount), 4) if amount > 0 else 1.0,
                "top_reasons": reasons,
                "model_version": self.model_version}

    def drift(self, transactions):
        """A batch of recent transactions -> PSI per monitored feature."""
        table = self.to_table(transactions)
        features = {}
        for feature, reference in self.drift_reference.items():
            values = table[feature].to_numpy(dtype=float)
            values = values[~np.isnan(values)]                               # ignore missing values
            if len(values) == 0:
                continue
            edges = np.concatenate([[-np.inf], reference["inner_edges"], [np.inf]])  # same bins as training
            actual_share = np.clip(np.histogram(values, bins=edges)[0] / len(values), 1e-4, None)
            expected_share = np.clip(np.array(reference["expected_share"]), 1e-4, None)
            psi_value = float(np.sum((actual_share - expected_share) * np.log(actual_share / expected_share)))
            features[feature] = {"psi": round(psi_value, 4), "status": psi_verdict(psi_value), "rows_used": int(len(values))}
        return {"rows_received": len(transactions),
                "features": features,
                "alarm": any(item["status"] == "MAJOR" for item in features.values())}
```


---

# 3. api/main.py
```python
"""Fraud risk scoring API.

Run on your laptop (from the project folder, in Anaconda Prompt):
    pip install -r requirements-serve.txt
    uvicorn api.main:app --reload --port 8000
Then open http://127.0.0.1:8000 for the phone-friendly demo page,
or http://127.0.0.1:8000/docs to try every endpoint.
"""
import os                                              # read environment variables (MODEL_DIR)
from contextlib import asynccontextmanager             # lets us run code at server start and stop
from pathlib import Path                               # find demo.html next to this file

from fastapi import FastAPI                            # the web framework
from fastapi.responses import HTMLResponse             # send a web page instead of JSON
from pydantic import BaseModel, ConfigDict, Field      # input/output schemas with automatic checking

from src.fraud_service import FraudScorer              # our scoring logic (src/fraud_service.py)

MODEL_DIR = os.getenv("MODEL_DIR", "models")           # folder with the 4 trained files; Docker sets it to /app/models
DEMO_PAGE = Path(__file__).parent / "demo.html"        # the small web form (api/demo.html)
state = {}                                             # holds the loaded scorer while the server runs


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["scorer"] = FraudScorer(MODEL_DIR)           # load ONCE at startup (not on every request)
    yield                                              # the server runs and answers requests here
    state.clear()                                      # tidy up when the server stops


app = FastAPI(title="Fraud risk scoring API", version="1.0", lifespan=lifespan)


class Transaction(BaseModel):
    """One transaction. Named fields are checked; any other IEEE-CIS column is also accepted."""
    model_config = ConfigDict(extra="allow")           # accept the other ~390 columns too
    TransactionAmt: float = Field(gt=0, description="amount in dollars, must be > 0")
    ProductCD: str | None = None
    card1: float | None = None
    P_emaildomain: str | None = None
    DeviceType: str | None = None


class Reason(BaseModel):
    feature: str
    value: float | str | None
    shap: float
    direction: str


class ScoreResponse(BaseModel):
    fraud_probability: float
    raw_score: float
    decision: str
    threshold_for_this_amount: float
    top_reasons: list[Reason]
    model_version: str


class DriftRequest(BaseModel):
    transactions: list[Transaction] = Field(min_length=50, description="at least 50 recent transactions")


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def demo_page():
    """Phone-friendly form that calls POST /score (open the server's address in any browser)."""
    return DEMO_PAGE.read_text(encoding="utf-8")


@app.get("/health")
def health():
    """Monitoring check: is the server up and the model loaded?"""
    return {"status": "ok", "model_loaded": "scorer" in state}


@app.post("/score", response_model=ScoreResponse)
def score(transaction: Transaction):
    """Score ONE transaction: honest probability, FLAG/PASS by expected cost, top-3 SHAP reasons."""
    return state["scorer"].score(transaction.model_dump())


@app.post("/drift")
def drift(request: DriftRequest):
    """PSI of recent transactions vs training, per monitored feature."""
    return state["scorer"].drift([item.model_dump() for item in request.transactions])
```


---

# 4. tests/test_api.py
```python
"""Quick API tests. Run from the project folder:  pytest -q
Needs the 4 trained files in models/ (notebook §10); otherwise the tests are skipped."""
from pathlib import Path

import pytest

MODEL_FILES = ["final_lightgbm_tuned.joblib", "isotonic_calibrator.joblib", "drift_reference.json", "feature_info.json"]
if not all((Path("models") / name).exists() for name in MODEL_FILES):
    pytest.skip("models/ is not filled yet: run the notebook up to §10 first", allow_module_level=True)

from fastapi.testclient import TestClient   # noqa: E402  (import after the skip check)
from api.main import app                    # noqa: E402

GOOD_TRANSACTION = {"TransactionAmt": 480.0, "ProductCD": "C", "P_emaildomain": "anonymous.com", "DeviceType": "mobile"}


def test_health():
    with TestClient(app) as client:          # "with" runs the startup (model loading) first
        reply = client.get("/health")
    assert reply.status_code == 200 and reply.json()["model_loaded"] is True


def test_score_good_transaction():
    with TestClient(app) as client:
        reply = client.post("/score", json=GOOD_TRANSACTION)
    body = reply.json()
    assert reply.status_code == 200
    assert 0.0 <= body["fraud_probability"] <= 1.0
    assert body["decision"] in {"FLAG", "PASS"}
    assert len(body["top_reasons"]) == 3


def test_score_rejects_bad_amount():
    with TestClient(app) as client:
        reply = client.post("/score", json={**GOOD_TRANSACTION, "TransactionAmt": "abc"})
    assert reply.status_code == 422          # Pydantic stops bad input before the model runs


def test_drift_needs_50_rows_and_returns_psi():
    with TestClient(app) as client:
        too_few = client.post("/drift", json={"transactions": [GOOD_TRANSACTION] * 10})
        enough = client.post("/drift", json={"transactions": [GOOD_TRANSACTION] * 60})
    assert too_few.status_code == 422
    assert enough.status_code == 200 and "features" in enough.json()
```


---

# 5. Dockerfile + requirements-serve.txt
```dockerfile
# Fraud risk scoring API in a container.
# Build:  docker build -t fraud-api .
# Run:    docker run -p 8000:8000 fraud-api      → open http://127.0.0.1:8000/docs
# Needs the 4 trained files in models/ (from the Kaggle run).

# 1. Small official Linux image with Python 3.13 (same Python as the Kaggle run that trained the model)
FROM python:3.13-slim

# 2. LightGBM needs the OpenMP runtime (libgomp1), which the slim image doesn't include
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# 3. Folder inside the container where our app lives
WORKDIR /app

# 4. Library list FIRST, then install → this slow layer is cached when only code changes
COPY requirements-serve.txt .
RUN pip install --no-cache-dir -r requirements-serve.txt

# 5. Our code and the trained files (change often → copied last)
COPY src/ ./src/
COPY api/ ./api/
COPY models/ ./models/

# 6. Don't run as the all-powerful root user
RUN useradd --create-home appuser
USER appuser

# 7. Tell the app where the model files are, and which door (port) it listens on
ENV MODEL_DIR=/app/models
EXPOSE 8000

# 8. Start the server; 0.0.0.0 = accept requests coming from outside the container
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
```
```text
# Libraries the API needs, with EXACT versions (pinned) so the model loads and scores the same everywhere.
# These are the versions Kaggle trained the real model with (reports/serving_versions.txt, Python 3.13), 17 Nov 2026.
fastapi==0.163.1
uvicorn==0.54.0
pydantic==2.13.5
numpy==2.1.3
pandas==2.3.3
scikit-learn==1.6.1
lightgbm==4.6.0
shap==0.54.1
scipy==1.16.3
joblib==1.6.0
```


---

# 6. notebooks/concepts_playground.ipynb (by-hand demos on toy data)

# Concepts playground (tiny toy data, runs on the laptop in seconds)
Each section = one idea from the fraud project, done by hand first, then with a library.
Every line has a comment (`#` = comment; Python ignores the rest of the line).

## A. Decision tree from zero (Step 3): Gini, entropy, best split

```python
# [code cell 1]
import numpy as np                                                # NumPy, nickname np: maths on arrays (np.log2, np.random)
import pandas as pd                                               # pandas, nickname pd: tables

toy_df = pd.DataFrame({                                           # build the 10-row toy table from the lesson
    "amount_high": [1, 1, 1, 0, 1, 0, 0, 0, 0, 0],                # 1 = amount above ₹5,000
    "is_night":    [1, 1, 0, 1, 0, 1, 0, 0, 1, 0],                # 1 = transaction at night
    "is_fraud":    [1, 1, 1, 1, 0, 0, 0, 0, 0, 0],                # the label: rows 1-4 are fraud
})
toy_df                                                            # last line of a cell → Jupyter shows the table
```

```python
# [code cell 2]
def gini(labels):                                                 # labels = a column of 0s and 1s
    """Gini impurity = 1 − (p_fraud² + p_legit²). 0 = pure, 0.5 = 50/50 mix."""
    p_fraud = labels.mean()                                       # mean of 0/1 = share of fraud
    p_legit = 1 - p_fraud                                         # the rest is legit
    return 1 - (p_fraud ** 2 + p_legit ** 2)                      # ** = power, so p ** 2 = p squared

def entropy(labels):
    """Entropy = −Σ p·log2(p). 0 = pure, 1 = 50/50 mix (for 2 classes)."""
    p_fraud = labels.mean()
    total = 0.0                                                   # running sum, starts at zero
    for p in [p_fraud, 1 - p_fraud]:                              # loop over the two class shares
        if p > 0:                                                 # log2(0) is undefined; 0·log(0) counts as 0, so skip it
            total -= p * np.log2(p)                               # -= means total = total − (p · log2 p)
    return total

root_labels = toy_df["is_fraud"]                                  # all 10 labels
print(f"root Gini = {gini(root_labels):.3f}, root entropy = {entropy(root_labels):.3f}")  # expect 0.480 and 0.971
```

```python
# [code cell 3]
def split_score(df, feature, label="is_fraud", impurity=gini):    # impurity=gini → default; can pass entropy instead
    """Weighted impurity after splitting on a yes/no feature, and the gain."""
    yes_rows = df[df[feature] == 1][label]                        # labels of rows where feature = 1
    no_rows = df[df[feature] == 0][label]                         # labels of rows where feature = 0
    n = len(df)                                                   # total rows
    weighted = (len(yes_rows) / n) * impurity(yes_rows) + (len(no_rows) / n) * impurity(no_rows)  # size-weighted average
    gain = impurity(df[label]) - weighted                         # gain = impurity before − impurity after
    return round(weighted, 3), round(gain, 3)                     # return two numbers (a "tuple")

for feature in ["amount_high", "is_night"]:                      # try both possible questions
    weighted_gini, gini_gain = split_score(toy_df, feature)       # unpack the tuple into two names
    _, info_gain = split_score(toy_df, feature, impurity=entropy)  # _ = "I don't need this value"
    print(f"{feature:12s} weighted Gini={weighted_gini}  Gini gain={gini_gain}  information gain={info_gain}")
# the feature with the bigger gain becomes the first question of the tree → amount_high
```

```python
# [code cell 4]
from sklearn.tree import DecisionTreeClassifier, export_text      # scikit-learn: a ready-made tree + a function that prints it as text

toy_tree = DecisionTreeClassifier(criterion="gini",               # criterion = how to score splits ("gini" or "entropy")
                                  max_depth=2,                    # at most 2 questions from root to leaf
                                  random_state=0)                 # fixed seed for tie-breaking
toy_tree.fit(toy_df[["amount_high", "is_night"]], toy_df["is_fraud"])  # .fit(X, y): learn from features X and labels y
print(export_text(toy_tree, feature_names=["amount_high", "is_night"]))  # "<= 0.50" means "is it 0?" for a yes/no feature
print("P(fraud) per row:", toy_tree.predict_proba(toy_df[["amount_high", "is_night"]])[:, 1].round(2))  # leaf fraud share for each row
```

```python
# [code cell 5]
from sklearn.datasets import make_classification                  # makes a synthetic dataset with noise
from sklearn.model_selection import train_test_split              # random split (fine here: no time in toy data)

X_demo, y_demo = make_classification(n_samples=2000,              # 2,000 rows
                                     n_features=10,               # 10 columns
                                     n_informative=4,             # only 4 truly useful columns
                                     flip_y=0.1,                  # 10% labels flipped = noise the tree should NOT memorise
                                     random_state=0)
X_fit, X_check, y_fit, y_check = train_test_split(X_demo, y_demo, test_size=0.3, random_state=0)  # 70% learn, 30% check

for depth in [1, 3, 5, 10, None]:                                 # None = no limit: grow until every leaf is pure
    demo_tree = DecisionTreeClassifier(max_depth=depth, random_state=0).fit(X_fit, y_fit)  # make + fit in one line
    train_acc = demo_tree.score(X_fit, y_fit)                     # .score = accuracy (fine here: classes are balanced 50/50)
    check_acc = demo_tree.score(X_check, y_check)
    print(f"max_depth={str(depth):4s} leaves={demo_tree.get_n_leaves():4d} train acc={train_acc:.2f} check acc={check_acc:.2f}")
# deeper tree → train accuracy climbs to 1.00 (memorised), check accuracy stops improving or drops = OVERFITTING
```

## B. Random forest = bagging + feature randomness (Step 4)
Uses X_fit, y_fit, X_check, y_check made in section A (run section A first).

```python
# [code cell 6]
rng = np.random.default_rng(0)                                    # NumPy random-number generator with seed 0 (same results every run)
row_ids = np.arange(10)                                           # np.arange(10) = [0 1 2 ... 9] → ids of 10 rows
bootstrap_ids = rng.choice(row_ids, size=10, replace=True)        # pick 10 ids WITH replacement → some repeat, some missing
picked_once_or_more = np.unique(bootstrap_ids)                    # np.unique = the distinct values, sorted
out_of_bag_ids = np.setdiff1d(row_ids, bootstrap_ids)             # np.setdiff1d(a, b) = values in a that are NOT in b → never picked
print("bootstrap sample:", bootstrap_ids)
print("distinct rows used:", len(picked_once_or_more), "| out-of-bag rows:", out_of_bag_ids)
```

```python
# [code cell 7]
n_rows = 1000                                                     # a bigger table to check the ~37% rule
oob_shares = []                                                   # [] = empty list; we will append one number per repeat
for repeat in range(200):                                         # range(200) = 0, 1, ..., 199 → do the experiment 200 times
    sample = rng.choice(n_rows, size=n_rows, replace=True)        # one bootstrap sample of row ids
    oob_share = 1 - len(np.unique(sample)) / n_rows               # share of rows never picked
    oob_shares.append(oob_share)                                  # .append = add to the end of the list
print(f"average out-of-bag share = {np.mean(oob_shares):.3f}")    # ≈ 0.368
print(f"theory (1 - 1/n)^n       = {(1 - 1 / n_rows) ** n_rows:.3f}  → 1/e = {1 / np.e:.3f}")
```

```python
# [code cell 8]
bagged_probabilities = np.zeros(len(X_check))                     # np.zeros(k) = array of k zeros; we'll add each tree's P(class 1)
n_bagged_trees = 25
for tree_number in range(n_bagged_trees):
    sample = rng.choice(len(X_fit), size=len(X_fit), replace=True)  # bootstrap row positions
    deep_tree = DecisionTreeClassifier(max_depth=None,            # deep tree: low bias, high variance
                                       random_state=tree_number)
    deep_tree.fit(X_fit[sample], y_fit[sample])                   # X_fit[sample] = NumPy "fancy indexing": rows at those positions
    bagged_probabilities += deep_tree.predict_proba(X_check)[:, 1]  # += adds this tree's probabilities to the running total
bagged_probabilities /= n_bagged_trees                            # /= divides by 25 → the AVERAGE probability
bagged_predictions = (bagged_probabilities >= 0.5).astype(int)    # >= 0.5 → True/False → .astype(int) → 1/0

single_tree = DecisionTreeClassifier(max_depth=None, random_state=0).fit(X_fit, y_fit)
print(f"one deep tree   check acc = {single_tree.score(X_check, y_check):.3f}")
print(f"25 bagged trees check acc = {(bagged_predictions == y_check).mean():.3f}")  # mean of True/False = share correct
```

```python
# [code cell 9]
from sklearn.ensemble import RandomForestClassifier               # scikit-learn's random forest

for n_trees in [1, 10, 50, 200]:                                  # watch accuracy rise, then plateau (it does NOT overfit)
    forest = RandomForestClassifier(n_estimators=n_trees,         # number of trees
                                    max_features="sqrt",          # each split looks at √(10) ≈ 3 random features
                                    oob_score=(n_trees >= 50),    # OOB score needs enough trees; True only for 50 and 200
                                    n_jobs=-1,                    # -1 = use all CPU cores (trees train in parallel)
                                    random_state=0)
    forest.fit(X_fit, y_fit)
    oob_text = f"OOB acc={forest.oob_score_:.3f}" if n_trees >= 50 else ""  # one-line if/else: value_if_true if condition else value_if_false
    print(f"trees={n_trees:3d}  check acc={forest.score(X_check, y_check):.3f}  {oob_text}")
# OOB accuracy ≈ check accuracy → OOB is a free validation estimate (no separate split needed)
```

## C. Boosting: AdaBoost idea → gradient boosting (Step 5)
Uses X_fit, y_fit, X_check, y_check from section A.

```python
# [code cell 10]
error_rate = 0.3                                                  # a stump that is wrong on 30% of (weighted) rows
alpha = 0.5 * np.log((1 - error_rate) / error_rate)               # AdaBoost "say" of this stump; np.log = natural log (ln)
print(f"AdaBoost alpha for err=0.3 → {alpha:.3f}")                # ≈ 0.424; err=0.5 gives 0 (a coin toss gets no say)
```

```python
# [code cell 11]
from sklearn.tree import DecisionTreeRegressor                    # a tree that predicts NUMBERS (used to fit residuals)

x_values = np.linspace(0, 6, 80).reshape(-1, 1)                   # 80 points from 0 to 6; reshape(-1, 1) = make it 1 column (sklearn needs 2-D X)
y_values = np.sin(x_values).ravel() + rng.normal(0, 0.1, 80)      # target = sine wave + small noise; .ravel() = flatten to 1-D

learning_rate = 0.1                                               # step size: add only 10% of each tree's correction
current_prediction = np.full(80, y_values.mean())                 # np.full(n, v) = array of n copies of v → F0 = the mean for every point
for round_number in range(1, 101):                                # rounds 1..100 (range stops BEFORE 101)
    residuals = y_values - current_prediction                     # what is still wrong = y − F (= negative gradient of squared loss)
    small_tree = DecisionTreeRegressor(max_depth=2)               # a weak learner: only 2 levels deep
    small_tree.fit(x_values, residuals)                           # the tree learns to predict the RESIDUALS, not y
    current_prediction += learning_rate * small_tree.predict(x_values)  # F_new = F_old + lr × tree's correction
    if round_number in [1, 5, 20, 50, 100]:                       # print only a few rounds
        mse = np.mean((y_values - current_prediction) ** 2)       # mean squared error = average of squared residuals
        print(f"round {round_number:3d}: train MSE = {mse:.4f}")  # keeps falling → the team keeps fixing its own mistakes
```

```python
# [code cell 12]
fraud_rate = 0.035                                                # base rate in the fraud data
start_log_odds = np.log(fraud_rate / (1 - fraud_rate))            # log-odds = ln(p / (1 − p)) → the booster's starting value F0
def sigmoid(z):                                                   # converts log-odds back to a probability between 0 and 1
    return 1 / (1 + np.exp(-z))                                   # np.exp = e to the power
print(f"start log-odds = {start_log_odds:.2f} → sigmoid = {sigmoid(start_log_odds):.3f}")
print(f"residual (y − p) for a fraud row = {1 - fraud_rate:.3f}, for a legit row = {0 - fraud_rate:.3f}")  # big push vs tiny push
```

```python
# [code cell 13]
from sklearn.ensemble import GradientBoostingClassifier           # scikit-learn's classic gradient boosting

booster = GradientBoostingClassifier(n_estimators=400,            # many trees on purpose, to show overfitting
                                     learning_rate=0.3,           # large steps → overfits sooner
                                     max_depth=3,                 # shallow trees (weak learners)
                                     random_state=0)
booster.fit(X_fit, y_fit)
check_scores = [np.mean(step_pred == y_check)                     # list comprehension: accuracy after each added tree...
                for step_pred in booster.staged_predict(X_check)] # staged_predict = predictions after tree 1, 2, 3, ... 400
for n_trees in [10, 50, 100, 200, 400]:
    print(f"trees={n_trees:3d}  check acc={check_scores[n_trees - 1]:.3f}")  # [n − 1] because Python lists start at index 0
best_n = int(np.argmax(check_scores)) + 1                         # np.argmax = position of the biggest value → best number of trees
print(f"best number of trees = {best_n} → this is what EARLY STOPPING finds automatically (on the valid set)")
```

## D. Metrics by hand (Step 7): confusion matrix, precision, recall, F1, then check with sklearn

```python
# [code cell 14]
true_labels = np.array([1, 1, 1, 0, 0, 0, 0, 0, 0, 1])           # 1 = fraud (POSITIVE), 0 = legit; 4 frauds in 10 rows
fraud_scores = np.array([0.9, 0.8, 0.3, 0.6, 0.2, 0.1, 0.4, 0.05, 0.7, 0.55])  # model's P(fraud) for each row
threshold = 0.5                                                   # flag as fraud if score ≥ 0.5
predicted = (fraud_scores >= threshold).astype(int)               # True/False → 1/0
print("predicted:", predicted)

tp = int(((predicted == 1) & (true_labels == 1)).sum())           # flagged AND really fraud  (& = AND, element by element)
fp = int(((predicted == 1) & (true_labels == 0)).sum())           # flagged BUT really legit  → false alarm
fn = int(((predicted == 0) & (true_labels == 1)).sum())           # not flagged BUT really fraud → missed
tn = int(((predicted == 0) & (true_labels == 0)).sum())           # not flagged AND really legit
print(f"TP={tp} FP={fp} FN={fn} TN={tn}")

precision = tp / (tp + fp)                                        # of my FLAGS, how many were right   (Predictions)
recall = tp / (tp + fn)                                           # of REAL frauds, how many I caught (Reality)
f1 = 2 * precision * recall / (precision + recall)                # harmonic mean of the two
print(f"precision={precision:.3f} recall={recall:.3f} F1={f1:.3f}")
```

```python
# [code cell 15]
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score  # sklearn versions of the same

print(confusion_matrix(true_labels, predicted))                   # layout: [[TN, FP], [FN, TP]]  ← rows = TRUE class 0,1; columns = PREDICTED 0,1
print("sklearn:", precision_score(true_labels, predicted), recall_score(true_labels, predicted), round(f1_score(true_labels, predicted), 3))
```

```python
# [code cell 16]
for threshold in [0.3, 0.5, 0.7]:                                 # turn the dial: lower threshold → more flags
    predicted = (fraud_scores >= threshold).astype(int)
    print(f"threshold={threshold}: precision={precision_score(true_labels, predicted):.2f} "
          f"recall={recall_score(true_labels, predicted):.2f} flags={predicted.sum()}")
# lower threshold → recall goes UP, precision goes DOWN (usually)
```

## E. Optuna on a tiny puzzle (Step 8): watch TPE learn vs random search
Puzzle: find x and y that make the "cake score" biggest. The secret best is x = 2, y = -1 (score 0).

```python
# [code cell 17]
import optuna                                                     # pip install optuna (if missing)
optuna.logging.set_verbosity(optuna.logging.WARNING)              # quiet mode

def cake_score(trial):                                            # objective: Optuna gives a trial, we return a score
    x = trial.suggest_float("x", -10, 10)                         # oven temperature (made up)
    y = trial.suggest_float("y", -10, 10)                         # baking time (made up)
    return -((x - 2) ** 2 + (y + 1) ** 2)                         # 0 at the best point, more negative further away

for sampler_name, sampler in [("random", optuna.samplers.RandomSampler(seed=0)),   # random search
                              ("TPE", optuna.samplers.TPESampler(seed=0))]:         # Bayesian search (Optuna default family)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(cake_score, n_trials=40)                       # 40 cakes each
    best = study.best_params
    print(f"{sampler_name:6s}: best score = {study.best_value:8.4f} at x = {best['x']:.2f}, y = {best['y']:.2f}")
# TPE usually gets much closer to (2, -1) with the same 40 trials, because it learns where good cakes were
```

```python
# [code cell 18]
import matplotlib.pyplot as plt                                   # plotting library, nickname plt
trial_x = [t.params["x"] for t in study.trials]                   # x tried in each TPE trial (study = the last one, TPE)
trial_y = [t.params["y"] for t in study.trials]
plt.figure(figsize=(5, 5))
plt.scatter(trial_x, trial_y, c=range(len(trial_x)), cmap="viridis")  # colour = trial number (dark = early, yellow = late)
plt.scatter([2], [-1], marker="*", s=300, c="red", label="true best (2, -1)")
plt.colorbar(label="trial number"); plt.legend(); plt.xlabel("x"); plt.ylabel("y")
plt.title("TPE: later trials (yellow) crowd near the best point")
```

## E2. TPE by hand (Step 8 re-teach): good pile, bad pile, pick where l(x)/g(x) is biggest
5 finished trials on learning_rate. TPE splits them into good/bad, draws a bell-curve "cloud" over each,
and tries next where good trials were common AND bad trials were rare.

```python
# [code cell 19]
import numpy as np                                         # NumPy library, nickname np

learning_rates = np.array([0.02, 0.05, 0.06, 0.15, 0.20])  # settings of 5 finished trials
pr_aucs        = np.array([0.40, 0.52, 0.55, 0.41, 0.38])  # their valid PR-AUC scores

gamma = 0.4                                                # top 40% of trials count as "good"
n_good = int(np.ceil(gamma * len(pr_aucs)))                # np.ceil rounds UP: ceil(0.4 * 5) = 2 good trials
order = np.argsort(-pr_aucs)                               # positions sorted best → worst (minus sign flips the order): [2 1 3 0 4]
good_lr = learning_rates[order[:n_good]]                   # first 2 positions → [0.06 0.05]
bad_lr  = learning_rates[order[n_good:]]                   # all the rest     → [0.15 0.02 0.2]
print("good:", good_lr, "| bad:", bad_lr)

def density(x, points, width=0.02):                        # Parzen estimator (KDE) = average of small bell curves
    bells = np.exp(-0.5 * ((x - points[:, None]) / width) ** 2)  # points[:, None] = column → every x vs every point at once
    return bells.mean(axis=0)                              # average down the rows (over the points) → curve height at each x

for x in [0.07, 0.17]:                                     # two example spots
    x_array = np.array([x])                                # density() expects an array
    l_value = density(x_array, good_lr)[0]                 # l(x): how "good-ish" this spot is
    g_value = density(x_array, bad_lr)[0]                  # g(x): how "bad-ish" this spot is
    print(f"x = {x}: l = {l_value:.3f}, g = {g_value:.4f}, l/g = {l_value / (g_value + 1e-12):.1f}")

rng = np.random.default_rng(42)                            # NumPy random generator, fixed seed = same result every run
candidates = rng.choice(good_lr, size=24) + rng.normal(0, 0.02, size=24)  # 24 tries drawn from the GOOD cloud
candidates = np.clip(candidates, 0.005, 0.25)              # keep them inside the allowed range
ratio = density(candidates, good_lr) / (density(candidates, bad_lr) + 1e-12)  # l(x)/g(x); +1e-12 avoids divide-by-zero
next_lr = candidates[np.argmax(ratio)]                     # np.argmax = position of the biggest ratio
print("TPE's next learning rate to try:", round(float(next_lr), 3))  # ≈ 0.078: between the good ones, away from the bad
```

```python
# [code cell 20]
import matplotlib.pyplot as plt                            # plotting library, nickname plt
grid = np.linspace(0.005, 0.25, 300)                       # 300 evenly spaced x values to draw smooth curves
plt.figure(figsize=(7, 3))
plt.plot(grid, density(grid, good_lr), label="l(x): good trials")   # green-ish curve in most themes
plt.plot(grid, density(grid, bad_lr), label="g(x): bad trials")
plt.axvline(next_lr, linestyle="--", label=f"next pick {next_lr:.3f}")  # vertical dashed line at the pick
plt.xlabel("learning rate"); plt.ylabel("density"); plt.legend()
plt.title("TPE: try where the good curve is high and the bad curve is low")
```

## F. Calibration + cost by hand (Step 9): Brier, isotonic "pooling", expected-cost decision
Tiny numbers you can check with a pen.

```python
# [code cell 21]
import numpy as np                                                # NumPy, nickname np
from sklearn.metrics import brier_score_loss                      # sklearn: Brier score
from sklearn.isotonic import IsotonicRegression                   # sklearn: monotonic staircase fit

predicted = np.array([0.9, 0.2, 0.1])                             # model's P(fraud) for 3 transactions
actual = np.array([1, 0, 1])                                      # what really happened (1 = fraud)
brier_by_hand = np.mean((predicted - actual) ** 2)                # (0.01 + 0.04 + 0.81) / 3
print("Brier by hand:", round(brier_by_hand, 3), "| sklearn:", round(brier_score_loss(actual, predicted), 3))  # both 0.287

base_rate = 0.035                                                 # always predict the fraud rate
print("know-nothing Brier = p*(1-p) =", round(base_rate * (1 - base_rate), 4))  # 0.0338: a model must beat this
```

```python
# [code cell 22]
scores = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6])                 # raw scores, already sorted
labels = np.array([0,   1,   0,   0,   1,   1])                   # 0.2 is fraud but 0.3 and 0.4 are not → "violators" of going-up order
staircase = IsotonicRegression().fit(scores, labels)              # learns a fit that NEVER goes down
print(staircase.predict(scores).round(3))                         # [0. 0.333 0.333 0.333 1. 1.]
# the 3 middle points (1, 0, 0) break the "only up" rule → isotonic pools them into their average 1/3
# (this algorithm is called Pool Adjacent Violators). Flat steps = ties → why PR-AUC can move a tiny bit.
```

```python
# [code cell 23]
false_alarm_cost = 10.0                                           # $ if we flag a good customer
for amount in [20, 100, 500]:                                     # three transaction sizes
    threshold = false_alarm_cost / (false_alarm_cost + amount)    # p* = C_FP / (C_FP + C_FN)
    print(f"amount ${amount:>3}: flag if p > {threshold:.3f}")    # bigger amount → lower threshold (stricter)

p_fraud, amount = 0.05, 500                                       # one transaction: 5% fraud chance, $500
cost_if_pass = p_fraud * amount                                   # expected loss if we let it through = $25
cost_if_flag = (1 - p_fraud) * false_alarm_cost                   # expected false-alarm cost if we flag = $9.5
print("pass:", cost_if_pass, "| flag:", cost_if_flag, "→", "FLAG" if cost_if_flag < cost_if_pass else "PASS")
```

## F2. Reliability diagram by hand (Step 9 re-teach): "model SAID" vs "REALLY happened" per bin
12 transactions, 3 bins. Dot below the diagonal = the model exaggerates (overconfident).

```python
# [code cell 24]
import numpy as np                                                # NumPy, nickname np
import matplotlib.pyplot as plt                                   # plotting, nickname plt

scores   = np.array([0.08, 0.10, 0.12, 0.10,  0.28, 0.30, 0.32, 0.30,  0.78, 0.80, 0.82, 0.80])  # model's p
is_fraud = np.array([0,    0,    0,    0,     0,    1,    0,    0,     1,    0,    1,    0   ])  # truth (1 = fraud)

said_list, really_list = [], []                                   # two empty lists to collect one dot per bin
for low, high in [(0.0, 0.2), (0.2, 0.5), (0.5, 1.0)]:            # 3 bins (buckets of similar scores)
    in_bin = (scores >= low) & (scores < high)                    # True for transactions inside this bin
    said = scores[in_bin].mean()                                  # x: what the model SAID on average
    really = is_fraud[in_bin].mean()                              # y: share that REALLY was fraud (mean of 0/1)
    said_list.append(said)                                        # .append = add to the end of the list
    really_list.append(really)
    print(f"bin {low}-{high}: n={in_bin.sum()}, model said {said:.2f}, really {really:.2f}")

plt.figure(figsize=(4.5, 4.5))
plt.plot([0, 1], [0, 1], "--", color="grey", label="diagonal: said = really (honest)")
plt.plot(said_list, really_list, "o-", label="our model")         # all 3 dots sit BELOW → overconfident
plt.xlabel("what the model SAID"); plt.ylabel("what REALLY happened"); plt.legend()
plt.title("Reliability diagram by hand")
```
