# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# dependencies = [
#   "shap==0.49.1",
# ]
# ///
# MAGIC %md
# MAGIC # The Harbor group's list
# MAGIC Follow CHALLENGE.md. These headings are a starting point; implement and check each stage yourself.
# MAGIC
# MAGIC Use the assigned serverless Python 3.12 environment. It supplies Spark, MLflow and scikit-learn.
# MAGIC Check the runtime, install SHAP, then restart Python before setup.

# COMMAND ----------

import sys

if sys.version_info[:2] != (3, 12):
    raise RuntimeError(f"Select the assigned serverless Python 3.12 environment, then rerun. Current: {sys.version}")

# COMMAND ----------

# MAGIC %pip install shap==0.49.1

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

# Given browser setup
import hashlib
from pathlib import Path

INPUT_SCHEMA = "training.to6_challenge4_inputs"
CLOSED_TABLE = f"{INPUT_SCHEMA}.closed_returns"
NEW_TABLE = f"{INPUT_SCHEMA}.new_returns"
workspace_user = spark.sql("SELECT current_user() AS username").first()["username"]
EXPERIMENT = f"/Users/{workspace_user}/week-04-challenge"  # your MLflow experiment for this task
OUTPUT_SCHEMA = "training.to6_c4_" + hashlib.sha256(workspace_user.encode("utf-8")).hexdigest()[:12]  # if you save tables
# This notebook's own folder, found when the cell runs: no path is typed into this file, so none is pushed.
_notebook_path = dbutils.notebook.entry_point.getDbutils().notebook().getContext().notebookPath().get()
TASK_ROOT = Path("/Workspace" + _notebook_path).parent
OUTPUTS = TASK_ROOT / "outputs"  # your exports go here
print({"closed": CLOSED_TABLE, "new": NEW_TABLE, "output_schema": OUTPUT_SCHEMA,
       "outputs": "outputs/ beside this notebook"})

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT COUNT(*) FROM training.to6_challenge4_inputs.new_returns;

# COMMAND ----------

from pathlib import Path
import json

# This notebook's own folder, found when the cell runs: no path is typed, so none is saved.
notebook_path = dbutils.notebook.entry_point.getDbutils().notebook().getContext().notebookPath().get()
task_root = Path("/Workspace" + notebook_path).parent
assert (task_root / "CHALLENGE.md").is_file(), "Check the Git folder path"
practice_result = spark.sql("SELECT 1 AS connection_check").first().asDict()
assert practice_result == {"connection_check": 1}
(task_root / "outputs").mkdir(exist_ok=True)
(task_root / "outputs/connection-practice.json").write_text(
    json.dumps(practice_result) + "\n", encoding="utf-8"
)

# COMMAND ----------

# DBTITLE 1,Pinned inputs and run settings
# Pinned inputs and run settings (CHALLENGE.md, "Reproduce the submitted results", step 1).
import sys

import mlflow
import numpy as np
import pandas as pd
import shap
import sklearn

CLOSED_VERSION = 34  # Delta version of closed_returns used for every result in this notebook
NEW_VERSION = 13     # Delta version of new_returns
SEED = 24            # one seed for every random step

np.random.seed(SEED)


def read_pinned(table_name, table_version):
    """Read a fixed Delta version and return pandas rows in a fixed order (by return_id)."""
    sdf = spark.read.option("versionAsOf", table_version).table(table_name)
    return sdf.toPandas().sort_values("return_id", kind="mergesort").reset_index(drop=True)


closed_pdf = read_pinned(CLOSED_TABLE, CLOSED_VERSION)
new_pdf = read_pinned(NEW_TABLE, NEW_VERSION)

assert closed_pdf["return_id"].is_unique and new_pdf["return_id"].is_unique, "return_id must be unique"
assert len(new_pdf) == 500, f"expected 500 new returns, got {len(new_pdf)}"

RUN_SETTINGS = {
    "closed_table": CLOSED_TABLE, "closed_version": CLOSED_VERSION, "closed_rows": len(closed_pdf),
    "new_table": NEW_TABLE, "new_version": NEW_VERSION, "new_rows": len(new_pdf),
    "row_order": "sorted by return_id", "seed": SEED,
    "python": sys.version.split()[0],
    "scikit-learn": sklearn.__version__, "mlflow": mlflow.__version__, "pandas": pd.__version__,
    "numpy": np.__version__, "shap": shap.__version__,
}
for key, value in RUN_SETTINGS.items():
    print(f"{key}: {value}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Know the group's result
# MAGIC See CHALLENGE.md, outcome 1, and rule 4.

# COMMAND ----------

# DBTITLE 1,Label values and counts by tax year
# Outcome 1, steps 1-2: every raw exam_result value (empty included) counted by tax year, before training.
EXPECTED_RESULTS = {"change", "no change"}  # empty = examination not closed (rule 4)

raw_result = closed_pdf["exam_result"].map(lambda v: "<empty>" if pd.isna(v) else repr(v))  # repr shows stray spaces
label_counts = pd.crosstab(closed_pdf["tax_year"], raw_result, margins=True, margins_name="total")
label_counts.columns.name = "exam_result"
display(label_counts.reset_index())

found = set(closed_pdf["exam_result"].dropna().unique())
assert found <= EXPECTED_RESULTS, f"unexpected exam_result values: {sorted(found - EXPECTED_RESULTS)}"
assert label_counts.loc["total", "total"] == len(closed_pdf) == 3210, "counts do not add up to the pinned rows"
assert set(closed_pdf["tax_year"]) == {2020, 2021, 2022, 2023}, f"tax years: {sorted(set(closed_pdf['tax_year']))}"
print("values found:", sorted(found), "+ empty:", int(closed_pdf["exam_result"].isna().sum()))

# COMMAND ----------

# DBTITLE 1,Eligible rows and the change label
# Outcome 1, step 3 (rule 4): a result is only a closed examination's result.
# Eligible = exam_result is 'change' or 'no change'. Empty = not closed = neither outcome, so it is
# kept out of training and judging. Label: change = 1, no change = 0.
LABEL_MAP = {"change": 1, "no change": 0}

closed_pdf["eligible"] = closed_pdf["exam_result"].isin(list(LABEL_MAP)).astype(int)
closed_pdf["actual_change"] = closed_pdf["exam_result"].map(LABEL_MAP).astype("Int64")  # <NA> where empty

eligible_pdf = closed_pdf[closed_pdf["eligible"] == 1].copy()
eligible_pdf["actual_change"] = eligible_pdf["actual_change"].astype(int)

eligibility = (closed_pdf.groupby("tax_year")
               .agg(rows=("return_id", "size"), eligible=("eligible", "sum"),
                    excluded_empty=("exam_result", lambda s: int(s.isna().sum())),
                    change=("actual_change", "sum"))
               .reset_index())
eligibility["change_share_of_eligible"] = (eligibility["change"] / eligibility["eligible"]).round(4)
display(eligibility)

# Checks against the step 1-2 counts.
assert len(eligible_pdf) + int(closed_pdf["exam_result"].isna().sum()) == len(closed_pdf) == 3210
assert eligible_pdf["actual_change"].notna().all() and set(eligible_pdf["actual_change"]) == {0, 1}
assert closed_pdf.loc[closed_pdf["eligible"] == 0, "actual_change"].isna().all(), "empty results must stay unlabelled"
assert int(eligible_pdf["actual_change"].sum()) == int(label_counts.loc["total", "'change'"])
assert int((eligible_pdf["actual_change"] == 0).sum()) == int(label_counts.loc["total", "'no change'"])
print(f"eligible: {len(eligible_pdf)}, excluded (empty): {len(closed_pdf) - len(eligible_pdf)}, "
      f"change: {int(eligible_pdf['actual_change'].sum())}")

# COMMAND ----------

# DBTITLE 1,Learning and judging sets
# Outcome 1, step 4 (rule 5): learn from 2020-2022, judge on 2023, list 2024. Eligible rows only.
TRAIN_YEARS = [2020, 2021, 2022]
HOLDOUT_YEAR = 2023
NEW_YEAR = 2024

train_pdf = eligible_pdf[eligible_pdf["tax_year"].isin(TRAIN_YEARS)].reset_index(drop=True)
hold_pdf = eligible_pdf[eligible_pdf["tax_year"] == HOLDOUT_YEAR].reset_index(drop=True)

split_summary = pd.DataFrame([
    {"set": "learn (train)", "years": "2020-2022", "eligible_rows": len(train_pdf),
     "change": int(train_pdf["actual_change"].sum())},
    {"set": "judge (holdout)", "years": str(HOLDOUT_YEAR), "eligible_rows": len(hold_pdf),
     "change": int(hold_pdf["actual_change"].sum())},
    {"set": "list (new)", "years": str(NEW_YEAR), "eligible_rows": len(new_pdf), "change": None},
])
split_summary["change_share"] = (split_summary["change"] / split_summary["eligible_rows"]).round(4)
display(split_summary)

# Checks: right years, no overlap, every eligible closed row used exactly once, 2024 has no result column.
assert set(train_pdf["tax_year"]) == set(TRAIN_YEARS) and set(hold_pdf["tax_year"]) == {HOLDOUT_YEAR}
assert set(new_pdf["tax_year"]) == {NEW_YEAR}
assert not set(train_pdf["return_id"]) & set(hold_pdf["return_id"]), "a 2023 return is in training"
assert not (set(train_pdf["return_id"]) | set(hold_pdf["return_id"])) & set(new_pdf["return_id"])
assert len(train_pdf) + len(hold_pdf) == len(eligible_pdf)
assert "exam_result" not in new_pdf.columns
print(f"learn {len(train_pdf)} rows, judge {len(hold_pdf)} rows, list {len(new_pdf)} rows")

# COMMAND ----------

# DBTITLE 1,Majority baseline every candidate must beat
# Outcome 1, step 5: the accuracy every candidate must beat.
# The majority class is learned on eligible 2020-2022 rows only, then measured on eligible 2023 rows.
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score

train_class_counts = train_pdf["actual_change"].value_counts().sort_index()
assert train_class_counts.nunique() == 2, "classes tie in 2020-2022: the baseline needs a rule"

baseline = DummyClassifier(strategy="most_frequent").fit(train_pdf[["tax_year"]], train_pdf["actual_change"])
baseline_pred = baseline.predict(hold_pdf[["tax_year"]])  # constant prediction; the input column is not used
baseline_accuracy = accuracy_score(hold_pdf["actual_change"], baseline_pred)

majority_class = int(baseline.classes_[baseline.class_prior_.argmax()])
# Same number by hand, as a check on the library result.
hand_accuracy = (hold_pdf["actual_change"] == majority_class).mean()
assert abs(baseline_accuracy - hand_accuracy) < 1e-12

BASELINE = {
    "majority_class": "no change" if majority_class == 0 else "change",
    "learned_on_years": "2020-2022", "learned_on_eligible_rows": len(train_pdf),
    "learned_on_class_counts": {"no change": int(train_class_counts[0]), "change": int(train_class_counts[1])},
    "measured_on_year": HOLDOUT_YEAR, "measured_on_eligible_rows": len(hold_pdf),
    "accuracy": round(float(baseline_accuracy), 4),
    "changes_found": int(((baseline_pred == 1) & (hold_pdf["actual_change"] == 1)).sum()),
}
for key, value in BASELINE.items():
    print(f"{key}: {value}")

# COMMAND ----------

# DBTITLE 1,Outcome 1 notes: the label and the baseline
# MAGIC %md
# MAGIC ### Outcome 1 notes: the label and the baseline
# MAGIC
# MAGIC **What the label records.** `exam_result` is the group's recorded result of a *closed* examination:
# MAGIC `change` (the examination changed the return) or `no change`. The model learns `actual_change` = 1 for
# MAGIC `change`, 0 for `no change`.
# MAGIC
# MAGIC **Why empty results are left out (rule 4).** An empty `exam_result` means the examination has not closed,
# MAGIC so the outcome is not known. It is neither `change` nor `no change`. Those 210 returns (50 each in
# MAGIC 2020-2022, 60 in 2023) are kept out of training and judging; counting them as `no change` would invent
# MAGIC outcomes. Source: cells "Label values and counts by tax year" and "Eligible rows and the change label".
# MAGIC
# MAGIC **Class balance.** Of the 3,000 closed-result returns, 287 (9.57%) ended in a change. Learning years
# MAGIC 2020-2022: 192 of 2,000 (9.60%; by year 9.54%, 11.85%, 7.57%). Judging year 2023: 95 of 1,000 (9.50%).
# MAGIC Source: cell "Learning and judging sets".
# MAGIC
# MAGIC **The accuracy every candidate must beat.** The majority class learned on 2020-2022 is `no change`.
# MAGIC Predicting it for every eligible 2023 return gives **0.905** accuracy (905 of 1,000), measured on the
# MAGIC 1,000 closed-result 2023 returns. Source: cell "Majority baseline every candidate must beat".
# MAGIC
# MAGIC **Why accuracy alone is weak here.** The baseline reaches 90.5% while finding none of the 95 changes.
# MAGIC The group can open only 4 of every 100 returns (40 of the 1,000 in 2023), so a list is judged mainly by
# MAGIC how many of its flagged returns are changes (precision) and how many of the changes it finds (recall).
# MAGIC Even a perfect 40-return list would score only 94.5% accuracy. Candidates must still beat 0.905, but
# MAGIC the choice between them is made on the errors at capacity (outcome 4).

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Choose what the model may learn from
# MAGIC See CHALLENGE.md, outcome 2, and rules 1 to 3.

# COMMAND ----------

# DBTITLE 1,Empty and zero amounts by set
# Outcome 2, step 1: which amounts are empty, and which are a true zero, in each set.
AMOUNT_COLUMNS = ["wages_amt", "wages_prior_year_amt", "agi_amt", "deduction_amt", "total_tax_amt",
                  "withholding_amt", "prior_year_amended", "posted_adjustment_amt"]

profile_rows = []
for set_name, frame in (("learn 2020-2022", train_pdf), ("judge 2023", hold_pdf), ("list 2024", new_pdf)):
    for col in AMOUNT_COLUMNS:
        values = frame[col]
        profile_rows.append({"set": set_name, "column": col, "rows": len(values),
                             "empty": int(values.isna().sum()), "zero": int((values == 0).sum()),
                             "negative": int((values < 0).sum())})
amount_profile = pd.DataFrame(profile_rows)
profile_wide = amount_profile.pivot(index="column", columns="set", values=["empty", "zero"])
profile_wide.columns = [f"{measure} | {set_name}" for measure, set_name in profile_wide.columns]
display(profile_wide.reindex(AMOUNT_COLUMNS).reset_index())
assert amount_profile["negative"].sum() == 0, "negative amounts found"

# posted_adjustment_amt is written on the day a case closes (rule 1): compare it with the result.
posted_vs_result = pd.crosstab(eligible_pdf["exam_result"], eligible_pdf["posted_adjustment_amt"] != 0)
posted_vs_result.columns = ["posted = 0", "posted != 0"]
display(posted_vs_result.reset_index())
print("2024 returns with a posted adjustment:", int((new_pdf["posted_adjustment_amt"] != 0).sum()))

# COMMAND ----------

# DBTITLE 1,Features the model may learn from
# Outcome 2, steps 2-5: the chosen feature list (C2: compact, ratios) and one builder for every set.
# Every feature comes from the filed Form 1040 or the group's filing records before the return is filed (rule 1).
FEATURES = [
    "agi",                  # agi_amt
    "total_tax",            # total_tax_amt
    "withholding",          # withholding_amt, empty filled with 0 (constant: nothing is learned from the data)
    "withholding_missing",  # 1 where withholding_amt is empty: keeps a missing amount apart from a true 0
    "prior_year_amended",   # prior_year_amended
    "wage_ratio",           # wages_amt / wages_prior_year_amt
    "deduction_to_agi",     # deduction_amt / agi_amt
]
# Left out: return_id (identifier), filer_zip (where the filer lives, rule 2), synthetic_group (rule 3),
# posted_adjustment_amt (written when a case closes, rule 1), exam_result (the label), tax_year (split key).
EXCLUDED = ["return_id", "filer_zip", "synthetic_group", "posted_adjustment_amt", "exam_result", "tax_year"]


def safe_ratio(numerator, denominator):
    """numerator / denominator, empty where the denominator is 0 or empty (no inf)."""
    denominator = denominator.astype(float)
    return (numerator.astype(float) / denominator.where(denominator != 0)).astype(float)


def build_features(frame):
    """Feature table for one set, indexed by return_id, columns in FEATURES order."""
    out = pd.DataFrame(index=frame["return_id"].values)
    out.index.name = "return_id"
    out["agi"] = frame["agi_amt"].astype(float).values
    out["total_tax"] = frame["total_tax_amt"].astype(float).values
    out["withholding"] = frame["withholding_amt"].fillna(0).astype(float).values
    out["withholding_missing"] = frame["withholding_amt"].isna().astype(int).values
    out["prior_year_amended"] = frame["prior_year_amended"].astype(int).values
    out["wage_ratio"] = safe_ratio(frame["wages_amt"], frame["wages_prior_year_amt"]).values
    out["deduction_to_agi"] = safe_ratio(frame["deduction_amt"], frame["agi_amt"]).values
    return out[FEATURES]


X_train, y_train = build_features(train_pdf), train_pdf["actual_change"].to_numpy()
X_hold, y_hold = build_features(hold_pdf), hold_pdf["actual_change"].to_numpy()
X_2024 = build_features(new_pdf)

# Checks.
for name, X, n in (("X_train", X_train, 2000), ("X_hold", X_hold, 1000), ("X_2024", X_2024, 500)):
    assert list(X.columns) == FEATURES, f"{name}: column order differs"
    assert len(X) == n and X.index.is_unique, f"{name}: expected {n} unique returns"
    assert not set(X.columns) & set(EXCLUDED), f"{name}: an excluded column leaked in"
    assert not X.isna().any().any(), f"{name}: empty values remain: {X.columns[X.isna().any()].tolist()}"
    assert np.isfinite(X.to_numpy()).all(), f"{name}: infinite values"
assert (X_train.index == train_pdf["return_id"]).all() and (X_hold.index == hold_pdf["return_id"]).all()
assert len(y_train) == 2000 and y_train.sum() == 192 and len(y_hold) == 1000 and y_hold.sum() == 95

# A missing withholding amount and a true zero must stay different.
missing_row = X_train[train_pdf["withholding_amt"].isna().to_numpy()].iloc[0]
zero_row = X_train[(train_pdf["withholding_amt"] == 0).to_numpy()].iloc[0]
assert missing_row["withholding"] == zero_row["withholding"] == 0
assert missing_row["withholding_missing"] == 1 and zero_row["withholding_missing"] == 0

feature_summary = pd.DataFrame({
    "learn 2020-2022 mean": X_train.mean(), "judge 2023 mean": X_hold.mean(), "list 2024 mean": X_2024.mean(),
}).round(4)
display(feature_summary.reset_index(names="feature"))
print("withholding missing:", {n: int(X["withholding_missing"].sum()) for n, X in
                               (("train", X_train), ("hold", X_hold), ("2024", X_2024))})

# COMMAND ----------

# DBTITLE 1,Outcome 2 notes: features
# MAGIC %md
# MAGIC ### Outcome 2 notes: what the model learns from
# MAGIC
# MAGIC Timing comes from column comments.
# MAGIC
# MAGIC | Feature | Source field | Reason | Timing |
# MAGIC |---|---|---|---|
# MAGIC | `agi` | `agi_amt` | Adjusted gross income. Can possibly be understated | Form 1040 body, when filed |
# MAGIC | `total_tax` | `total_tax_amt` | Tax amount due. A low amount could indicate underreporting. | Form 1040 body, when filed |
# MAGIC | `withholding` | `withholding_amt`, when empty, zero-filled | Tax amount withheld by employer; used to determine balance owed or refunded. | Form 1040 body, when filed |
# MAGIC | `withholding_missing` | 1 where `withholding_amt` is empty | Used to determine which returns had a missing withholding amount. | When filed |
# MAGIC | `prior_year_amended` | `prior_year_amended` | Amended returns have been corrected - the filer's figures have needed correcting before. | Filing records, before this return is filed |
# MAGIC | `wage_ratio` | `wages_amt` / `wages_prior_year_amt` | An unusual change in wages from year to year might be worth investigating. | This year's and last year's Form 1040 |
# MAGIC | `deduction_to_agi` | `deduction_amt` / `agi_amt` | An unexpected ratio should indicate something to investigate. | Form 1040 body, when filed |
# MAGIC
# MAGIC **Left out:** `return_id` and `filer_zip` were excluded as identifying characteristics (the return, and where the filer lives: rule 2); `posted_adjustment_amt` and `exam_result` are post-exam results and would lead to leakage (rule 1; `synthetic_group` is excluded as stated in the challenge (rule 3); `tax_year` is where the data is split. Excluded to prevent the model from learning anything for specific tax years.
# MAGIC
# MAGIC **Empty amounts:** research showed that `withholding_amt` is the only column that is ever empty. Empty values are zero-filled and flagged by `withholding_missing` (1 when empty). A true zero amount will have `withholding_missing` = 0.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Train and record two candidates
# MAGIC See CHALLENGE.md, outcome 3, and rules 5 and 6.
# MAGIC Record each candidate as its own run in `EXPERIMENT`. Call the helper below after logging both final runs' metrics.

# COMMAND ----------

# DBTITLE 1,Train, score and record two candidates
# Outcome 3 (rules 5-7): two candidates of different types, each its own MLflow run, judged on 2023.
import mlflow
import mlflow.sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, confusion_matrix, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

mlflow.autolog(disable=True)  # log only what this cell chooses
mlflow.set_experiment(EXPERIMENT)

CAPACITY_PER_100 = 4
CAPACITY_RULE = "4 returns for every full 100 scored: capacity = 4 * (n // 100)"
TIE_RULE = "score (high first), then total_tax_amt (high first), then return_id (ascending)"


def capacity_for(n_scored):
    return CAPACITY_PER_100 * (n_scored // 100)


def apply_policy(return_ids, scores, total_tax):
    """Order by the tie rule and flag exactly the capacity. Returns the ordered table and check counts."""
    table = pd.DataFrame({"return_id": np.asarray(return_ids), "change_score": np.asarray(scores, dtype=float),
                          "total_tax": np.asarray(total_tax, dtype=float)})
    table = table.sort_values(["change_score", "total_tax", "return_id"], ascending=[False, False, True],
                              kind="mergesort").reset_index(drop=True)
    k = capacity_for(len(table))
    table["selected"] = (table.index < k).astype(int)
    cutoff = float(table.loc[k - 1, "change_score"])  # capacity-score cutoff: score of the k-th return
    checks = {"batch_size": len(table), "capacity": k, "capacity_cutoff": cutoff,
              "above_cutoff": int((table["change_score"] > cutoff).sum()),
              "equal_to_cutoff": int((table["change_score"] == cutoff).sum()),
              "flagged": int(table["selected"].sum())}
    assert checks["flagged"] == k and checks["above_cutoff"] <= k, "the list must hold exactly the capacity"
    return table, checks


COMMON_PARAMS = {
    "features": ",".join(FEATURES), "n_features": len(FEATURES),
    "train_years": "2020-2022", "holdout_year": HOLDOUT_YEAR, "list_year": NEW_YEAR,
    "train_rows": len(X_train), "holdout_rows": len(X_hold),
    "closed_version": CLOSED_VERSION, "new_version": NEW_VERSION, "seed": SEED,
    "measure": "precision and recall of the final 2023 flags at capacity",
    "capacity_rule": CAPACITY_RULE, "tie_rule": TIE_RULE, "class_weight": "none",
}

CANDIDATE_SPECS = {
    "logreg_candidate": {
        "model": Pipeline([("scale", StandardScaler()),
                           ("model", LogisticRegression(C=1.0, penalty="l2", max_iter=1000, random_state=SEED))]),
        "params": {"model_type": "logistic_regression", "C": 1.0, "penalty": "l2", "max_iter": 1000,
                   "scaling": "StandardScaler fitted on 2020-2022"},
    },
    "tree_candidate": {
        "model": DecisionTreeClassifier(max_depth=4, min_samples_leaf=20, random_state=SEED),
        "params": {"model_type": "decision_tree", "max_depth": 4, "min_samples_leaf": 20, "criterion": "gini"},
    },
}

CANDIDATES = {}
for run_name, spec in CANDIDATE_SPECS.items():
    model = spec["model"].fit(X_train, y_train)  # 2020-2022 only (rule 5)
    change_index = list(model.classes_).index(1)
    hold_scores = model.predict_proba(X_hold)[:, change_index]  # 2023 is only scored, never fitted on

    ordered, checks = apply_policy(X_hold.index, hold_scores, X_hold["total_tax"])
    flags = ordered.set_index("return_id").loc[X_hold.index, "selected"].to_numpy()  # back to X_hold order
    tn, fp, fn, tp = confusion_matrix(y_hold, flags, labels=[0, 1]).ravel()
    metrics = {
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "precision": tp / (tp + fp) if (tp + fp) else 0.0, "recall": tp / (tp + fn) if (tp + fn) else 0.0,
        "accuracy": accuracy_score(y_hold, flags), "baseline_accuracy": BASELINE["accuracy"],
        "auc": roc_auc_score(y_hold, hold_scores), "average_precision": average_precision_score(y_hold, hold_scores),
        "capacity": checks["capacity"], "capacity_cutoff": checks["capacity_cutoff"],
        "above_cutoff": checks["above_cutoff"], "equal_to_cutoff": checks["equal_to_cutoff"],
        "flagged": checks["flagged"],
    }
    with mlflow.start_run(run_name=run_name) as run:
        mlflow.log_params({**COMMON_PARAMS, **spec["params"]})
        mlflow.log_metrics({k: float(v) for k, v in metrics.items()})
        mlflow.sklearn.log_model(model, name="model", input_example=X_train.head(5))
    CANDIDATES[run_name] = {"model": model, "run_id": run.info.run_id, "hold_scores": hold_scores,
                            "hold_flags": flags, "checks": checks, "metrics": metrics}

# Compare the two candidates from what the runs recorded, beside the accuracy they must beat.
SHOW = ["tp", "fp", "fn", "tn", "precision", "recall", "accuracy", "baseline_accuracy", "auc",
        "average_precision", "capacity", "capacity_cutoff", "above_cutoff", "equal_to_cutoff", "flagged"]
recorded = pd.DataFrame({name: {m: mlflow.get_run(c["run_id"]).data.metrics[m] for m in SHOW}
                         for name, c in CANDIDATES.items()})
display(recorded.reset_index(names="metric"))
for name, c in CANDIDATES.items():
    assert mlflow.get_run(c["run_id"]).info.status == "FINISHED"
    assert c["metrics"]["tp"] + c["metrics"]["fp"] == c["checks"]["capacity"] == 40
    assert c["metrics"]["tp"] + c["metrics"]["fn"] == 95 and sum(c["metrics"][k] for k in ("tn", "fp", "fn", "tp")) == 1000
    print(f"{name}: run {c['run_id']}, beats baseline: {c['metrics']['accuracy'] > BASELINE['accuracy']}")

# COMMAND ----------

# Given: export just this execution's two MLflow runs. Call after both are finished.
import mlflow
import pandas as pd


def export_candidate_runs(first_run_id, second_run_id):
    experiment = mlflow.get_experiment_by_name(EXPERIMENT)
    if experiment is None or first_run_id == second_run_id:
        raise ValueError("Use two distinct finished runs from this experiment.")
    rows = []
    for run_id in (first_run_id, second_run_id):
        run = mlflow.get_run(run_id)
        if run.info.status != "FINISHED" or run.info.experiment_id != experiment.experiment_id:
            raise ValueError("A candidate run is unfinished or belongs to another experiment.")
        row = {"run_id": run_id, "run_name": run.data.tags.get("mlflow.runName")}
        row.update({f"params.{k}": v for k, v in run.data.params.items()})
        row.update({f"metrics.{k}": v for k, v in run.data.metrics.items()})
        rows.append(row)
    OUTPUTS.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(OUTPUTS / "runs.csv", index=False)

# COMMAND ----------

# DBTITLE 1,Export the two runs to outputs/runs.csv
# Outcome 3: write outputs/runs.csv from this execution's two run IDs, then read it back and check it.
RUN_IDS = {name: c["run_id"] for name, c in CANDIDATES.items()}
export_candidate_runs(RUN_IDS["logreg_candidate"], RUN_IDS["tree_candidate"])

runs_csv = pd.read_csv(OUTPUTS / "runs.csv")
required = [f"metrics.{m}" for m in ("tn", "fp", "fn", "tp", "precision", "recall")]
assert len(runs_csv) == 2 and runs_csv["run_name"].nunique() == 2
assert set(runs_csv["run_id"]) == set(RUN_IDS.values())
assert all(col in runs_csv.columns for col in required), "a required metric is missing"
raw_text = (OUTPUTS / "runs.csv").read_text(encoding="utf-8")
assert "@" not in raw_text and "/Users/" not in raw_text and "/Workspace" not in raw_text, "user name or path in runs.csv"
for _, row in runs_csv.iterrows():
    logged = CANDIDATES[row["run_name"]]["metrics"]
    assert all(abs(row[f"metrics.{m}"] - logged[m]) < 1e-12 for m in ("tn", "fp", "fn", "tp", "precision", "recall"))
display(runs_csv[["run_id", "run_name"] + required])
print("runs.csv columns:", len(runs_csv.columns))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Set the group's list
# MAGIC See CHALLENGE.md, outcome 4, and rule 7.

# COMMAND ----------

# DBTITLE 1,Stricter cutoffs on 2023: how the errors change
# Outcome 4 (rule 7): what a list shorter than capacity would change on 2023, for both candidates.
# posted_adjustment_amt is used here only to measure outcomes, never as a feature.
hold_posted = hold_pdf.set_index("return_id").loc[X_hold.index, "posted_adjustment_amt"].to_numpy()

cutoff_rows = []
for name, c in CANDIDATES.items():
    ordered, _ = apply_policy(X_hold.index, c["hold_scores"], X_hold["total_tax"])
    truth = pd.Series(y_hold, index=X_hold.index).loc[ordered["return_id"]].to_numpy()
    posted = pd.Series(hold_posted, index=X_hold.index).loc[ordered["return_id"]].to_numpy()
    for k in (10, 15, 20, 25, 30, 35, 40):
        tp = int(truth[:k].sum())
        cutoff_rows.append({
            "candidate": name, "n_flagged": k, "score_at_cut": round(float(ordered.loc[k - 1, "change_score"]), 4),
            "tp": tp, "fp": k - tp, "fn": int(y_hold.sum()) - tp,
            "precision": round(tp / k, 4), "recall": round(tp / y_hold.sum(), 4),
            "wasted_exam_hours": (k - tp) * 6, "posted_captured": int(posted[:k][truth[:k] == 1].sum()),
            "posted_missed": int(posted[k:][truth[k:] == 1].sum()), "unused_slots": capacity_for(len(X_hold)) - k,
        })
cutoff_table = pd.DataFrame(cutoff_rows)
print(cutoff_table.to_string(index=False))  # plain-text copy, so the table always shows in the output
display(cutoff_table)

# The 40-flag rows must equal what the runs recorded.
for name, c in CANDIDATES.items():
    row = cutoff_table[(cutoff_table["candidate"] == name) & (cutoff_table["n_flagged"] == 40)].iloc[0]
    assert (row["tp"], row["fp"], row["fn"]) == (c["metrics"]["tp"], c["metrics"]["fp"], c["metrics"]["fn"])
print("40-flag rows match the recorded runs.")

# COMMAND ----------

# DBTITLE 1,Chosen candidate and the 2023 holdout export
# Outcome 4: the group's choice. False positives cost this group more, so the candidate with the fewest
# at capacity is chosen, at the full capacity threshold (see the markdown note below).
CHOSEN = "logreg_candidate"
THRESHOLD_POLICY = "full capacity: the capacity-score cutoff, ties broken by TIE_RULE"
chosen = CANDIDATES[CHOSEN]
assert chosen["metrics"]["fp"] == min(c["metrics"]["fp"] for c in CANDIDATES.values()), "chosen must have fewest fp"

# outputs/holdout_predictions.csv: one row per eligible 2023 return per candidate, from the evaluation arrays.
holdout_frames = []
for name, c in CANDIDATES.items():
    holdout_frames.append(pd.DataFrame({
        "run_id": c["run_id"], "return_id": X_hold.index.to_numpy(),
        "change_score": c["hold_scores"], "selected": c["hold_flags"].astype(int),
        "actual_change": y_hold.astype(int),
    }))
holdout_predictions = pd.concat(holdout_frames, ignore_index=True)
OUTPUTS.mkdir(exist_ok=True)
holdout_predictions.to_csv(OUTPUTS / "holdout_predictions.csv", index=False, float_format="%.17g")

# Read the file back and recount every candidate's metrics from it; they must equal runs.csv.
hp = pd.read_csv(OUTPUTS / "holdout_predictions.csv", float_precision="round_trip")  # exact float read-back
runs_back = pd.read_csv(OUTPUTS / "runs.csv", float_precision="round_trip").set_index("run_id")
assert len(hp) == 2 * len(X_hold) and set(hp["selected"]) <= {0, 1} and set(hp["actual_change"]) <= {0, 1}
for run_id, g in hp.groupby("run_id"):
    tp = int(((g.selected == 1) & (g.actual_change == 1)).sum()); fp = int(((g.selected == 1) & (g.actual_change == 0)).sum())
    fn = int(((g.selected == 0) & (g.actual_change == 1)).sum()); tn = int(((g.selected == 0) & (g.actual_change == 0)).sum())
    rec = runs_back.loc[run_id]
    assert (tp, fp, fn, tn) == (rec["metrics.tp"], rec["metrics.fp"], rec["metrics.fn"], rec["metrics.tn"])
    assert abs(tp / (tp + fp) - rec["metrics.precision"]) < 1e-12 and abs(tp / (tp + fn) - rec["metrics.recall"]) < 1e-12
    assert np.allclose(g.sort_values("return_id")["change_score"].to_numpy(),
                       pd.Series(CANDIDATES[rec["run_name"]]["hold_scores"], index=X_hold.index).sort_index().to_numpy(),
                       rtol=0, atol=0)
print(f"holdout_predictions.csv: {len(hp)} rows; chosen {CHOSEN} (run {chosen['run_id']})")

# COMMAND ----------

# DBTITLE 1,Score 2024 and write the group's list
# Outcome 4: score the 500 new returns with the chosen candidate and read the list at capacity.
new_scores = chosen["model"].predict_proba(X_2024)[:, list(chosen["model"].classes_).index(1)]
new_list, new_checks = apply_policy(X_2024.index, new_scores, X_2024["total_tax"])
new_list[["return_id", "change_score", "selected"]].to_csv(OUTPUTS / "new_returns_list.csv", index=False,
                                                             float_format="%.17g")

nl = pd.read_csv(OUTPUTS / "new_returns_list.csv", float_precision="round_trip")  # exact float read-back
assert list(nl.columns) == ["return_id", "change_score", "selected"] and len(nl) == 500 and nl["return_id"].is_unique
assert int(nl["selected"].sum()) == new_checks["flagged"] == capacity_for(500) == 20
assert nl["selected"].tolist() == [1] * 20 + [0] * 480, "the list must be the top of the file"
assert (np.diff(nl["change_score"].to_numpy()) <= 0).all(), "file must be in score order"
assert np.array_equal(nl["change_score"].to_numpy(), new_list["change_score"].to_numpy())
cut = new_checks["capacity_cutoff"]
assert int((nl["change_score"] > cut).sum()) == new_checks["above_cutoff"] and int((nl["change_score"] == cut).sum()) == new_checks["equal_to_cutoff"]
TOP_RETURN_ID = nl.loc[0, "return_id"]
print("2024 checks:", new_checks, "| top return:", TOP_RETURN_ID)
display(nl.head(20))

# COMMAND ----------

# DBTITLE 1,Checks for the report
# The check table the report needs (CHALLENGE.md, "What to submit"), from this execution.
check_rows = [
    {"batch": "baseline: learn majority class", "years": BASELINE["learned_on_years"],
     "batch_size": BASELINE["learned_on_eligible_rows"]},
    {"batch": "baseline: measure accuracy", "years": str(BASELINE["measured_on_year"]),
     "batch_size": BASELINE["measured_on_eligible_rows"], "accuracy": BASELINE["accuracy"]},
]
for name, c in CANDIDATES.items():
    # Recount from the exported holdout file, not from memory.
    g = hp[hp["run_id"] == c["run_id"]]
    cut = c["checks"]["capacity_cutoff"]
    check_rows.append({"batch": f"{name} on 2023", "years": str(HOLDOUT_YEAR), "batch_size": len(g),
                       "capacity": capacity_for(len(g)), "capacity_cutoff": cut,
                       "above_cutoff": int((g["change_score"] > cut).sum()),
                       "equal_to_cutoff": int((g["change_score"] == cut).sum()), "flagged": int(g["selected"].sum())})
check_rows.append({"batch": f"{CHOSEN} on 2024", "years": str(NEW_YEAR), "batch_size": len(nl),
                   "capacity": capacity_for(len(nl)), "capacity_cutoff": new_checks["capacity_cutoff"],
                   "above_cutoff": int((nl["change_score"] > new_checks["capacity_cutoff"]).sum()),
                   "equal_to_cutoff": int((nl["change_score"] == new_checks["capacity_cutoff"]).sum()),
                   "flagged": int(nl["selected"].sum())})
check_table = pd.DataFrame(check_rows)
check_table.to_csv(OUTPUTS / "check_table.csv", index=False, float_format="%.17g")
display(check_table)
for name, c in CANDIDATES.items():
    row = check_table[check_table["batch"] == f"{name} on 2023"].iloc[0]
    assert (row["above_cutoff"], row["equal_to_cutoff"], row["flagged"]) == (
        c["checks"]["above_cutoff"], c["checks"]["equal_to_cutoff"], c["checks"]["flagged"])

# COMMAND ----------

# DBTITLE 1,Outcome 4 notes: which error costs more, and the list
# MAGIC %md
# MAGIC ### Outcome 4 notes: which error costs more, and the list
# MAGIC
# MAGIC **Which error costs more for this group (the user's decision).** False positives cost more because of
# MAGIC the 6 hours spent per return by examiners with no revenue collected, so the candidate with the fewest at capacity (logistic regression) was chosen. Logistic regression had 13 FP vs
# MAGIC 17 from the tree. Stricter cutoffs would save only 2-3 examinations while missing 3-7 more changes,
# MAGIC possibly offsetting any potential gains.
# MAGIC
# MAGIC **Threshold.** Full capacity: 4 for every full 100 scored (40 of the 1,000 closed-result 2023 returns;
# MAGIC 20 of the 500 new returns). The capacity-score cutoff is the score of the 40th (2023) or 20th (2024)
# MAGIC return in the tie-rule order; see cell "Checks for the report".
# MAGIC
# MAGIC **Ties.** Returns sharing the score at the cut are ordered by higher `total_tax_amt`, then `return_id`,
# MAGIC so the list never holds more than the capacity.
# MAGIC
# MAGIC Evidence: cells "Stricter cutoffs on 2023: how the errors change", "Chosen candidate and the 2023
# MAGIC holdout export", "Score 2024 and write the group's list" and "Checks for the report".

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Make the list defensible
# MAGIC See CHALLENGE.md, outcome 5, and rules 3 and 8.
# MAGIC The given cell below shows each feature’s contribution for one return, for either model type: call
# MAGIC `pushes(model, X_train, X_return)` with your chosen model (or its pipeline), the training rows
# MAGIC it learned from, and a one-row table for the return. Read the unit it prints before you
# MAGIC write a number: a logistic regression's pushes are in log-odds, a tree's in score.
# MAGIC
# MAGIC For example, if your 2024 feature table is indexed by return ID, take the top return
# MAGIC from your final list and pass `X_2024.loc[[top_return_id], X_train.columns]` as the one-row
# MAGIC input. Use the same feature columns and order as during training.
# MAGIC
# MAGIC SHAP comes from the `%pip install shap` cell at the top. Each call prints a line that starts
# MAGIC "Background dataset has … Subsampling to 100": it is normal.

# COMMAND ----------

# Given: each feature's push on one return's output, from SHAP, for a logistic regression or a tree.
import pandas as pd

try:
    import shap
except ImportError:
    raise ImportError("Run the pinned %pip install cell at the top, then the restartPython cell. "
                      "Rerun setup and your model cells before this cell.")


def pushes(model, X_train: pd.DataFrame, X_return: pd.DataFrame, *, change_label=None) -> pd.DataFrame:
    """How far each feature moved X_return's output from that of a return with average values.

    model: a fitted LogisticRegression or DecisionTreeClassifier, or a Pipeline ending in one.
    X_train: the training features. X_return: one row with the same columns in the same order.
    A pipeline must preserve the feature names and order (for example, a StandardScaler).
    For a different label encoding, pass the fitted class that means change as change_label.
    """
    if len(X_return) != 1 or not X_return.columns.equals(X_train.columns):
        raise ValueError("Supply one return with the training features in the same order.")
    steps = getattr(model, "steps", None)
    estimator = steps[-1][1] if steps else model
    classes = list(estimator.classes_)
    if change_label is None:
        change_label = "change" if "change" in classes else 1
    if len(classes) != 2 or change_label not in classes:
        raise ValueError("Supply a binary classifier and set change_label to the class that means change.")
    change_index = classes.index(change_label)

    background, row = X_train, X_return
    if steps and len(steps) > 1:
        preprocessing = model[:-1]
        if (not hasattr(preprocessing, "get_feature_names_out")
                or list(preprocessing.get_feature_names_out()) != list(X_train.columns)):
            raise ValueError("For transformed features, call pushes with the final estimator and the "
                             "transformed training and return DataFrames, labelled with their output features.")
        background = preprocessing.transform(X_train)
        row = preprocessing.transform(X_return)

    if hasattr(estimator, "coef_"):
        # Binary logistic coefficients explain classes_[1]; the other class has opposite log-odds.
        values, unit = shap.LinearExplainer(estimator, background).shap_values(row), "log-odds"
        if change_index == 0:
            values = -values
    else:
        values, unit = shap.TreeExplainer(estimator, background).shap_values(row), "score"
        if isinstance(values, list):
            values = values[change_index]
        else:
            values = values[..., change_index]
    table = pd.DataFrame({"feature": list(X_train.columns), "value": X_return.iloc[0].tolist(),
                          "push": [round(float(v), 3) for v in values[0]]})
    print(f"Pushes in {unit}, largest first. A push is evidence of what moved the score, never a finding.")
    return table.reindex(table["push"].abs().sort_values(ascending=False).index).reset_index(drop=True)

# COMMAND ----------

# DBTITLE 1,Why the top 2024 return is on the list
# Outcome 5 (rule 8): what moved the score of the first return on the final 2024 list.
list_back = pd.read_csv(OUTPUTS / "new_returns_list.csv", float_precision="round_trip")
assert list_back.loc[0, "return_id"] == TOP_RETURN_ID and list_back.loc[0, "selected"] == 1, "top return must be row 1"

top_row = X_2024.loc[[TOP_RETURN_ID], X_train.columns]
top_pushes = pushes(chosen["model"], X_train, top_row)
print(f"{TOP_RETURN_ID}: change_score {list_back.loc[0, 'change_score']:.4f} ({CHOSEN})")
print(top_pushes.to_string(index=False))  # plain-text copy, so the table always shows in the output
display(top_pushes)

# COMMAND ----------

# DBTITLE 1,Outcome 5 notes: why the top return is on the list
# MAGIC %md
# MAGIC ### Outcome 5 notes: why the top return is on the list
# MAGIC
# MAGIC The first return, `HN-2024-0008`, is on the list mainly due to its deduction to AGI ratio, which pushed it up by 4.15 log-odds, and its wages being about 35% of the previous year's (+1.98); empty withholding (+0.91) and a total tax of 0 (+0.75) also pushed it up, while its low AGI pushed it down (−0.80). These pushes show what moved the model's score, not findings about the filer, and an examiner will decide whether to open a case or not.
# MAGIC
# MAGIC Evidence: cell "Why the top 2024 return is on the list" (given `pushes` cell, log-odds).

# COMMAND ----------

# DBTITLE 1,Groups A and B on the 2023 returns
# Outcome 5 (rule 3): how much of each group's 2023 returns the chosen list takes.
# synthetic_group is attached here for this question only; it is never a feature.
assert "synthetic_group" not in FEATURES
groups = hold_pdf.set_index("return_id").loc[X_hold.index, "synthetic_group"].to_numpy()

# Final flags as exported: the chosen run's rows of outputs/holdout_predictions.csv.
chosen_rows = hp[hp["run_id"] == chosen["run_id"]].set_index("return_id").loc[X_hold.index]
assert np.array_equal(chosen_rows["selected"].to_numpy(), chosen["hold_flags"])
frame = pd.DataFrame({"group": groups, "selected": chosen_rows["selected"].to_numpy(),
                      "actual_change": chosen_rows["actual_change"].to_numpy()})

group_rows = []
for g, d in frame.groupby("group"):
    sel, n, ch = int(d.selected.sum()), len(d), int(d.actual_change.sum())
    tp = int(((d.selected == 1) & (d.actual_change == 1)).sum())
    group_rows.append({"group": g, "selected": sel, "scored": n, "selection_rate_pct": round(100 * sel / n, 2),
                       "actual_changes": ch, "change_rate_pct": round(100 * ch / n, 2),
                       "selected_and_changed": tp,
                       "precision_pct": round(100 * tp / sel, 2) if sel else None,
                       "recall_pct": round(100 * tp / ch, 2) if ch else None})
group_table = pd.DataFrame(group_rows)
assert set(group_table["group"]) == {"A", "B"}
assert group_table["selected"].sum() == chosen["metrics"]["flagged"] == 40
assert group_table["scored"].sum() == len(X_hold) == 1000
assert group_table["actual_changes"].sum() == int(y_hold.sum())

rates = group_table.set_index("group")["selection_rate_pct"]
GROUP_GAP_PP = round(abs(100 * group_table.selected[0] / group_table.scored[0]
                         - 100 * group_table.selected[1] / group_table.scored[1]), 2)
print(group_table.to_string(index=False))  # plain-text copy, so the table always shows in the output
print(f"selection-rate gap: {GROUP_GAP_PP:.2f} percentage points (higher {rates.idxmax()} minus lower {rates.idxmin()})")
display(group_table)

# COMMAND ----------

# DBTITLE 1,Outcome 5 notes: groups A and B
# MAGIC %md
# MAGIC ### Outcome 5 notes: groups A and B
# MAGIC
# MAGIC Of the closed-result 2023 returns, the list took 29 of group A's 663 returns (4.37%) compared to group B's 11 of 337 (3.26%). This is a gap of 1.11 percentage points. Group A also had a higher share of actual changes (9.80% against 8.90%), but the error rates differ more than selection rates: group B has 8 of the list's 13 no-change examinations. The comparison alone cannot tell Harbor what caused this difference; `synthetic_group` is not a feature, but it may be linked to features the model uses, and the counts are small (11 selections in group B).
# MAGIC
# MAGIC Evidence: cell "Groups A and B on the 2023 returns".

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6. Two tasks: trained model or prompting; the report and the exports
# MAGIC See CHALLENGE.md, outcome 6, and "What to submit and how it is checked".
# MAGIC For each task, write your choice, your reasons and who checks the output in SUBMISSION.md:
# MAGIC - the cover-sheet summary;
# MAGIC - letters about paying over time, each sent to one of three teams.
# MAGIC
# MAGIC Write SUBMISSION.md beside this notebook and the exports under `OUTPUTS`, at the root of your fork's Git folder.

# COMMAND ----------

# Outcome 6 needs no code: both technique choices are written in SUBMISSION.md, "Two tasks: trained model or prompting".
# The exports are written by the outcome 3 and 4 cells above.