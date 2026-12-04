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

# Your work here.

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

# MAGIC %md
# MAGIC ## 4. Set the group's list
# MAGIC See CHALLENGE.md, outcome 4, and rule 7.

# COMMAND ----------

# Your work here.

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

# Your work here.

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

# Your work here.