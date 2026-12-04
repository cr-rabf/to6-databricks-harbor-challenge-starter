# Report to the Harbor examination group

Complete this file in Databricks, at the root of your public fork of the Harbor starter. Keep its README.md as the task's navigation page. Write for the group's
manager; name the notebook section or export that holds each number. To hand in, commit and
push this file, `notebook.py` and your exports in `outputs/` to your fork's `main`, then submit
your fork's base URL, `main` and the final commit SHA in Classroom
([START_HERE.md](START_HERE.md), step 4).

## The group's result

What the label records; its counts before training; the accuracy every candidate must beat, and
on which returns.

The label `exam_result` is the recorded outcome of a closed case. The result is either `change` or `no change`. The model will learn this as `actual_change` with 1 meaning change and 0 meaning no change. An empty `exam_result` means the case hasn't been closed, so its outcome is unknown. These are kept out of the training and judging.

**Counts before training** (`closed_returns` @ version 34; these match notebook cells "Label values and
counts by tax year" and "Eligible rows and the change label"):

| Tax year | change | no change | empty (not closed) | Total | Change share of closed results |
|---|---|---|---|---|---|
| 2020 | 62 | 588 | 50 | 700 | 9.54% |
| 2021 | 77 | 573 | 50 | 700 | 11.85% |
| 2022 | 53 | 647 | 50 | 750 | 7.57% |
| 2023 | 95 | 905 | 60 | 1,060 | 9.50% |
| Total | 287 | 2,713 | 210 | 3,210 | 9.57% |

The only values that occur are **change**, **no change**, and **empty**. 

**The majority result in years 2020-2022 was `no change`.** Predicting `no change` on every closed case for 2023 is correct 905 times for the 1,000 cases. 60 of the 2023 cases were excluded as they did not have a value in `exam_result`. This means that every candidate **must beat .905 accuracy** 

## What the model learns from

Each feature kept: its source field, its reason, its timing. The columns left out, in one line.
How empty amounts were handled.

Timing comes from column comments.

| Feature | Source field | Reason | Timing |
|---|---|---|---|
| `agi` | `agi_amt` | Adjusted gross income. Can possibly be understated | Form 1040 body, when filed |
| `total_tax` | `total_tax_amt` | Tax amount due. A low amount could indicate underreporting. | Form 1040 body, when filed |
| `withholding` | `withholding_amt`, when empty, zero-filled | Tax amount withheld by employer; used to determine balance owed or refunded. | Form 1040 body, when filed |
| `withholding_missing` | 1 where `withholding_amt` is empty | Used to determine which returns had a missing withholding amount. | When filed |
| `prior_year_amended` | `prior_year_amended` | Amended returns have been corrected - the filer's figures have needed correcting before. | Filing records, before this return is filed |
| `wage_ratio` | `wages_amt` / `wages_prior_year_amt` | An unusual change in wages from year to year might be worth investigating. | This year's and last year's Form 1040 |
| `deduction_to_agi` | `deduction_amt` / `agi_amt` | An unexpected ratio should indicate something to investigate. | Form 1040 body, when filed |

**Left out:** `return_id` and `filer_zip` were excluded as identifying characteristics (the return, and where the filer lives: rule 2); `posted_adjustment_amt` and `exam_result` are post-exam results and would lead to leakage (rule 1; `synthetic_group` is excluded as stated in the challenge (rule 3); `tax_year` is where the data is split. Excluded to prevent the model from learning anything for specific tax years.

**Empty amounts:** research showed that `withholding_amt` is the only column that is ever empty. Empty values are zero-filled and flagged by `withholding_missing` (1 when empty). A true zero amount will have `withholding_missing` = 0.

## Two candidates, from the record

The two runs (names and IDs), what each recorded, and how they compare with each other and with
the accuracy they must beat.

## Which error costs more for this group, and the list

Your sentence on which error costs more for this group, and why. For each candidate on the 2023
returns: the four counts, precision and recall. The candidate and threshold you chose and how
your sentence decided them; the group's capacity; whether returns share the score at the cut, and
how the group chooses between them so that the list holds no more than the capacity. The 2024
list: how many returns, and where it is. Give the capacity threshold for each year's eligible
batch. If you select fewer than capacity, report your stricter cutoff and use numbers from the 2023 results
to explain why a shorter list serves the group (for example, compare the errors at both cutoffs).

### Checks from the submitted notebook

Insert your notebook's table here. Show the actual years and eligible row counts for learning
and evaluating the majority baseline. For both candidates on 2023 and the chosen candidate on
2024, show batch size, capacity-score cutoff, counts above and equal to that cutoff, and the
final flagged count. Name the notebook cell that produced these values.

## Why a return is on the list

The top 2024 return, explained in two sentences an
examiner can read. Give its return ID as it appears in the new list. Refer to the model's
calculated contributions for that return and describe the main features and directions.

## Groups A and B

For each group, report selected / eligible closed-result returns in the 2023 holdout, its rate, and the gap in percentage points. Explain what the comparison tells the examiner and what remains unknown.

## Two tasks: trained model or prompting

For each task: your choice, your reasons by the labelled data the group has, the cost (to build,
and to run) and the harm of a wrong answer, and who checks the output.

### The cover-sheet summary

### Letters about paying over time, sent to one of three teams

## Files and limits

The files under `outputs/` that belong to this report (not practice files). What
you could not check. Give the full notebook source commit SHA and chosen MLflow run ID.
List both pinned input versions, effective Python and model-library versions, seeds and tie rule,
and the Databricks steps/settings to regenerate the three CSVs from scratch.

### Pinned inputs

Both tables are read at a fixed Delta version with `versionAsOf`, then sorted by `return_id`
(notebook cell "Pinned inputs and run settings").

| Table | Delta version | Rows read |
|---|---|---|
| `training.to6_challenge4_inputs.closed_returns` | 34 | 3,210 |
| `training.to6_challenge4_inputs.new_returns` | 13 | 500 |

### Python and model-library versions

Effective versions printed by the same cell, on the assigned serverless Python 3.12 environment:

| Package | Version |
|---|---|
| Python | 3.12.3 |
| scikit-learn | 1.7.2 |
| MLflow | 3.12.0 |
| pandas | 2.3.3 |
| numpy | 2.3.4 |
| SHAP | 0.49.1 (pinned with `%pip install shap==0.49.1`) |

### Seed

`SEED = 24`, set in the cell "Pinned inputs and run settings" (also passed to `np.random.seed`).
The same value is used for every random step in the notebook.
