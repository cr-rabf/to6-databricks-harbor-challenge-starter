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

Both candidates were trained on the 2,000 closed-result returns of 2020-2022 and judged on the
1,000 closed-result returns of 2023, using the same seven features (notebook cell "Train, score and
record two candidates"). Each is its own MLflow run in the challenge experiment; `outputs/runs.csv`
holds both, read back from MLflow (cell "Export the two runs to outputs/runs.csv").

| Run name | Run ID | Model and settings |
|---|---|---|
| `logreg_candidate` | `a151b38c51e54e32960510103637ec68` | Logistic regression, `C = 1.0`, L2 penalty, features scaled by a `StandardScaler` fitted on 2020-2022 |
| `tree_candidate` | `8d89fe5b4598418cbb859816cff7a2ea` | Decision tree, `max_depth = 4`, `min_samples_leaf = 20` |

**What each run recorded.**

* **Parameters:** model type and settings; feature list; learning, judging and list years; row
  counts; input versions (34 and 13); seed (24); capacity rule (4 for every full 100 scored); tie
  rule (score, then higher `total_tax_amt`, then `return_id`); the measure (precision and recall of
  the final 2023 flags).
* **Metrics, from each candidate's final 2023 flags at capacity (40 of 1,000):** `tp`, `fp`, `fn`,
  `tn`, `precision`, `recall` and accuracy; AUC and average precision of the scores before the cut;
  the capacity-score cutoff and the counts above it, equal to it and flagged.
* **The fitted model**, saved with each run.

| Measure (2023, 40 flagged) | `logreg_candidate` | `tree_candidate` |
|---|---|---|
| Changes found (tp) | 27 | 23 |
| No-change flagged (fp) | 13 | 17 |
| Changes missed (fn) | 68 | 72 |
| Correctly not flagged (tn) | 892 | 888 |
| Precision | 67.50% | 57.50% |
| Recall | 28.42% | 24.21% |
| Accuracy (must beat 0.905) | 0.919 | 0.911 |
| AUC | 0.817 | 0.806 |
| Average precision | 0.449 | 0.373 |

**How they compare.** Both beat the 0.905 baseline accuracy on the same 1,000 returns, which means
each finds more than 20 real changes in its 40 flags. The logistic regression is ahead on every
measure: 4 more changes found and 4 fewer no-change examinations at the same capacity, and better
ranking overall (AUC 0.817 against 0.806). The tree gives few distinct scores, so 20 returns share
its cutoff score of 0.5000 and the tie rule chose 5 of them; the logistic regression has one return
at its cutoff (0.4676). Which candidate the group uses, and at what threshold, is decided in "Which
error costs more for this group, and the list".

## Which error costs more for this group, and the list

Your sentence on which error costs more for this group, and why. For each candidate on the 2023
returns: the four counts, precision and recall. The candidate and threshold you chose and how
your sentence decided them; the group's capacity; whether returns share the score at the cut, and
how the group chooses between them so that the list holds no more than the capacity. The 2024
list: how many returns, and where it is. Give the capacity threshold for each year's eligible
batch. If you select fewer than capacity, report your stricter cutoff and use numbers from the 2023 results
to explain why a shorter list serves the group (for example, compare the errors at both cutoffs).

**Which error costs more.** False positives cost more because of the 6 hours spent per return by
examiners with no revenue collected, so the candidate with the fewest at capacity (logistic
regression) was chosen. Logistic regression had 13 FP vs 17 from the tree. Stricter cutoffs would
save only 2-3 examinations while missing 3-7 more changes, possibly offsetting any potential gains.

**Each candidate on the 1,000 closed-result 2023 returns, at capacity (40 flagged)** (cell "Train,
score and record two candidates"; recounted from `outputs/holdout_predictions.csv` in cell "Chosen
candidate and the 2023 holdout export"):

| Candidate | tp | fp | fn | tn | Precision | Recall |
|---|---|---|---|---|---|---|
| `logreg_candidate` | 27 | 13 | 68 | 892 | 67.50% | 28.42% |
| `tree_candidate` | 23 | 17 | 72 | 888 | 57.50% | 24.21% |

**How the sentence set the candidate and threshold.** Weighting false positives more points to the
candidate with the fewest at the group's capacity: `logreg_candidate`, run `a151b38c51e54e32960510103637ec68`.
A stricter cutoff was considered and rejected on the 2023 results (cell "Stricter cutoffs on 2023:
how the errors change"). The logistic regression's precision stays between 66.67% and 70.00% from
20 to 40 flags, so a shorter list saves few no-change examinations for each change it gives up:

| List size (logistic regression) | fp saved vs 40 | Examiner hours saved | Extra changes missed |
|---|---|---|---|
| 35 | 2 | 12 | 3 |
| 30 | 3 | 18 | 7 |
| 20 | 7 | 42 | 13 |

The list therefore uses the **full capacity**.

**Capacity and the capacity threshold for each batch.** The group can open 4 for every full 100
scored. 2023: 1,000 closed-result returns, capacity 40, capacity threshold (the 40th score)
0.4676010294693325. 2024: 500 new returns, capacity 20, capacity threshold (the 20th score)
0.5015347048199902.

**Ties at the cut.** Returns sharing the score at the cut are ordered by higher `total_tax_amt`
(to focus on higher-valued returns), then `return_id`, so the list never holds more than the
capacity. For the logistic regression one return sits at the 2023 cutoff and one at the 2024
cutoff, so no tie arises; for the tree on 2023, 20 returns share its cutoff score of 0.5 and the
rule chose 5 of them.

**The 2024 list.** 20 of the 500 new returns are selected: the first 20 rows of
`outputs/new_returns_list.csv`, which lists all 500 in score order under the tie rule (cell "Score
2024 and write the group's list"). The top return is `HN-2024-0008`.

### Checks from the submitted notebook

Insert your notebook's table here. Show the actual years and eligible row counts for learning
and evaluating the majority baseline. For both candidates on 2023 and the chosen candidate on
2024, show batch size, capacity-score cutoff, counts above and equal to that cutoff, and the
final flagged count. Name the notebook cell that produced these values.

Produced by cell "Checks for the report" (also saved as `outputs/check_table.csv`):

| Batch | Years | Eligible rows (batch size) | Capacity | Capacity-score cutoff | Above cutoff | Equal to cutoff | Flagged |
|---|---|---|---|---|---|---|---|
| Baseline: learn majority class | 2020-2022 | 2,000 | - | - | - | - | - |
| Baseline: measure accuracy (0.905) | 2023 | 1,000 | - | - | - | - | - |
| `logreg_candidate` | 2023 | 1,000 | 40 | 0.4676010294693325 | 39 | 1 | 40 |
| `tree_candidate` | 2023 | 1,000 | 40 | 0.5 | 35 | 20 | 40 |
| `logreg_candidate` (chosen) | 2024 | 500 | 20 | 0.5015347048199902 | 19 | 1 | 20 |

Every batch's list holds exactly its capacity.

## Why a return is on the list

The top 2024 return, explained in two sentences an
examiner can read. Give its return ID as it appears in the new list. Refer to the model's
calculated contributions for that return and describe the main features and directions.

The first return, `HN-2024-0008`, is on the list mainly due to its deduction to AGI ratio, which
pushed it up by 4.15 log-odds, and its wages being about 35% of the previous year's (+1.98); empty
withholding (+0.91) and a total tax of 0 (+0.75) also pushed it up, while its low AGI pushed it down
(−0.80). These pushes show what moved the model's score, not findings about the filer, and an
examiner will decide whether to open a case or not.

(Contributions from the given `pushes` cell, in log-odds, in notebook cell "Why the top 2024 return
is on the list"; the return ID is row 1 of `outputs/new_returns_list.csv`.)

## Groups A and B

For each group, report selected / eligible closed-result returns in the 2023 holdout, its rate, and the gap in percentage points. Explain what the comparison tells the examiner and what remains unknown.

Of the closed-result 2023 returns, the list took 29 of group A's 663 returns (4.37%) compared to
group B's 11 of 337 (3.26%). This is a gap of 1.11 percentage points. Group A also had a higher
share of actual changes (9.80% against 8.90%), but the error rates differ more than selection rates:
group B has 8 of the list's 13 no-change examinations. The comparison alone cannot tell Harbor what
caused this difference; `synthetic_group` is not a feature, but it may be linked to features the
model uses, and the counts are small (11 selections in group B).

(Chosen candidate's final 2023 flags from `outputs/holdout_predictions.csv`, in notebook cell
"Groups A and B on the 2023 returns".)

## Two tasks: trained model or prompting

For each task: your choice, your reasons by the labelled data the group has, the cost (to build,
and to run) and the harm of a wrong answer, and who checks the output.

### The cover-sheet summary

Choice: prompting an LLM. Because Harbor keeps no past summaries marked good or bad, no labelled
examples are available to train a model. Prompting would need only a written prompt and a few test
cases. It would cost less to build, with a small cost per summary written. An incorrect summary
could lead to a case being misstated or read as a finding about the taxpayer. Each examiner should
check the summary of every case they own. No PII will be passed in the prompt - any identifying
details will be removed first.

### Letters about paying over time, sent to one of three teams

Choice: trained model. Because the mail room keeps 6,000 past letters, each marked with the team
that answered it, this is enough to train a three-team classifier and to measure it on letters it
has not seen before. Building it would be more expensive than a prompt, but with a rate of 40
letters per week, the cost per letter run is very low. A letter sent to the wrong team waits until
that team sends it on. The mail room can spot-check the routing.
No PII will be used in the model - any identifying details will be removed first.

## Files and limits

The files under `outputs/` that belong to this report (not practice files). What
you could not check. Give the full notebook source commit SHA and chosen MLflow run ID.
List both pinned input versions, effective Python and model-library versions, seeds and tie rule,
and the Databricks steps/settings to regenerate the three CSVs from scratch.

### Files under `outputs/`

| File | Belongs to this report | Written by notebook cell |
|---|---|---|
| `runs.csv` | Yes: both candidate runs, their parameters and metrics | "Export the two runs to outputs/runs.csv" |
| `holdout_predictions.csv` | Yes: every eligible 2023 return, once per candidate | "Chosen candidate and the 2023 holdout export" |
| `new_returns_list.csv` | Yes: all 500 new returns in list order; the first 20 are selected | "Score 2024 and write the group's list" |
| `check_table.csv` | Yes, as support: the check table in "Checks from the submitted notebook" | "Checks for the report" |
| `connection-practice.json` | **No**: practice file from the connection check, not evidence | (connection practice) |

### Source commit and chosen run

* **Notebook source commit (full SHA):** `062c45a5f33b139098fa7cfac61dba7907f1a27a`
* **Chosen MLflow run:** `logreg_candidate`, run ID `a151b38c51e54e32960510103637ec68`, in the challenge experiment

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

### Tie rule

Returns are ordered by score (high first), then `total_tax_amt` (high first, to focus on
higher-valued returns), then `return_id` (ascending). The list takes the first 4 for every full 100
scored, so it never holds more than the capacity (notebook cell "Train, score and record two
candidates", `TIE_RULE`).

### Regenerate the three CSVs

1. Open the Git folder for this fork in Databricks at the source commit above, and attach the
   assigned serverless Python 3.12 environment.
2. Run every cell top to bottom, including the `%pip install shap==0.49.1` and restart cells. Both
   tables are read at versions 34 and 13, and `SEED = 24`.
3. The notebook logs two new MLflow runs, `logreg_candidate` and `tree_candidate`, and writes the
   three CSVs (and `check_table.csv`) to `outputs/`. A replay creates new run IDs; match runs by
   name. With the same inputs, versions and seed, the counts and scores should match this report.

### What could not be checked

* `posted_adjustment_amt` records amounts posted to an account, not amounts collected, so "no
  revenue collected" for no-change examinations rests on nothing having been posted.
* The 2024 cases have not closed, so the list's real precision and recall on 2024 are unknown.
* The cause of the difference between groups A and B cannot be determined from these data.
* The fixed model settings were not compared with tuned ones, so it is not known whether other
  settings would do better.
* The pushes are measured against a 100-row sample of the 2020-2022 returns (the given cell's
  normal behaviour).
* The build and run costs in "Two tasks" are reasoned from the brief, not measured.
* All returns and amounts are synthetic, made up by the course, so these results say nothing about
  real returns.
