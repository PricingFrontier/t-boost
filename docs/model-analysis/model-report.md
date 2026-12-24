# Model report

The model report gathers what a reviewer needs to decide whether a model is ready for
production:

- **Performance:** Deviance explained, Gini and Lorenz curves.
- **Calibration:** Actual vs Expected (A/E) overall, by predicted decile, and by feature and
  interaction.
- **Explainability:** Feature importance, relativities, SHAP values, how interactions change those
  effects, and the full values of every deployed rating table.
- **Model build:** The pruning path (which tables were kept or dropped, and why), the smoothing
  strength of each table, and training curves.
- **Diagnostics:** Review flags with adjustable thresholds, data drift and data quality checks.

There are three ways to produce it:

- pricing_report ([TBoostRegressor](../python-reference/tboostregressor/pricing_report.md),
  [TBoostClassifier](../python-reference/tboostclassifier/pricing_report.md)): the report as a
  JSON-serializable dictionary, the record to keep beside the model;
- [report_html](../python-reference/report-html.md): a report rendered as one self-contained
  HTML page;
- html_report ([TBoostRegressor](../python-reference/tboostregressor/html_report.md),
  [TBoostClassifier](../python-reference/tboostclassifier/html_report.md)): both in one call.

```python
import json

import t_boost

report = model.pricing_report(train_data, "ClaimCount", exposure="Exposure",
                              eval_set=(test_data, "ClaimCount"), eval_exposure="Exposure",
                              name="Motor frequency v3")
with open("freq_report.json", "w") as f:
    json.dump(report, f)
with open("freq_report.html", "w") as f:
    f.write(t_boost.report_html(report))
```

## Supported models

- Regression
- Binary classification
- Multiclassification (one-vs-rest; choose a class on the report page)

## Speed

Reports are fast. The row-level calculations run natively, so a report on a million rows takes
about as long as scoring them.

## Passing data

The first dataset you pass is always treated as the training data. Use `eval_set` to add more
datasets after it. There are three setups.

**Train and test (recommended)**. Pass one `(data, target)` pair to `eval_set`:

```python
report = model.pricing_report(train_data, "ClaimCount", exposure="Exposure",
                              eval_set=(test_data, "ClaimCount"),
                              eval_exposure="Exposure")
```

**Train, validation and test**. Pass a list of two pairs to `eval_set`, validation first and test
second. `eval_exposure` becomes a list to match:

```python
report = model.pricing_report(train_data, "ClaimCount", exposure="Exposure",
                              eval_set=[(valid_data, "ClaimCount"),
                                        (test_data, "ClaimCount")],
                              eval_exposure=["Exposure", "Exposure"],
                              labels=("train_2022", "validation", "test_2022"))
```

**Test only**. Pass the test data as the main dataset and rename it with `labels`:

```python
report = model.pricing_report(test_data, "ClaimCount", exposure="Exposure",
                              labels=("test",))
```

Renaming changes only the label. The report still treats this dataset as the training data, so:

- **The checks that compare later datasets with the first don't run.** These are positive
  deviance explained, the train-to-test gap and PSI. Nothing flags a model that does no better
  than a constant, so read its deviance explained yourself. Unseen categorical values are still
  checked, against the categories the model was fitted on.
- **The overall A/E check is stricter.** It uses the train threshold (0.02) instead of the test
  threshold (0.05). To use the test threshold, add `thresholds={"ae_train": 0.05}`.
- **What the page computes on the train data comes from this dataset.** That covers the SHAP
  values, the feature importance, the factor bands, the train exposure and the tables' support,
  and so the thin cell and missing-value checks. The tables are centred on this dataset too, so
  the intercept and every relativity shown differ from a train and test report, though the
  predictions don't.
- **The Checks tab says "train data only: every metric is in-sample".** You can ignore this note:
  the report can't tell that the data was held out.

Use test only when you just want fit and calibration on the test set. The report is designed
around train and test.

### Do I need validation data?

Usually not. t-boost's bags hold back some objects for early stopping and pruning, so train and
test are enough. Add validation data only if you want to compare settings.

!!! note

    The report describes whatever data you pass in. It can't check which rows were used to fit
    the model, so make sure your test data really was held out.


## Logging the report with MLflow {#mlflow}

Log the report as it is: t-boost has no MLflow code, and the report is built to be logged
directly.

```python
import mlflow

report = model.pricing_report(...)
mlflow.log_metrics(report["summary_metrics"])            # flat, finite, valid metric names
mlflow.log_dict(report, "t_boost/report.json")           # the full record
mlflow.log_text(t_boost.report_html(report), "t_boost/report.html")
```

The page has no scripts and loads nothing from the network, so it displays in MLflow's artifact
viewer.

## The report at a glance { #sections }

The report is a single HTML page with seven tabs. Each tab answers a different question:

| Tab | Use it to |
|---|---|
| [Overview](#overview) | See the headline results on one screen |
| [Performance](#performance) | Check fit, calibration and balance by feature |
| [Factors](#factors) | Compare each rating factor's table with the data |
| [Interactions](#interactions) | See how interactions change each feature's effect |
| [Tables](#tables) | Read the numbers in every deployed table |
| [Build](#build) | See how the model was pruned, smoothed and trained |
| [Checks](#checks) | Review flags, data checks and model settings |

### Try the example report

The example below is a claim frequency model fitted on the public French motor dataset
(freMTPL). Scroll inside it, or
[open it full screen](../assets/model_report_demo.html){target=_blank}.

<iframe src="../../assets/model_report_demo.html" title="Example model report" loading="lazy"
        style="width:100%; height:720px; border:1px solid var(--md-default-fg-color--lightest); border-radius:4px;"></iframe>

### Features on every tab

- **Dataset switch.** Select the dataset to show in colour. The report opens on the last dataset
  you passed, because it's the most independent one.
- **Datasets side by side.** The selected dataset is drawn in colour and the others in grey, so
  you can compare them without scrolling.
- **Labelled lines.** Legends and titles name the dataset behind each line or figure.
- **Consistent colours.** Blue is observed data and orange is the model.
- **Chart details.** Every chart has a one-line caption. Hover to see values, or expand the
  numbers beneath it.

!!! tip "Works without JavaScript"
    The tabs, switches and collapsed sections are plain HTML and CSS, so the report works where
    scripts are blocked.


### Overview {#overview}

The Overview tab is what a reviewer reads first. It fits on one screen (1440 × 900) and shows:

- deviance explained, Gini and A/E for each dataset
- open review flags, grouped by check
- calibration by decile of predicted rate
- feature importance
- the largest one-way tables side by side, on one scale
- pruning gain share against number of tables

Chart titles state the result, not just the topic. For example: *"Top decile 7.5× the bottom;
test decile A/E 0.89–1.07"*.

### Performance {#performance}

The Performance tab shows fit, calibration and balance by feature for each dataset.

#### What's on the tab {#performance-contents}

- **Metrics per dataset:** deviance, null deviance, deviance explained, Gini, normalised Gini and
  A/E.
- **Calibration by decile:** actual and predicted rate for the selected dataset (top), and A/E for
  each dataset (bottom). The selected dataset has ±2 standard deviations shaded.
- **Lorenz curves.**
- **A/E by band for each feature**, beside the Lorenz curves. See
  [Reading the A/E band charts](#reading-the-ae-band-charts).
- **Prediction spread**, below: a histogram of exposure share by predicted rate. The selected
  dataset is shown as bars and the others as outlines.
- **Multiclassification models only:** a class switch, one-vs-rest views for each class, and
  class matrices.

#### Reading the A/E band charts

There's one small chart per feature, all on the same scale. Each band's width shows its share of
the exposure.

- The selected dataset is in colour, with ±2 standard deviations shaded.
- The dashed line is the `factor_ae` tolerance.
- Bands that trigger a review flag are red. Near misses are amber.
- The band furthest from balance is named above each chart.

??? info "Definitions"

    For each object $i$: $y_i$ is the actual value, $\mu_i$ the model's expected value,
    $w_i$ the sample weight, $e_i$ the exposure and $o_i$ the offset.

    - **A/E (actual vs expected)**: total actual divided by total expected,
      $\sum w_i y_i / \sum w_i \mu_i$. A value of 1 means balanced.
    - **Deviance**: how far the predictions are from the actual values. Lower is better.
      It is the objective's mean unit deviance, weighted by the sample weight, with exposure
      and offset included in each expected value. This matches the deviance the fit uses.
      Binary and multiclassification models use the binomial and multinomial deviance (twice
      the negative log-likelihood).
    - **Null deviance**: the deviance of the best constant model on the same objects, with the
      same exposure and offset. For a log link with variance power $p$ and
      $a_i = e_i \exp(o_i)$, the constant rate is
      $c = \sum w_i y_i a_i^{1-p} / \sum w_i a_i^{2-p}$.
    - **Deviance explained**: the share of the null deviance the model removes,
      $1 - D / D_{\text{null}}$. A value of 0 means no better than a constant.
    - **Gini**: how well the model ranks risk. It is the Lorenz (concentration) Gini of the
      actual rate, ranked by predicted rate. For log-link models, exposure is the x-axis.
      Tied predictions form one segment.
    - **Normalised Gini**: the Gini divided by the Gini of a perfect ranking, so 1 is the
      best possible.
    - **Deciles**: ten bands of equal exposure, ordered by predicted rate. Tied predictions
      stay in the same band.
    - **Standard deviation**: the objective's variance function times the Pearson
      dispersion, summed over the band's rows.
    - **Feature A/E scale**: set by the bands the review checks (those holding at least
      `factor_min_mass` of the mass). Thinner bands are clipped at the edge of the scale.
    - **Histogram bins**: shared by every dataset, and log-spaced when the predicted rates
      span more than a factor of 3.

### Factors {#factors}

The Factors tab compares each rating factor's deployed table with the data, one feature at a
time.

#### What's on the tab {#factors-contents}

The **feature list** is sorted by importance. Each feature shows its band furthest from balance on
the selected dataset.

Select a feature to see these layers on one x-axis of its levels (categorical levels are ordered
by their effect):

- **Deployed one-way table:** relativities on a log scale (log link) or odds multipliers (logit
  link). Cells under `thin_cell_mass` of the table's exposure are faded.
- **SHAP values per level**, drawn over the one-way table, on the train data. The dashed line is
  the mean. The band holds 80% of the policies at that level (10th to 90th percentile, weighted
  by exposure).
- **Actual and expected rate by level** on the selected dataset. Levels under `thin_cell_mass` of
  its exposure are faded.
- **A/E of the factor check's bands** for each dataset, with the `factor_ae` tolerance dashed and
  ±2 standard deviations shaded.
- **Train exposure.**

Findings about the feature are listed above the chart. The numbers by band and by level are
collapsed below it.

#### How to read the SHAP band

The SHAP band shows how much the other factors move this feature's effect through interactions:

- **Narrow band:** the one-way table tells the whole story.
- **Wide band:** an interaction matters.

Where the feature is in no interaction, the mean equals its one-way table.

??? info "How importance and SHAP values are calculated"
    **Importance** is the feature's share of model variance in its own one-way table, plus its
    share of the interactions it's in, split evenly across their features.

    **A policy's SHAP value** for a feature is its one-way table plus an equal share of every
    interaction table the feature is in. Because t-boost's tables are centred, this split gives
    the exact interventional Shapley value, and the features' values add up to the score. The
    values are read from the same tables the report shows.


### Interactions {#interactions}

The Interactions tab shows how each interaction table changes its features' effects, and whether
the data agrees.

#### What's on the tab {#interactions-contents}

The **interaction list** is sorted by share of model variance. Each table shows its effect range
over the exposure (the support-weighted 5th to 95th percentile of its cells).

Select an interaction to see:

- **Effect lines** on the levels of the feature with the most levels. The dashed line is that
  feature's one-way table. The solid lines show the effect with this table added, for up to four
  equal-exposure bands of the partner feature.
- **Actual and expected rate** by level of the first feature within each partner band, on the
  selected dataset. Actual is dashed and expected is solid. Actual is faded for pairs under
  `thin_cell_mass` of the exposure.
- **One strip per partner band:** A/E by band of the first feature, with ±2 standard deviations
  shaded and the `factor_ae` tolerance dashed. Band pairs under `factor_min_mass` are faded.

#### How to read it

- **Effect lines that spread apart** mean the interaction matters.
- **A/E that stays near 1 in every strip** means the model captures the interaction.

!!! note
    Three-way tables are averaged over their third feature. Only the 40 largest interactions are
    drawn. The numbers for every table are on the [Tables](#tables) tab.

### Tables {#tables}

The Tables tab shows the numbers in every deployed table.

The **table list** shows every deployed table, sorted by share of model variance, with its effect
range and smoothing strength.

Select a table to see its numbers:

| Table order | Layout |
|---|---|
| One-way | Rows |
| Two-way | A grid (rows: first feature's levels, columns: second feature's levels), with the support grid below |
| Three-way or more | One row per cell |

#### How to read the cells

- Each cell is the relativity (log link), the odds multiplier (logit link) or the value on the
  link scale.
- Cells are tinted light green above no effect and light yellow below, in five steps based on
  their size compared with the table's largest cell.
- Cells with no exposure are grey.
- Interaction tables hold only the adjustment on top of their features' one-way tables.

!!! note
    Tables beyond the page's cell budget, and factored effects, are in the JSON report only.

### Build {#build}

The Build tab shows how the model was built: pruning, smoothing and training.

#### What's on the tab {#build-contents}

- **Out-of-bag gain share against bank size**, with the cutoff marked.
- **Every candidate table as a column** of its variance share, in the order the path adds it.
  Columns are coloured as kept, removed by the variance floor, or past the cutoff.
- **Ranked tables** in collapsible groups: main effects, kept, below the floor, past the cutoff.
- **Smoothing strength** for each table.
- **Training curves:** deviance on each bag's early-stopping objects by boosting round, with the
  round each bag kept. If you passed callbacks to `fit`, the curves also show deviance on each
  bag's training objects.

The training curves fill the top half of their chart. The scale runs from the starting deviance
down to the same distance again below the lowest one.

??? info "How the cutoff and floor are chosen"
    The cutoff is the later of two banks:

    1. the first bank to reach `prune_path_fraction` of the total gain
    2. the first bank within `prune_path_tolerance` of the minimum

    The floor (`prune_min_variance_share`) then removes tables below it, unless a kept table is
    built on them.

!!! warning "Training curves aren't saved"
    The pruning report is saved with the model, but the training curves are kept on the trained
    model only. A report built from a saved and reloaded model has no training curves.

### Checks {#checks}

Review flags, data checks and the model's settings.

- review flags, each with its status (`critical`, `warning`, `info` or `pass`; the page shows
  `info` as "note"), measured value and threshold used.
- data checks.
- parameters set away from their defaults (the rest collapsed).
- model columns and metadata.
- "How to read this report": definitions of every statistic on the page.

!!! note "Flags support a review; they aren't a verdict"
    Each team can apply its own thresholds. Set them with the `thresholds` parameter of
    `pricing_report`. For example, to tighten the test A/E check from its default of 0.05:

    ```python
    report = model.pricing_report(train_data, "ClaimCount", exposure="Exposure",
                                  eval_set=(test_data, "ClaimCount"),
                                  eval_exposure="Exposure",
                                  thresholds={"ae_test": 0.03})
    ```

#### The review flags

Each flag is listed under its check's name, as the Checks tab and the JSON report show it, with
the statuses it can have. Every threshold named here is a key of `thresholds`.

`scoring` (`critical`)
:   A later dataset can't be scored, for example because it has unseen categorical values and
    `unknown_category="error"`. If the first dataset can't be scored, `pricing_report` raises an
    error instead.

`overall_ae` (`warning`)
:   A dataset's overall A/E is outside 1 ± its tolerance: `ae_train`, `ae_validation` or
    `ae_test`.

`beats_null` (`critical`)
:   Deviance explained on a later dataset is 0 or below, so the model doesn't beat a constant.

`train_gap` (`warning`)
:   Deviance explained drops by more than `train_gap` from train to a later dataset.

`holdout_data` (`info`)
:   Only one dataset was passed, so every metric is in-sample.

`graduation` (`info`)
:   Graduation (smoothing of the tables) chose its own strength and then declined to smooth, or
    was adopted without holdout evidence. A declined fixed `graduation_alpha` is reported under
    `binding` instead. See [Graduation settings](../training-parameters/graduation.md).

`early_stopping` (`warning`)
:   A bag reached `n_trees` without [early stopping](../algorithm/early-stopping.md).

`decile_ae` (`warning`)
:   A decile's A/E is off by more than `decile_ae` and by at least `factor_z` standard
    deviations.

`factor_ae` (`warning`)
:   A band's A/E is off by more than `factor_ae` and by at least `factor_z` standard deviations.
    Only bands with at least `factor_min_mass` of the mass are checked.

`decile_ae` and `factor_ae` near misses (`info`)
:   A decile or band is past its A/E tolerance and at least `near_miss_z` standard deviations
    from balance, but short of `factor_z`. Checked on out-of-sample data, or on the only dataset
    if just one was passed.

`missing_level` (`warning`)
:   A one-way table's missing-value level has no exposure but an effect further than
    `missing_effect` from no effect.

`thin_cells` (`info`)
:   A one-way table's thin cells (each under `thin_cell_mass` of the table's exposure) have
    effects outside the range of its other cells.

`psi` (`warning` or `critical`)
:   A feature's PSI from train to a later dataset is above `psi_warn` (`warning`) or
    `psi_critical` (`critical`).

`unseen_values` (`warning` or `info`)
:   A dataset has categorical values the model wasn't fitted on: a `warning` when they hold more
    than `unseen_mass` of the dataset's mass, otherwise `info`.

`binding` (`warning` or `info`)
:   A `binding_report_` row is `INERT` or `OVERRIDDEN` (`warning`), or `UNAVAILABLE` (`info`).

??? info "More on the checks"

    - **Checks that pass** are listed too, with status `pass`. `overall_ae` is `info` when a
      dataset has no expected value, and `early_stopping` is `info` when the bags' stopping
      reasons aren't available.
    - **Setting `factor_z` to `None`** makes the decile and factor band checks use the
      tolerance alone.
    - **Factor bands**: each feature is split into up to ten bands of equal train exposure,
      with the same bands for every dataset. When the check passes, it states the share of
      the exposure it covered.
    - **Missing-value levels**: the flagged effect is what a policy with a missing value
      would be charged. For a table of relativities or odds multipliers, `missing_effect` is
      the distance from 1. For a table on the link scale, it is a share of the table's range.
    - **Unseen categorical values** are checked on every dataset, the first included, against
      the categories seen when the model was fitted. Missing values never count as unseen.
    - **PSI** uses at most 10 bins of each feature's grid, with shares floored at 0.0001.
      It compares the datasets you give it. It isn't a forecast.

## Not in the report {#not-included}

What the page leaves out, and where to find it:

- **Partial dependence plots.** They would repeat the one-way tables, because every interaction
  table averages to no effect over its partner's exposure.
- **Interactions beyond the 40 largest.** Their numbers are still under Tables.
- **Three-way interactions in full.** The Interactions tab averages them over the third feature;
  the Tables tab lists every cell.
- **Tables past the page's cell budget, and factored effects.** They are in the JSON report
  only.
- **Training curves for a loaded model.** The curves are kept on the trained model only, so a
  report built from a saved and reloaded model has none.
