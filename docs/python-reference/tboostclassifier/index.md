# TBoostClassifier

[See Model architectures for more information](../../features/training.md){ .md-button .tb-info }

--8<-- "_snippets/tboostclassifier_signature.md"

## Purpose {#purpose}

Implementation of [the scikit-learn estimator API](https://scikit-learn.org/stable/developers/develop.html)
for t-boost classification. scikit-learn itself is optional: without it, the class runs
standalone with the same methods.

Supports model training, inference and auxiliary calculations like rating tables, prediction
contributions and feature importance.

The model depends on the number of classes in the target:

- Two classes — A logistic model (see
  [Classification: objectives and metrics](../../objectives/classification.md)).
- Three or more classes — A softmax model with one set of rating tables per class (see
  [Multiclassification: objectives and metrics](../../objectives/multiclassification.md)).

<details class="tb-section" markdown="block">
<summary markdown="block">

## Parameters {#parameters}

</summary>

Both classes take the same parameters, grouped below; see
[Training parameters](../../training-parameters/index.md) for the full list on one page.

### [Common parameters](../../training-parameters/common.md)

The objective, tree size, learning rate, regularization and sampling.

### [Early stopping settings](../../training-parameters/early-stopping.md)

When training stops, judged on held-out objects.

### [Quantization settings](../../training-parameters/quantization.md)

How numerical features are binned.

### [Interaction settings](../../training-parameters/interaction.md)

How readily trees add interactions, and the size of the tables they build.

### [Categorical features settings](../../training-parameters/categorical.md)

Which features are categorical, and how they are encoded.

### [Bagging settings](../../training-parameters/bagging.md)

The number of bags, their samples and the out-of-bag refit.

### [Pruning settings](../../training-parameters/pruning.md)

Which tables are deployed, and limits on their number and size.

### [Fold vote pruning settings](../../training-parameters/pruning-fold-vote.md)

The cross-validated vote that decides which tables to keep.

### [Banding settings](../../training-parameters/banding.md)

How far neighbouring bins are merged into bands.

### [Graduation settings](../../training-parameters/graduation.md)

How the deployed tables are smoothed.

### [Purification settings](../../training-parameters/purification.md)

The reference measure the tables are purified against.

### [Multiclassification settings](../../training-parameters/multiclassification.md)

How tables are selected for a model with three or more classes.

### [Performance settings](../../training-parameters/performance.md)

Threads, histogram precision and speed shortcuts.

### [Advanced settings](../../training-parameters/advanced.md)

Refits, DART and other settings rarely needed.

</details>

<details class="tb-section" markdown="block">
<summary markdown="block">

## Attributes {#attributes}

</summary>

### [classes_](attributes.md#classes_)

The class labels seen during `fit`.

### [feature_importances_](attributes.md#feature_importances_)

Return the importance of each input feature, in the order of the input columns.

### [required_columns](attributes.md#required_columns)

The input columns needed to apply the model.

### [n_features_in_](attributes.md#n_features_in_), [feature_names_in_](attributes.md#feature_names_in_)

The number and the names of the features seen during `fit`.

### [categories_](attributes.md#categories_)

The levels of each categorical feature seen during `fit`.

### [link](attributes.md#link)

The link between the raw score and the prediction: `logit` or `softmax`.

### [n_trees_](attributes.md#n_trees_), [n_trees_per_bag_](attributes.md#n_trees_per_bag_)

The number of trees in the model, overall and per bag (binary classification).

### [stopping_reason_](attributes.md#stopping_reason_), [stopping_reason_per_bag_](attributes.md#stopping_reason_per_bag_)

Why the training stopped, overall and per bag (binary classification).

### [evals_result_](attributes.md#evals_result_)

Return the values of metrics calculated during the training.

### [pruning_report_](attributes.md#pruning_report_), [graduation_report_](attributes.md#graduation_report_)

The records of the table selection and of graduation.

### [binding_report_](attributes.md#binding_report_)

Which of the parameters set away from their defaults took effect on the fit.

### [metadata](attributes.md#metadata)

Your own JSON metadata, saved with the model.

</details>

<details class="tb-section tb-methods" markdown="block">
<summary markdown="block">

## Methods {#methods}

</summary>

<div class="tb-filter" role="group" aria-label="Show methods" hidden>
<button type="button" data-filter="all" aria-pressed="true">All</button>
<button type="button" data-filter="building" aria-pressed="false">Building</button>
<button type="button" data-filter="evaluation" aria-pressed="false">Evaluation</button>
<button type="button" data-filter="deployment" aria-pressed="false">Deployment</button>
</div>

<div class="tb-method" data-group="building" markdown="block">

### [fit](fit.md)

Train a model.

</div>

<div class="tb-method" data-group="building" markdown="block">

### [get_params](get_params.md)

Return the values of all training parameters.

</div>

<div class="tb-method" data-group="building" markdown="block">

### [set_params](set_params.md)

Set the training parameters.

</div>

<div class="tb-method" data-group="building" markdown="block">

### [predict](predict.md)

Apply the model to the given dataset to predict the class labels.

</div>

<div class="tb-method" data-group="building" markdown="block">

### [predict_proba](predict_proba.md)

Apply the model to the given dataset to predict the probability that the object belongs to the
given classes.

</div>

<div class="tb-method" data-group="building" markdown="block">

### [decision_function](decision_function.md)

Apply the model to the given dataset and return the raw score on the logit scale.

</div>

<div class="tb-method" data-group="evaluation" markdown="block">

### [predict_contributions](predict_contributions.md)

Calculate the contribution of each rating table to the prediction for every object.

</div>

<div class="tb-method" data-group="evaluation" markdown="block">

### [score](score.md)

Calculate the Accuracy metric for the objects in the given dataset.

</div>

<div class="tb-method" data-group="evaluation" markdown="block">

### [tables](tables.md)

Export the exact rating tables of the model as a JSON document.

</div>

<div class="tb-method" data-group="evaluation" markdown="block">

### [cell_indices](cell_indices.md)

Return the rating-table cell every object falls in (binary classification).

</div>

<div class="tb-method" data-group="evaluation" markdown="block">

### [actual_vs_expected](actual_vs_expected.md)

Calculate actual versus expected totals by rating-factor level (binary classification).

</div>

<div class="tb-method" data-group="evaluation" markdown="block">

### [pricing_report](pricing_report.md)

Return the model report: fit quality, structure, pruning, rating tables, actual versus expected,
drift and review flags.

</div>

<div class="tb-method" data-group="evaluation" markdown="block">

### [html_report](html_report.md)

Return the model report as one self-contained HTML page.

</div>

<div class="tb-method" data-group="evaluation" markdown="block">

### [unseen_values](unseen_values.md)

Count the categorical values in the dataset that are absent from the training data.

</div>

<div class="tb-method" data-group="evaluation" markdown="block">

### [check_bindings](check_bindings.md)

Raise an error if a parameter set away from its default had no effect on the fit.

</div>

<div class="tb-method" data-group="deployment" markdown="block">

### [to_bytes](to_bytes.md)

Serialize the trained model to a compact binary format.

</div>

<div class="tb-method" data-group="deployment" markdown="block">

### [to_json](to_json.md)

Serialize the trained model to a JSON document.

</div>

<div class="tb-method" data-group="deployment" markdown="block">

### [from_bytes](from_bytes.md)

Load a model from the binary format written by `to_bytes`.

</div>

<div class="tb-method" data-group="deployment" markdown="block">

### [from_json](from_json.md)

Load a model from the JSON document written by `to_json`.

</div>

</details>
