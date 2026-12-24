# Python package

The t-boost Python package provides the following classes, functions and modules. See
[Quick start](../quickstart.md) for examples.

## Classes {#classes}

The classes are what you train, inspect and deploy a model with: start from one of the two
estimators.

### [TBoostRegressor](tboostregressor/index.md)

**Class purpose**

Training and applying regression models: `squared_error`, `poisson`, `gamma` and `tweedie`.

### [TBoostClassifier](tboostclassifier/index.md)

**Class purpose**

Training and applying classification models: logistic for two classes, softmax for three or
more.

### [ContributionMatrix](contribution-matrix.md)

**Class purpose**

The dense result of `predict_contributions(return_format="matrix")`.

## Functions {#functions}

### [recommended_recipe](recommended-recipe.md)

Return an estimator configured with the benchmark recipe. 

### [report_html](report-html.md)

Render a model report as one self-contained HTML page. Use for saving the report into a page to share.

## Modules {#modules}

The modules measure a model on new data, so you can compare it with other models, including
ones not built with t-boost.

### [metrics](metrics.md)

Deviances and weight-aware ranking metrics, calculated separately from the training.

## Training parameters {#training-parameters}

The training parameters are useful for changing how a model is trained and what its tables look
like, when the defaults are not what you need. Both estimator classes take the same parameters.

### [Training parameters](../training-parameters/index.md)

Every parameter of the estimators, grouped by the stage of training it controls.

## Exceptions and warnings {#exceptions}

### [TBoostError and its subclasses, PrecisionWarning](exceptions.md)

The errors raised by t-boost, and the warning issued when features are converted to `float32`.
