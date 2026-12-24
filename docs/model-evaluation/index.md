# Model evaluation

A t-boost model is a set of rating tables, so evaluating it means checking both how well it
predicts and what its tables say.

- [Rating tables](../model-analysis/rating-tables.md): export the tables that make up the model.
- [Prediction contributions](../model-analysis/contributions.md): how much each table and
  feature adds to a prediction.
- [Feature importance](../model-analysis/feature-importance.md): each feature's share of the
  model's variance.
- [Actual versus expected](../model-analysis/actual-vs-expected.md): compare predictions with
  the observed outcomes, by feature.
- [Model report](../model-analysis/model-report.md): all of the above in one interactive
  report.

## Metrics {#metrics}

Every objective is the deviance of a distribution, and the same deviance measures the fit
throughout training (see [Objectives and metrics](../objectives/index.md)). To measure a model on
new data, use the deviances and ranking metrics, such as the ordered Gini, of the
[t_boost.metrics](../python-reference/metrics.md) module. The `score` method gives R2 for
[TBoostRegressor](../python-reference/tboostregressor/score.md) and accuracy for
[TBoostClassifier](../python-reference/tboostclassifier/score.md).

## Python package {#python-package}

The methods used in this section are listed under [Python package](../python-reference/index.md).
