# Using early stopping

If overfitting occurs, t-boost can stop the training earlier than the training parameters
dictate. For example, it can be stopped before the specified number of trees are built. Early
stopping is turned on by default. See [Early stopping](../algorithm/early-stopping.md) for how it
works.

## Python package {#python-package}

The following parameters can be set in the constructor of the
[TBoostRegressor](../python-reference/tboostregressor/index.md) and
[TBoostClassifier](../python-reference/tboostclassifier/index.md) classes and are used when the
model is trained:

`validation_fraction`
:   The fraction of the training objects each bag sets aside as its validation dataset (0.1).
    `None` turns early stopping off.

`early_stopping_rounds`
:   The number of iterations to continue the training after the iteration with the optimal
    metric value (500).

`early_stopping_adaptive`
:   Makes the number of iterations to wait grow with the iteration of the best result (1.5).

`early_stopping_min_delta`
:   The minimum relative improvement of the metric for an iteration to become the new best
    (0.0001).

See [Early stopping settings](../training-parameters/early-stopping.md) for details.

The following parameter can be set for the `fit` method:

`callbacks`
:   Functions called after every iteration of every bag. A function that returns a true value
    stops that bag. See `fit` ([TBoostRegressor](../python-reference/tboostregressor/fit.md),
    [TBoostClassifier](../python-reference/tboostclassifier/fit.md)).

There is no separate validation dataset for `fit`: the bags already stop and prune on objects
they hold back. To measure the model on data it never saw, pass that data to the
[model report](../model-analysis/model-report.md).

## Reading the results {#results}

After a fit, the following attributes describe the boosting (before pruning). For
multiclassification the counts are boosting rounds, each of which grows one tree per class:

`n_trees_per_bag_`
:   The number of trees each bag kept.

`stopping_reason_per_bag_`
:   Why each bag stopped: `"early_stopping"`, `"max_trees"` (the `n_trees` limit was reached),
    `"no_split"` (no split cleared `min_split_gain`) or `"callback"`.

`n_trees_`, `stopping_reason_`
:   The largest number of trees, and one summary of the reasons.

`evals_result_`
:   The deviance of every iteration of every bag on its validation objects (and on its training
    objects when `callbacks` are given). It is kept on the trained model only, not saved.

A bag that stopped at `"max_trees"` was still improving on its validation objects when it reached
the `n_trees` limit, so the model may be under-fitted; the
[model report](../model-analysis/model-report.md) warns about it. Raise `n_trees` to let early
stopping end the training.

## Usage examples {#usage-examples}

```python
from t_boost import TBoostRegressor

model = TBoostRegressor(objective="poisson")
model.fit(train_data, "ClaimCount", exposure="Exposure")

print(model.n_trees_per_bag_)          # the trees each bag kept
print(model.stopping_reason_per_bag_)  # why each bag stopped
deviance = model.evals_result_["eval"]["deviance"]  # one curve per bag
```
