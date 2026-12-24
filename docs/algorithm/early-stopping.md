# Early stopping

Each new tree reduces the loss on the training objects, but past some point it starts fitting
their noise instead of the signal. Early stopping ends the training at that point: it measures
the deviance on objects the trees were not trained on, and stops adding trees once it no longer
improves. It is turned on by default.

## The stopping rule {#stopping-rule}

After building each new tree, t-boost calculates the mean deviance of the objective on the
validation dataset. 

??? note "Validation dataset"

    The validation dataset is a fraction of each bag's training objects,
    [`validation_fraction`](../training-parameters/early-stopping.md#validation_fraction)
    (10% by default), set aside before the bag grows its trees. It is stratified by class for
    classification and by zero versus non-zero target for the `poisson` and `tweedie`
    objectives. When `groups` is passed to `fit`, whole groups are set aside, so near-duplicate
    objects of the same entity cannot fall on both sides.

The iteration with the lowest deviance so far is the best iteration. An
iteration becomes the new best only if it improves on the previous best by more than
[`early_stopping_min_delta`](../training-parameters/early-stopping.md#early_stopping_min_delta)
(relative to the best deviance), so noise-level improvements are ignored.

The training stops when the number of iterations since the best iteration exceeds the
patience:

$$
patience = \min\left(\max\left(\lceil r \cdot best\_iteration \rceil, 50\right), early\_stopping\_rounds\right)
$$

where $r$ is [`early_stopping_adaptive`](../training-parameters/early-stopping.md#early_stopping_adaptive)
(1.5 by default). With `early_stopping_adaptive=None` the patience is
[`early_stopping_rounds`](../training-parameters/early-stopping.md#early_stopping_rounds).
When the training stops, the trees built after the best iteration are discarded.

## With bagging {#bagging}

Every bag stops on its own and keeps its trees up to its own best iteration. Each bag sets aside
its own validation objects, unless `groups` is given: the groups are then set aside once, and
the bags share one validation dataset.

To see how a trained model stopped, see [Using early stopping](../features/early-stopping.md).
