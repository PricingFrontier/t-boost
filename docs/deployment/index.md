# Deployment

A deployed t-boost model is its rating tables: what you reviewed is exactly what runs.

- [Regular prediction](../features/prediction.md): apply a trained model to new data.
- [Saving and loading models](../features/saving-models.md): store a model as compact bytes or
  readable JSON, and load it back.

Before you save a model whose settings must be defended, call `check_bindings`
([TBoostRegressor](../python-reference/tboostregressor/check_bindings.md),
[TBoostClassifier](../python-reference/tboostclassifier/check_bindings.md)) to confirm that every
parameter you changed had an effect. To find categorical values the model never saw in training,
use `unseen_values`
([TBoostRegressor](../python-reference/tboostregressor/unseen_values.md),
[TBoostClassifier](../python-reference/tboostclassifier/unseen_values.md)).

## Python package {#python-package}

The methods used in this section are listed under [Python package](../python-reference/index.md).
