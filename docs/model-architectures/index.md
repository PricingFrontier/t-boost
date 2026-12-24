# Model architectures

This section covers how a t-boost model is set up and trained: the objective it minimizes, the
data it learns from and the settings that shape its rating tables.

- [Training](../features/training.md): fit a model and choose its parameters.
- [Objectives and metrics](../objectives/index.md): the supported objectives, from regression to
  multiclassification, and the deviance each one minimizes.
- [Exposure and offsets](../features/exposure.md): model rates per unit of exposure, or on top of
  a fixed offset.
- [Categorical features](../features/categorical-features.md): pass categorical columns as they
  are.
- [Panel data](../features/panel-data.md): keep the objects of one entity together.
- [Early stopping](../features/early-stopping.md): stop adding trees when the validation deviance
  stops improving.
- [Parameter tuning](../parameter-tuning.md): what to check, and what to change, when the
  defaults are not enough.

## Python package {#python-package}

The classes and methods used in this section are listed under
[Python package](../python-reference/index.md).

## How it works {#how-it-works}

The theory behind training is in [Algorithm details](../algorithm/index.md).
