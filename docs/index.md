# t-boost

t-boost is a machine learning algorithm that uses gradient boosting on oblivious decision
trees. Its fitted model is *exactly* a set of rating tables: a Tabulating Boosting Machine
(TBM). It is available as an open source library.

Gradient-boosted trees are usually more accurate than a GLM, but they are hard to read, review
or deploy in systems built around rating tables. t-boost aims to get boosting-level accuracy in
a model that *is* a set of main-effect and interaction tables, with no approximation and no
surrogate model. It has a Rust core with Python bindings, takes polars DataFrames directly and
is deterministic.

```python
from t_boost import TBoostRegressor

model = TBoostRegressor(objective="poisson")
model.fit(train_data, "ClaimCount", exposure="Exposure")
tables = model.tables(train_data)   # the model, as rating tables
```

<div class="grid cards" markdown>

-   :material-download: **[Installation and quick start](installation/index.md)**

    ---

    Install the package, check that it works and train a first model.

    - [Install from PyPI](installation/pip-install.md)
    - [Quick start](quickstart.md)

-   :material-school: **[Model architectures](model-architectures/index.md)**

    ---

    Set up and train a model, and tune it.

    - [Training](features/training.md)
    - [Objectives and metrics](objectives/index.md)
    - [Parameter tuning](parameter-tuning.md)

-   :material-table: **[Model evaluation](model-evaluation/index.md)**

    ---

    Measure the fit and read the rating tables, contributions and reports.

    - [Rating tables](model-analysis/rating-tables.md)
    - [Model report](model-analysis/model-report.md)

-   :material-play-circle: **[Deployment](deployment/index.md)**

    ---

    Apply a model to new data, and save and load it.

    - [Regular prediction](features/prediction.md)
    - [Saving and loading models](features/saving-models.md)

-   :material-book-open-variant: **[Algorithm details](algorithm/index.md)**

    ---

    The theory: how the trees are grown and turned into rating tables.

-   :material-language-python: **[Python package](python-reference/index.md)**

    ---

    Every class, method, function and parameter, in the same four sections.

</div>

## How it works {#how-it-works}

- **Constrained trees.** Each tree is symmetric (oblivious): every level applies one shared
  `(feature, threshold)` split. Each tree may use only a few distinct features, so the whole
  ensemble has a fixed maximum interaction order.
- **Exact decomposition.** Because of that structure, the trained ensemble can be rewritten as
  a functional-ANOVA (fANOVA) decomposition: one table per main effect and per interaction. The
  tables reproduce the model's predictions exactly, to floating-point tolerance.
- **Purification.** The tables are centred on the training data (exposure-weighted when an
  exposure is given), so each main effect carries as much of the signal as it can.
- **The tables are the model.** A saved model is stored as its rating tables, so what you
  review is exactly what gets deployed.

See [How training is performed](algorithm/index.md#how-training-is-performed) and
[Decomposing the trees into rating tables](algorithm/decomposition.md) for details.

To report a problem or contribute, see [Development and contributions](development.md).
