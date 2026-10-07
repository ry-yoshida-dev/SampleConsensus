# SampleConsensus

## Overview

SampleConsensus is the robust-estimation loop of sample consensus — RANSAC, MSAC, LMedS
and MAGSAC++, with uniform or PROSAC sampling — in pure NumPy, independent of any model.

It implements no model. A model library supplies a `Solver` — how to lay its data out
as rows, a minimal solver and a weighted solver — and a `ResidualCalculator` that
measures how far a row lies from a model. SampleConsensus supplies everything around
them:

- **Composable.** A `SACRunner` is a `Solver` (how models are computed), a
  `ResidualCalculator` (how far a row is from a model), an `EvaluatorConfig` (how
  models are ranked), a `Sampler` (how samples are drawn), and termination and
  refinement settings. MAGSAC++ with PROSAC is one constructor call, for any model.
- **Vectorised.** Hypotheses are generated in batches with a leading hypothesis axis,
  so a solver that solves samples with stacked array operations pays Python's call
  overhead once per batch, not once per sample.
- **Faithful.** MAGSAC++'s loss and its sigma-consensus++ weights are derived from the
  incomplete gamma functions, implemented here without SciPy, and the tests check that
  the loss is the M-estimator its weights minimise. PROSAC uses the paper's maximality
  and non-randomness termination, without which it samples as long as RANSAC.
- **Typed.** The package and its tests pass `mypy --strict`, and the package passes
  basedpyright, with no suppressions, casts or `Any`. Configurations and results are
  frozen dataclasses.
- **NumPy only.** No SciPy, no vision library.

| Part | Implementations |
| ---- | --------------- |
| `EvaluatorConfig` | `RansacEvaluatorConfig`, `MsacEvaluatorConfig`, `LmedsEvaluatorConfig`, `MagsacEvaluatorConfig` |
| `Sampler` | `UniformSampler`, `ProsacSampler` |

For package-level detail see [`src/sample_consensus/README.md`](src/sample_consensus/README.md).

## Installation

Python 3.12 or newer.

```bash
pip install .
```

For development, including pytest, mypy, ruff and basedpyright:

```bash
pip install -e ".[dev]"
```

The only runtime dependency is `numpy`.

## Examples

### Implement a model

A `Solver[DataT, ModelT]` computes model parameters and a `ResidualCalculator` measures
residuals against them; both must agree on the parameter layout. Models travel as
parameter arrays with a leading hypothesis axis; only the winner becomes a `ModelT`.

```python
from dataclasses import dataclass

from sample_consensus import BoolArray, Float64Array, ResidualCalculator, Solver


@dataclass(frozen=True)
class MySolver(Solver[MyData, MyModel]):
    @property
    def sample_size(self) -> int: ...  # rows in a minimal sample

    @property
    def data_dimension(self) -> int: ...  # columns in one row

    def to_rows(self, data: MyData) -> Float64Array: ...  # (N, D)

    def screen_samples(self, samples: Float64Array) -> BoolArray: ...  # optional, (B,)

    def solve_minimal(self, samples: Float64Array) -> Float64Array: ...  # (B, m, D) -> (K, ...)

    def solve_weighted(self, rows: Float64Array, weights: Float64Array) -> Float64Array | None: ...

    def to_model(self, parameters: Float64Array) -> MyModel: ...


@dataclass(frozen=True)
class MyResidualCalculator(ResidualCalculator):
    def calculate(self, parameters: Float64Array, rows: Float64Array) -> Float64Array: ...  # (K, N)
```

[`tests/line_solver.py`](tests/line_solver.py) and
[`tests/line_residual_calculator.py`](tests/line_residual_calculator.py) are a complete
implementation for line fitting.

### Run it

```python
import numpy as np

from sample_consensus import (
    MagsacEvaluatorConfig,
    ProsacSampler,
    RefinementParameters,
    SACRunner,
    TerminationCriterion,
)

runner = SACRunner(
    solver=MySolver(),
    residual_calculator=MyResidualCalculator(),
    evaluator_config=MagsacEvaluatorConfig(threshold=1.0),
    sampler=ProsacSampler(ordering=np.argsort(row_costs)),
    termination=TerminationCriterion(confidence=0.999, max_iterations=20_000),
    refinement=RefinementParameters(local_iterations=10, final_iterations=20),
    seed=0,
)
result = runner.run(data)

print(result)
result.model  # MyModel
result.is_inlier  # (N,) bool, aligned with the input rows
result.residuals  # (N,) residuals in the data's units
```

`ordering` ranks the rows best first. The data is not re-sorted, so the inlier mask
needs no un-permuting.

### Failure is an error

Too few rows raises `ValueError`; a run in which every sample was screened out or
failed to solve raises `RuntimeError`. Neither returns an unfiltered result that
downstream code cannot tell from a successful one.

## Development

```bash
pytest
mypy --strict src/sample_consensus
mypy --strict tests
basedpyright
ruff check src tests
ruff format src tests
```
