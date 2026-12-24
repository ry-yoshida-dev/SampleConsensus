# SampleConsensus

## Overview

SampleConsensus is the robust-estimation loop of sample consensus in pure NumPy, independent of any model. A model library supplies a `Solver` (how its data is laid out as rows, a minimal solver and a weighted solver) and a `ResidualCalculator` (how far a row lies from a model, and the degrees of freedom of that distance); SampleConsensus supplies batched hypothesis generation, ranking, termination and refinement around them.

| Part | Implementations |
| ---- | --------------- |
| `EvaluatorConfig` | `RansacEvaluatorConfig`, `MsacEvaluatorConfig`, `LmedsEvaluatorConfig`, `MagsacEvaluatorConfig` |
| `Sampler` | `UniformSampler`, `ProsacSampler` |

## Installation

Python 3.12 or newer.

```bash
pip install .
```

## Usage

Implement a model. `Solver` and `ResidualCalculator` must agree on the parameter layout; models travel as parameter arrays with a leading hypothesis axis. [`tests/line_solver.py`](tests/line_solver.py) and [`tests/line_residual_calculator.py`](tests/line_residual_calculator.py) are a complete implementation for line fitting.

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
    @property
    def degrees_of_freedom(self) -> int: ...  # 1 for point-to-line or Sampson, 2 for reprojection

    def calculate(self, parameters: Float64Array, rows: Float64Array) -> Float64Array: ...  # (K, N)
```

Run it:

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

result.model  # MyModel
result.is_inlier  # (N,) bool, aligned with the input rows
result.residuals  # (N,) residuals in the data's units
```
