# SampleConsensus

## Overview

SampleConsensus is the robust-estimation loop of sample consensus in pure NumPy, independent of any model. A model library supplies a `Solver` (how its data is laid out as rows, a minimal solver and a weighted solver) and a `ResidualCalculator` (how far a row lies from a model, and the degrees of freedom of that distance); SampleConsensus supplies batched hypothesis generation, verification, ranking, local optimisation and termination around them. Each stage is a part of `SACRunner` with interchangeable implementations:

| `SACRunner` field | Method enum | Implementations (default first) |
| ----------------- | ----------- | ------------------------------- |
| `evaluator` | `EvaluatorMethod` | `MagsacEvaluatorParameters` (MAGSAC++), `MsacEvaluatorParameters`, `RansacEvaluatorParameters`, `LmedsEvaluatorParameters`; no default |
| `sampler` | `SamplerMethod` | `UniformSampler`, `ProsacSampler` (ending at RANSAC's bound over every row, or at Chum and Matas's non-random pool) |
| `verifier` | `VerifierMethod` | `SprtVerifier` (Wald's SPRT with exact loss pruning), `ExhaustiveVerifier` |
| `local_optimizer` | `LocalOptimizerMethod` | `LoPlusLocalOptimizer` (LO+), `IterativeRefitLocalOptimizer` |
| `final_optimizer` | `LocalOptimizerMethod` | `IterativeRefitLocalOptimizer`, `LoPlusLocalOptimizer` |

Every setting except the model builds from a Hydra/OmegaConf section as a `SACRunnerConfig`, each stage written as its `method` and `parameters`; the package ships [YAML presets](src/sample_consensus/config/README.md) of every method at its defaults.

## Installation

Python 3.12 or newer.

```bash
pip install .
```

## Usage

Implement a model. `Solver` and `ResidualCalculator` must agree on the parameter layout; models travel as parameter arrays with a leading hypothesis axis. [`tests/line/solver.py`](tests/line/solver.py) and [`tests/line/residual_calculator.py`](tests/line/residual_calculator.py) are a complete implementation for line fitting.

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

    def solve_weighted(
        self, rows: Float64Array, weights: Float64Array, initial: Float64Array | None = None
    ) -> Float64Array | None: ...  # initial: current best model, to warm-start from

    def to_model(self, parameters: Float64Array) -> MyModel: ...


@dataclass(frozen=True)
class MyResidualCalculator(ResidualCalculator):
    @property
    def degrees_of_freedom(self) -> int: ...  # 1 for point-to-line or Sampson, 2 for reprojection

    def calculate(self, parameters: Float64Array, rows: Float64Array) -> Float64Array: ...  # (K, N)
```

Run it, here with the line model of the test suite, from the repository root:

```python
import numpy as np

from sample_consensus import (
    IterativeRefitLocalOptimizer,
    LoPlusLocalOptimizer,
    MagsacEvaluatorParameters,
    ProsacSampler,
    SACRunner,
    SprtVerifier,
    TerminationCriterion,
)
from tests.line.residual_calculator import LineResidualCalculator
from tests.line.scene import LineScene
from tests.line.solver import LineSolver

scene = LineScene.generate(count=20_000, outlier_ratio=0.9, noise=0.5, seed=0)
row_costs = np.random.default_rng(1).random(20_000) + np.logical_not(scene.is_inlier)

runner = SACRunner(
    solver=LineSolver(),
    residual_calculator=LineResidualCalculator(),
    evaluator=MagsacEvaluatorParameters(threshold=1.5),
    sampler=ProsacSampler(),
    verifier=SprtVerifier(),  # the default
    local_optimizer=LoPlusLocalOptimizer(),  # the default
    final_optimizer=IterativeRefitLocalOptimizer(iterations=20),
    termination=TerminationCriterion(confidence=0.999, max_iterations=20_000),
    seed=0,
)
result = runner.run(scene.points, ordering=np.argsort(row_costs))  # best-ranked rows first

print(result)  # ConsensusResult(model=ndarray, inliers=2194/20000, ratio=0.110, iterations=2928)
result.model  # the line, (a, b, c) with a unit normal
result.is_inlier  # (N,) bool, aligned with the input rows
result.residuals  # (N,) residuals in the data's units

runner.try_run(np.ones((50, 2)))  # None: every sample was degenerate; run() raises RuntimeError
```

Build the same settings from a config section instead, here with [DictConfigHandler](https://github.com/ry-yoshida-dev/DictConfigHandler):

```yaml
sample_consensus:
  evaluator:
    method: magsac_plus_plus
    parameters:
      threshold: 1.5
  sampler:
    method: prosac
  final_optimizer:
    method: iterative_refit
    parameters:
      iterations: 20
  termination:
    confidence: 0.999
    max_iterations: 20000
  seed: 0
```

```python
from dictconfig_handler import DictConfigHandler

from sample_consensus import SACRunnerConfig

config = DictConfigHandler(cfg).build_dataclass(SACRunnerConfig, "sample_consensus")
runner = config.build_runner(LineSolver(), LineResidualCalculator())
result = runner.run(scene.points, ordering=np.argsort(row_costs))
```
