# sample_consensus

## Overview

The package root holds the estimation loop and the small value types around it:
`SACRunner`, its `ConsensusResult`, the `TerminationCriterion` and
`RefinementParameters` it is configured with, the `Solver` and `ResidualCalculator`
interfaces it fits through, and the array aliases every signature is written in.

The package implements no model. A model library implements `Solver[DataT, ModelT]` —
minimal solver, weighted solver — and `ResidualCalculator`, and the runner works with
any pair that agrees on the parameter layout. Everything else the loop delegates lives
in a subpackage, one per question a SAC variant answers:

| Question | Where | Abstraction |
| -------- | ----- | ----------- |
| How are model parameters computed from rows? | Supplied by the caller | `Solver[DataT, ModelT]` |
| How far is a row from a model? | Supplied by the caller | `ResidualCalculator` |
| How do residuals rank models and classify rows? | `quality` | `EvaluatorConfig` → `ModelEvaluator` |
| Which rows form each minimal sample, and when has enough been sampled? | `sampling` | `Sampler` → `SampleStream` |

`special` holds the two special functions MAGSAC++ needs and NumPy lacks. It is a
subpackage of its own because it names a subject rather than a rank, and nothing in it
knows about model fitting.

```text
special ──┬── quality ──┐
          └── sampling ─┼── runner
solver ─────────────────┤
residual_calculator ────┘
```

The subpackages do not import one another, except that `quality` and `sampling` use
`special`. A new evaluator touches `quality` only, and a new model touches this
package not at all.

### One batch, one stacked operation

The loop never handles a hypothesis on its own. A batch of `batch_size` samples is
screened, solved and scored as arrays with a leading hypothesis axis, so a solver
that solves its samples with stacked array operations pays Python's call overhead once
per batch, not once per sample, and residuals are one `(K, N)` evaluation.
Only the winner is converted to its model type, by `Solver.to_model`. Residual blocks
are chunked so that a batch holds at most about four million residuals, whatever the
number of rows.

### Refinement

Whenever the best hypothesis changes it is re-fitted to all rows with the evaluator's
weights, and the re-fit is kept only if the loss does not increase (LO-RANSAC). The
winner is re-fitted again after sampling ends. For MAGSAC++ the weights are the
sigma-consensus++ weights, so local optimisation and the final polish are exactly the
iteratively reweighted least squares the MAGSAC++ paper describes.

## Components

| Component | Description |
| --------- | ----------- |
| [`runner.py`](./runner.py) | `SACRunner`, the estimation loop |
| [`solver.py`](./solver.py) | `Solver`, the interface computing model parameters from rows |
| [`residual_calculator.py`](./residual_calculator.py) | `ResidualCalculator`, the interface measuring residuals of rows against models |
| [`result.py`](./result.py) | `ConsensusResult`, the model, inlier mask and residuals |
| [`termination.py`](./termination.py) | `TerminationCriterion`, the confidence target and iteration cap |
| [`refinement.py`](./refinement.py) | `RefinementParameters`, local optimisation and final re-fit budgets |
| [`candidate.py`](./candidate.py) | `Candidate`, one evaluated hypothesis inside the loop |
| [`type_alias.py`](./type_alias.py) | Precisely typed array aliases used throughout the package |
| [`quality/`](./quality/README.md) | RANSAC, MSAC, LMedS and MAGSAC++ model evaluators |
| [`sampling/`](./sampling/README.md) | Uniform and PROSAC sampling, and the termination bounds they imply |
| [`special/`](./special/README.md) | Incomplete gamma functions and the chi distribution |

Every public name is re-exported from the package root, so `from sample_consensus
import SACRunner` is the intended import style.

## Examples

### Assembling a runner

```python
from sample_consensus import (
    MagsacEvaluatorConfig,
    RefinementParameters,
    SACRunner,
    TerminationCriterion,
)

runner = SACRunner(
    solver=solver,
    residual_calculator=residual_calculator,
    evaluator_config=MagsacEvaluatorConfig(threshold=3.0),
    termination=TerminationCriterion(confidence=0.999, max_iterations=5000),
    refinement=RefinementParameters(local_iterations=5, final_iterations=20),
    seed=0,
)
result = runner.run(data)
print(result)
```

`solver` and `residual_calculator` are implementations for one model, and `data` is in
the solver's own type. A runner is immutable and holds no per-run state, so one
instance can be reused across calls and threads. With a fixed `seed` every call on the
same data returns the same result.
