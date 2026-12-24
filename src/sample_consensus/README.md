# sample_consensus

## Overview

The estimation loop and the small value types around it: `SACRunner`, its `ConsensusResult`, its configuration, the `Solver` and `ResidualCalculator` interfaces it fits through, and the array aliases every signature is written in. Every public name is re-exported from the package root.

## Components

| Component | Description |
| --------- | ----------- |
| [`runner.py`](./runner.py) | `SACRunner`, the estimation loop |
| [`solver.py`](./solver.py) | `Solver`, the interface computing model parameters from rows |
| [`residual_calculator.py`](./residual_calculator.py) | `ResidualCalculator`, the interface measuring residuals and declaring their degrees of freedom |
| [`result.py`](./result.py) | `ConsensusResult`, the model, inlier mask and residuals |
| [`termination.py`](./termination.py) | `TerminationCriterion`, the confidence target, iteration cap and sample bounds |
| [`rejection_history.py`](./rejection_history.py) | `RejectionHistory`, how often verification may have discarded a good model |
| [`refinement.py`](./refinement.py) | `RefinementParameters`, local optimisation and final re-fit budgets |
| [`candidate.py`](./candidate.py) | `Candidate`, one evaluated hypothesis inside the loop |
| [`quality/`](./quality/README.md) | RANSAC, MSAC, LMedS and MAGSAC++ model evaluators |
| [`sampling/`](./sampling/README.md) | Uniform and PROSAC sampling, and the termination bounds they imply |
| [`special/`](./special/README.md) | Incomplete gamma functions, the chi distribution and uniform-grid tables |
