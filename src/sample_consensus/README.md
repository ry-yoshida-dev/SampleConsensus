# sample_consensus

## Overview

The estimation loop and the small value types around it: `SACRunner`, its `ConsensusResult`, the `Solver` and `ResidualCalculator` interfaces it fits through, the `FittingProblem` that scores models for verification and local optimisation, and termination. Every public name is re-exported from the package root.

## Components

| Component | Description |
| --------- | ----------- |
| [`runner.py`](./runner.py) | `SACRunner`, the estimation loop |
| [`solver.py`](./solver.py) | `Solver`, the interface computing model parameters from rows |
| [`residual_calculator.py`](./residual_calculator.py) | `ResidualCalculator`, the interface measuring residuals and declaring their degrees of freedom |
| [`fitting_problem.py`](./fitting_problem.py) | `FittingProblem`, one run's rows with the parts that compute and score models |
| [`candidate.py`](./candidate.py) | `Candidate`, one scored hypothesis inside the loop |
| [`result.py`](./result.py) | `ConsensusResult`, the model, inlier mask and residuals |
| [`termination.py`](./termination.py) | `TerminationCriterion`, the confidence target, iteration cap and sample bounds |
| [`rejection_history.py`](./rejection_history.py) | `RejectionHistory`, how often verification may have discarded a good model |
| [`quality/`](./quality/README.md) | RANSAC, MSAC, LMedS and MAGSAC++ model evaluators |
| [`sampling/`](./sampling/README.md) | Uniform and PROSAC sampling, and the termination bounds they imply |
| [`verification/`](./verification/README.md) | Exhaustive and SPRT verification of hypotheses |
| [`local_optimization/`](./local_optimization/README.md) | LO+ and iterative re-fitting of the best model |
| [`special/`](./special/README.md) | Incomplete gamma functions, the chi distribution, the MAGSAC++ kernel and uniform-grid tables |
