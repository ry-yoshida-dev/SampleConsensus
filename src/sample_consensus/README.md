# sample_consensus

## Overview

The estimation loop and the small value types around it: `SACRunner`, its `ConsensusResult`, its configuration, the `Solver` and `ResidualCalculator` interfaces it fits through, and the array aliases every signature is written in. Every public name is re-exported from the package root.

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
