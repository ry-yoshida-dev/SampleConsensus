# fitting

## Overview

What a model library supplies, and the per-run problem the stages compute and score models through.

## Components

| Component | Description |
| --------- | ----------- |
| [`solver.py`](./solver.py) | `Solver`, the interface computing model parameters from rows |
| [`residual_calculator.py`](./residual_calculator.py) | `ResidualCalculator`, the interface measuring residuals and declaring their degrees of freedom |
| [`problem.py`](./problem.py) | `FittingProblem`, one run's rows with the parts that compute and score models |
| [`candidate.py`](./candidate.py) | `Candidate`, one scored hypothesis |
