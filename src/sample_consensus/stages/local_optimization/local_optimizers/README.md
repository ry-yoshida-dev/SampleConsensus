# local_optimizers

## Overview

Concrete `LocalOptimizer` implementations.

## Components

| Component | Description |
| --------- | ----------- |
| [`lo_plus.py`](./lo_plus.py) | `LoPlusLocalOptimizer`, inner RANSAC on non-minimal samples and iterative least squares with a shrinking threshold |
| [`iterative_refit.py`](./iterative_refit.py) | `IterativeRefitLocalOptimizer`, re-fitting to the evaluator's weights while the loss decreases |
