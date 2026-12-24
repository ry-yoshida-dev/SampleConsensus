# local_optimization

## Overview

How a model is improved by fitting it to more than a minimal sample, both whenever sampling finds a new best model and once more for the winner.

## Components

| Component | Description |
| --------- | ----------- |
| [`local_optimizer.py`](./local_optimizer.py) | `LocalOptimizer`, the strategy interface |
| [`local_optimizers/`](./local_optimizers/README.md) | Concrete `LocalOptimizer` implementations |
