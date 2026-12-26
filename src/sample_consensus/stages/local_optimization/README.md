# local_optimization

## Overview

How a model is improved by fitting it to more than a minimal sample, both whenever sampling finds a new best model and once more for the winner.

## Components

| Component | Description |
| --------- | ----------- |
| [`local_optimizer.py`](./local_optimizer.py) | `LocalOptimizer`, the strategy interface |
| [`method.py`](./method.py) | `LocalOptimizerMethod`, the choice of local optimizer |
| [`method_config.py`](./method_config.py) | `LocalOptimizerMethodConfig`, a local optimizer and its parameters as a config section writes them |
| [`local_optimizers/`](./local_optimizers/README.md) | LO+ and iterative re-fitting |
