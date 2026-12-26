# magsac

## Overview

MAGSAC++: the loss marginalised over every noise scale up to a multiple of the threshold, with sigma-consensus++ weights for re-fitting.

## Components

| Component | Description |
| --------- | ----------- |
| [`evaluator_parameters.py`](./evaluator_parameters.py) | `MagsacEvaluatorParameters`, the configuration |
| [`threshold_evaluator.py`](./threshold_evaluator.py) | `MagsacEvaluator`, the bound evaluator, rescaled from the shared kernel |
| [`kernel.py`](./kernel.py) | `MagsacKernel`, the loss and weight on the normalised residual, tabulated once per degree of freedom |
