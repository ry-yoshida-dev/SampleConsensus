# lmeds

## Overview

Least median of squares: no threshold, the noise scale follows from the median residual.

## Components

| Component | Description |
| --------- | ----------- |
| [`evaluator_config.py`](./evaluator_config.py) | `LmedsEvaluatorConfig`, the configuration |
| [`model_evaluator.py`](./model_evaluator.py) | `LmedsEvaluator`, the bound evaluator with Rousseeuw's robust scale |
