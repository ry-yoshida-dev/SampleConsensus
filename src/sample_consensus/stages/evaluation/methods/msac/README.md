# msac

## Overview

M-estimator sample consensus: inliers cost their squared residual and outliers a constant.

## Components

| Component | Description |
| --------- | ----------- |
| [`evaluator_parameters.py`](./evaluator_parameters.py) | `MsacEvaluatorParameters`, the configuration |
| [`threshold_evaluator.py`](./threshold_evaluator.py) | `MsacEvaluator`, the bound evaluator |
