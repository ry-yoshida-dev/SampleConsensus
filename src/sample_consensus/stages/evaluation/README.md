# evaluation

## Overview

How the residuals of a model turn into the loss it is ranked by, the inlier mask it is reported with, and the weights it is re-fitted with. An `EvaluatorParameters` is solver-independent configuration; `bind` builds the `ModelEvaluator` the loop calls.

An `EvaluatorMethodConfig` builds the parameters of a method from a config section such as `{method: msac, parameters: {threshold: 3.0}}`.

## Components

| Component | Description |
| --------- | ----------- |
| [`evaluator_parameters.py`](./evaluator_parameters.py) | `EvaluatorParameters`, the solver-independent configuration interface, registered per method |
| [`model_evaluator.py`](./model_evaluator.py) | `ModelEvaluator`, the bound interface the estimation loop calls |
| [`threshold_evaluator.py`](./threshold_evaluator.py) | `ThresholdEvaluator`, the evaluators with a fixed threshold and a per-row loss, which sequential verification needs |
| [`method.py`](./method.py) | `EvaluatorMethod`, the choice of rule |
| [`method_config.py`](./method_config.py) | `EvaluatorMethodConfig`, a rule and its parameters as a config section writes them |
| [`threshold_validator.py`](./threshold_validator.py) | `ThresholdValidator`, validation shared by the threshold-based rules |
| [`methods/`](./methods/README.md) | RANSAC, MSAC, LMedS and MAGSAC++ |
