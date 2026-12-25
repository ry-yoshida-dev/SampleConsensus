# quality

## Overview

Model evaluators: how the residuals of a model turn into the loss it is ranked by, the inlier mask it is reported with, and the weights it is re-fitted with. An `EvaluatorConfig` is solver-independent configuration; `bind` builds the `ModelEvaluator` the loop calls.

## Components

| Component | Description |
| --------- | ----------- |
| [`evaluator_config.py`](./evaluator_config.py) | `EvaluatorConfig`, the solver-independent configuration interface |
| [`model_evaluator.py`](./model_evaluator.py) | `ModelEvaluator`, the bound interface the estimation loop calls |
| [`threshold_evaluator.py`](./threshold_evaluator.py) | `ThresholdEvaluator`, the evaluators with a fixed threshold and a per-row loss, which sequential verification needs |
| [`evaluator_configs/`](./evaluator_configs/README.md) | The `EvaluatorConfig` of each rule: RANSAC, MSAC, LMedS and MAGSAC++ |
| [`threshold_evaluators/`](./threshold_evaluators/README.md) | The bound `ThresholdEvaluator` of RANSAC, MSAC and MAGSAC++ |
| [`lmeds_evaluator.py`](./lmeds_evaluator.py) | `LmedsEvaluator`, the bound form of LMedS with Rousseeuw's robust scale |
| [`method.py`](./method.py) | `ConsensusEvaluator`, the choice of rule, which builds its default `EvaluatorConfig` |
| [`threshold.py`](./threshold.py) | `Threshold`, validation shared by the threshold-based rules |

## Examples

```python
from sample_consensus import LmedsEvaluatorConfig, MagsacEvaluatorConfig, MsacEvaluatorConfig

MsacEvaluatorConfig(threshold=3.0)
MagsacEvaluatorConfig(threshold=3.0)
MagsacEvaluatorConfig(threshold=3.0, marginalization_factor=4.0)
LmedsEvaluatorConfig()
```
