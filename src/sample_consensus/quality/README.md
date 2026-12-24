# quality

## Overview

Model evaluators: how the residuals of a model turn into the loss it is ranked by, the inlier mask it is reported with, and the weights it is re-fitted with. An `EvaluatorConfig` is solver-independent configuration; `bind` builds the `ModelEvaluator` the loop calls.

## Components

| Component | Description |
| --------- | ----------- |
| [`evaluator_config.py`](./evaluator_config.py) | `EvaluatorConfig`, the solver-independent configuration interface |
| [`model_evaluator.py`](./model_evaluator.py) | `ModelEvaluator`, the bound interface the estimation loop calls |
| [`threshold_evaluator.py`](./threshold_evaluator.py) | `ThresholdEvaluator`, the evaluators with a fixed threshold and a per-row loss, which sequential verification needs |
| [`ransac.py`](./ransac.py) | `RansacEvaluatorConfig`, inlier counting |
| [`ransac_evaluator.py`](./ransac_evaluator.py) | `RansacEvaluator`, its bound form |
| [`msac.py`](./msac.py) | `MsacEvaluatorConfig`, the truncated quadratic loss |
| [`msac_evaluator.py`](./msac_evaluator.py) | `MsacEvaluator`, its bound form |
| [`lmeds.py`](./lmeds.py) | `LmedsEvaluatorConfig`, least median of squares |
| [`lmeds_evaluator.py`](./lmeds_evaluator.py) | `LmedsEvaluator`, its bound form with Rousseeuw's robust scale |
| [`magsac.py`](./magsac.py) | `MagsacEvaluatorConfig`, MAGSAC++ |
| [`magsac_evaluator.py`](./magsac_evaluator.py) | `MagsacEvaluator`, the marginalised loss and weights, tabulated |
| [`threshold.py`](./threshold.py) | `Threshold`, validation shared by the threshold-based rules |

## Examples

```python
from sample_consensus import LmedsEvaluatorConfig, MagsacEvaluatorConfig, MsacEvaluatorConfig

MsacEvaluatorConfig(threshold=3.0)
MagsacEvaluatorConfig(threshold=3.0)
MagsacEvaluatorConfig(threshold=3.0, marginalization_factor=4.0)
LmedsEvaluatorConfig()
```
