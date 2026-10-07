# quality

## Overview

Model evaluators: how the residuals of a model turn into the loss it is ranked by, the
inlier mask it is reported with, and the weights it is re-fitted with.

An `EvaluatorConfig` is configuration, independent of any solver. `bind` builds the
`ModelEvaluator` the loop calls from the solver's sample size and row dimension, so
that work depending on them — MAGSAC++'s lookup tables — is done once per runner, not
once per call.

| Configuration | Loss | Inliers | Re-fit weights |
| ------------- | ---- | ------- | -------------- |
| `RansacEvaluatorConfig` | Outlier count | `r <= threshold` | Inliers, unit weight |
| `MsacEvaluatorConfig` | `sum(min(r^2, t^2)) / t^2` | `r <= threshold` | Inliers, unit weight |
| `LmedsEvaluatorConfig` | Median of `r^2` | Within 2.5 robust standard deviations | Inliers, unit weight |
| `MagsacEvaluatorConfig` | Marginalised over noise scales up to `factor * threshold` | `r <= threshold` | sigma-consensus++ |

RANSAC, MSAC and MAGSAC++ all scale their loss so that one outlier costs one, which
makes `ConsensusResult.loss` an effective outlier count under any of them.

### MAGSAC++ without SciPy

The MAGSAC++ loss and weights are incomplete gamma functions of the residual. The
`special` subpackage evaluates those, and `MagsacEvaluator` tabulates both functions once
on a grid of residuals and interpolates, which keeps the per-batch cost close to MSAC's.
The tables agree with the exact functions to `1e-6`, and the tests check that the loss is
the M-estimator its weights minimise, `rho'(r) ∝ r w(r)`.

## Components

| Component | Description |
| --------- | ----------- |
| [`evaluator_config.py`](./evaluator_config.py) | `EvaluatorConfig`, the solver-independent configuration interface |
| [`model_evaluator.py`](./model_evaluator.py) | `ModelEvaluator`, the bound interface the estimation loop calls |
| [`ransac.py`](./ransac.py) | `RansacEvaluatorConfig`, inlier counting |
| [`ransac_evaluator.py`](./ransac_evaluator.py) | `RansacEvaluator`, its bound form |
| [`msac.py`](./msac.py) | `MsacEvaluatorConfig`, the truncated quadratic loss |
| [`msac_evaluator.py`](./msac_evaluator.py) | `MsacEvaluator`, its bound form |
| [`lmeds.py`](./lmeds.py) | `LmedsEvaluatorConfig`, least median of squares |
| [`lmeds_evaluator.py`](./lmeds_evaluator.py) | `LmedsEvaluator`, its bound form with Rousseeuw's robust scale |
| [`magsac.py`](./magsac.py) | `MagsacEvaluatorConfig`, MAGSAC++ |
| [`magsac_evaluator.py`](./magsac_evaluator.py) | `MagsacEvaluator`, the marginalised loss and weights and their tables |
| [`threshold.py`](./threshold.py) | `Threshold`, validation shared by the threshold-based rules |

## Examples

### Choosing an evaluator

```python
from sample_consensus import LmedsEvaluatorConfig, MagsacEvaluatorConfig, MsacEvaluatorConfig

MsacEvaluatorConfig(threshold=3.0)
MagsacEvaluatorConfig(threshold=3.0)
MagsacEvaluatorConfig(threshold=3.0, marginalization_factor=4.0)
LmedsEvaluatorConfig()
```

`MagsacEvaluatorConfig` is the robust default when the noise level is uncertain. `MsacEvaluatorConfig`
is faster when the threshold is known to fit the noise. `LmedsEvaluatorConfig` needs no
threshold but fails beyond 50 % outliers.
