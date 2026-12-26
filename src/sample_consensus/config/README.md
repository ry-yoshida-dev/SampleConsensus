# config

## Overview

YAML presets holding every parameter at its default, one folder per stage in [stages/](../stages/README.md). Each stage preset names the method and its parameters and builds the stage's `MethodConfig` (`EvaluatorMethodConfig`, `SamplerMethodConfig`, `VerifierMethodConfig`, `LocalOptimizerMethodConfig`); `runner.yaml` builds a whole `SACRunnerConfig`. A threshold has no default, so the evaluator presets hold an example. Copy a preset into an application config to change it.

## Components

| Component | Presets |
| --------- | ------- |
| [`runner.yaml`](./runner.yaml) | `SACRunnerConfig`, every stage at its default |
| [`evaluation/`](./evaluation) | `magsac`, `msac`, `ransac`, `lmeds` |
| [`sampling/`](./sampling) | `uniform`, `prosac` |
| [`verification/`](./verification) | `sprt`, `exhaustive` |
| [`local_optimization/`](./local_optimization) | `lo_plus`, `iterative_refit` |

## Examples

```yaml
sample_consensus:
  evaluator:
    method: magsac_plus_plus
    parameters:
      threshold: 1.5
  sampler:
    method: prosac
  termination:
    confidence: 0.999
    max_iterations: 20000
  seed: 0
```

```python
from dictconfig_handler import DictConfigHandler

from sample_consensus import SACRunnerConfig

config = DictConfigHandler(cfg).build_dataclass(SACRunnerConfig, "sample_consensus")
runner = config.build_runner(solver, residual_calculator)
```
