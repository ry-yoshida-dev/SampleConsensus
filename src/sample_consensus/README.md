# sample_consensus

## Overview

Robust model fitting by sample consensus, independent of any model. Every public name is re-exported from the package root.

## Components

| Component | Description |
| --------- | ----------- |
| [`estimation/`](./estimation/README.md) | `SACRunner`, the estimation loop, its `SACRunnerConfig` and its `ConsensusResult` |
| [`fitting/`](./fitting/README.md) | `Solver` and `ResidualCalculator`, the interfaces a model implements, and the `FittingProblem` the stages share |
| [`stages/`](./stages/README.md) | The interchangeable stages of the loop: evaluation, sampling, verification, local optimisation and termination |
| [`special/`](./special/README.md) | Special functions implemented without SciPy |
| [`config/`](./config/README.md) | YAML presets of every stage method and of the whole runner, at their defaults |
| [`py.typed`](./py.typed) | Marks the package as typed |
