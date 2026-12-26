# stages

## Overview

The stages of the estimation loop, each with interchangeable implementations.

## Components

| Component | Description |
| --------- | ----------- |
| [`evaluation/`](./evaluation/README.md) | How residuals rank models and classify rows: RANSAC, MSAC, LMedS and MAGSAC++ |
| [`sampling/`](./sampling/README.md) | Which rows form each minimal sample, and when enough were drawn: uniform and PROSAC |
| [`verification/`](./verification/README.md) | How hypotheses are checked against the rows: exhaustive and SPRT |
| [`local_optimization/`](./local_optimization/README.md) | How the best model is polished: LO+ and iterative re-fitting |
| [`termination/`](./termination/README.md) | The confidence target, the iteration cap and the sample bounds |
| [`method_config.py`](./method_config.py) | `MethodConfig`, the base of each stage's method and parameters as a config section writes them |
