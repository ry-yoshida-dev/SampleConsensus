# tests

## Overview

Pytest suite. The package implements no model, so the suite brings its own line model and a scene generator with known inliers.

## Components

| Component | Description |
| --------- | ----------- |
| [`conftest.py`](./conftest.py) | Line scenes with moderate and heavy clutter |
| [`line/`](./line/README.md) | The line model and scene generator the tests fit |
| [`test_special.py`](./test_special.py) | Incomplete gamma functions, the chi distribution and uniform-grid tables |
| [`test_sampling.py`](./test_sampling.py) | Uniform and PROSAC sampling, PROSAC's pool fixing and termination |
| [`test_termination.py`](./test_termination.py) | Sample bounds with and without a sequential test's rejection history |
| [`test_evaluation.py`](./test_evaluation.py) | RANSAC, MSAC, LMedS and MAGSAC++ losses, masks and weights |
| [`test_verification.py`](./test_verification.py) | Exhaustive and SPRT verification and the SPRT design |
| [`test_local_optimization.py`](./test_local_optimization.py) | LO+ and iterative re-fitting |
| [`test_config_presets.py`](./test_config_presets.py) | Every YAML preset builds and holds the defaults; method configs and their registration |
| [`test_runner.py`](./test_runner.py) | End-to-end fitting, reproducibility, batching, termination, refinement, errors and non-raising runs |
