# estimation

## Overview

The estimation loop that assembles the stages around a model's solver and residual calculator.

## Components

| Component | Description |
| --------- | ----------- |
| [`runner.py`](./runner.py) | `SACRunner`, the estimation loop |
| [`config.py`](./config.py) | `SACRunnerConfig`, the runner's settings as a config section builds them |
| [`result.py`](./result.py) | `ConsensusResult`, the model, inlier mask and residuals |
