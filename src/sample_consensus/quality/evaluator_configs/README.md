# evaluator_configs

## Overview

Solver-independent configurations of each ranking rule. `bind` turns one into the `ModelEvaluator` the estimation loop calls.

## Components

| Component | Description |
| --------- | ----------- |
| [`ransac.py`](./ransac.py) | `RansacEvaluatorConfig`, inlier counting |
| [`msac.py`](./msac.py) | `MsacEvaluatorConfig`, the truncated quadratic loss |
| [`lmeds.py`](./lmeds.py) | `LmedsEvaluatorConfig`, least median of squares |
| [`magsac.py`](./magsac.py) | `MagsacEvaluatorConfig`, MAGSAC++ |
