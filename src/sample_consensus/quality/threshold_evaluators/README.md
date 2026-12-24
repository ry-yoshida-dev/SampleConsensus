# threshold_evaluators

## Overview

Bound evaluators with a fixed threshold and a non-negative per-row loss, which sequential verification can stop early.

## Components

| Component | Description |
| --------- | ----------- |
| [`ransac.py`](./ransac.py) | `RansacEvaluator`, inlier counting |
| [`msac.py`](./msac.py) | `MsacEvaluator`, the truncated quadratic loss |
| [`magsac.py`](./magsac.py) | `MagsacEvaluator`, the marginalised loss and weights, rescaled from the shared kernel |
