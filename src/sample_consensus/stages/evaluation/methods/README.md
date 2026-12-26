# methods

## Overview

One package per ranking rule, holding its configuration and its bound evaluator.

## Components

| Component | Description |
| --------- | ----------- |
| [`ransac/`](./ransac/README.md) | Inlier counting |
| [`msac/`](./msac/README.md) | The truncated quadratic loss |
| [`lmeds/`](./lmeds/README.md) | Least median of squares |
| [`magsac/`](./magsac/README.md) | MAGSAC++, the loss marginalised over noise scales |
