# samplers

## Overview

Concrete `Sampler` implementations. Each one holds configuration only and starts the
matching stream from [`../streams/`](../streams/README.md).

## Components

| Component | Description |
| --------- | ----------- |
| [`uniform.py`](./uniform.py) | `UniformSampler`, classic RANSAC sampling |
| [`prosac.py`](./prosac.py) | `ProsacSampler`, progressive sampling by rank |
