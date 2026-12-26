# streams

## Overview

Concrete `SampleStream` implementations: the per-run state that draws sample batches
and decides when enough have been drawn.

## Components

| Component | Description |
| --------- | ----------- |
| [`uniform.py`](./uniform.py) | `UniformStream`, uniform draws with the standard termination bound |
| [`prosac.py`](./prosac.py) | `ProsacStream`, the growing pool and its termination, over every row or at a fixed pool `n*` |
