# uniform

## Overview

Classic RANSAC sampling: every subset of rows is equally likely.

## Components

| Component | Description |
| --------- | ----------- |
| [`sampler.py`](./sampler.py) | `UniformSampler`, the configuration |
| [`sample_stream.py`](./sample_stream.py) | `UniformStream`, uniform draws with the standard termination bound |
