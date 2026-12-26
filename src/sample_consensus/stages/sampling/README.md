# sampling

## Overview

Which rows form each minimal sample, and, because it depends on how samples were drawn, when enough have been drawn. A `Sampler` is configuration; `start` returns a `SampleStream` holding the state of one run.

## Components

| Component | Description |
| --------- | ----------- |
| [`sampler.py`](./sampler.py) | `Sampler`, the configuration interface |
| [`sample_stream.py`](./sample_stream.py) | `SampleStream`, one run's sample source and termination bound |
| [`method.py`](./method.py) | `ConsensusSampling`, the choice of sampler |
| [`methods/`](./methods/README.md) | Uniform and PROSAC sampling |
