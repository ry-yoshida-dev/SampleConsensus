# sampling

## Overview

Which rows form each minimal sample, and, because it depends on how samples were drawn, when enough have been drawn. A `Sampler` is configuration; `start` returns a `SampleStream` holding the state of one run.

## Components

| Component | Description |
| --------- | ----------- |
| [`sampler.py`](./sampler.py) | `Sampler`, the configuration interface |
| [`sample_stream.py`](./sample_stream.py) | `SampleStream`, one run's sample source and termination bound |
| [`method.py`](./method.py) | `SamplerMethod`, the choice of sampler |
| [`method_config.py`](./method_config.py) | `SamplerMethodConfig`, a sampler and its parameters as a config section writes them |
| [`methods/`](./methods/README.md) | Uniform and PROSAC sampling |
