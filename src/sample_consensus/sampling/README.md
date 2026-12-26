# sampling

## Overview

Which rows form each minimal sample, and, because it depends on how samples were drawn, when enough have been drawn. A `Sampler` is configuration; `start` returns a `SampleStream` holding the state of one run.

## Components

| Component | Description |
| --------- | ----------- |
| [`sampler.py`](./sampler.py) | `Sampler`, the configuration interface |
| [`sample_stream.py`](./sample_stream.py) | `SampleStream`, one run's sample source and termination bound |
| [`samplers/`](./samplers/README.md) | Concrete `Sampler` implementations |
| [`streams/`](./streams/README.md) | Concrete `SampleStream` implementations |
| [`method.py`](./method.py) | `ConsensusSampling`, the choice of sampler, which builds its default `Sampler` |
| [`prosac_termination.py`](./prosac_termination.py) | `ProsacTermination`, when PROSAC has drawn enough samples |
| [`prosac_schedule.py`](./prosac_schedule.py) | `ProsacSchedule`, PROSAC's growth schedule and non-randomness thresholds, cached per configuration |
| [`binomial_tail.py`](./binomial_tail.py) | `BinomialTail`, critical counts for the non-randomness condition |
