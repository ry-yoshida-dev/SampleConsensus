# sampling

## Overview

Which rows form each minimal sample, and — because it depends on how samples were
drawn — when enough have been drawn.

A `Sampler` is configuration; `start` returns a `SampleStream` holding the state of one
run. Streams draw whole batches: `BatchIndexSampler` from
[array-sampling](https://github.com/ry-yoshida-dev/RandomSample) produces `B` samples of `m`
distinct indices in `m` vectorised steps, uniformly over subsets, with a population
size per row.

| Sampler | Samples | Termination |
| ------- | ------- | ----------- |
| `UniformSampler` | Uniform over all rows | Standard bound on the overall inlier ratio |
| `ProsacSampler` | From a pool of top-ranked rows that grows over time | PROSAC maximality and non-randomness |

### PROSAC

PROSAC needs a ranking of the rows that correlates with correctness. Pass it as
`ordering`, a permutation from best to worst;
the data need not be re-sorted, and the inlier mask comes back aligned with the rows as
given.

Termination matters as much as sampling. With the standard bound, a run that finds an
all-inlier sample on its first draw still keeps sampling until the bound for the
overall inlier ratio is met. The PROSAC stream instead evaluates the bound for every
pool of top-ranked rows, keeps the pools whose support is not plausibly random — a
binomial tail, exact up to 512 trials — and stops at the smallest. On the test suite's
line scene with 85 % clutter and inliers ranked first, that cuts the samples needed
from about 260 to one.

## Components

| Component | Description |
| --------- | ----------- |
| [`sampler.py`](./sampler.py) | `Sampler`, the configuration interface |
| [`sample_stream.py`](./sample_stream.py) | `SampleStream`, one run's sample source and termination bound |
| [`samplers/`](./samplers/) | Concrete `Sampler` implementations |
| [`streams/`](./streams/) | Concrete `SampleStream` implementations |
| [`binomial_tail.py`](./binomial_tail.py) | `BinomialTail`, critical counts for the non-randomness condition |

## Examples

```python
import numpy as np

from sample_consensus import MagsacEvaluatorConfig, ProsacSampler, SACRunner

runner = SACRunner(
    solver=solver,
    residual_calculator=residual_calculator,
    evaluator_config=MagsacEvaluatorConfig(threshold=1.0),
    sampler=ProsacSampler(ordering=np.argsort(row_costs)),
)
```
