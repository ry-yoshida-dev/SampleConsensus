# special

## Overview

Special functions NumPy does not provide, implemented without SciPy, and the uniform-grid table that evaluates them fast inside the estimation loop.

## Components

| Component | Description |
| --------- | ----------- |
| [`incomplete_gamma.py`](./incomplete_gamma.py) | `IncompleteGamma`, lower, upper and regularised incomplete gamma functions |
| [`chi_distribution.py`](./chi_distribution.py) | `ChiDistribution`, cumulative distribution and quantile |
| [`binomial_tail.py`](./binomial_tail.py) | `BinomialTail`, critical counts of a binomial upper tail |
| [`uniform_grid_function.py`](./uniform_grid_function.py) | `UniformGridFunction`, linear interpolation on a uniform grid by direct indexing |

## Examples

```python
import numpy as np

from sample_consensus import ChiDistribution, IncompleteGamma, UniformGridFunction

IncompleteGamma.upper(1.5, np.array([0.5, 2.0, 10.0]))
IncompleteGamma.upper(0.0, np.array([0.5]))  # the exponential integral E1
ChiDistribution(4).quantile(0.99)  # 3.6437..., MAGSAC++'s k for four degrees of freedom
UniformGridFunction.tabulate(np.sqrt, end=4.0, node_count=4097)(np.array([2.0, 9.0]))
```
