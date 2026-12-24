# special

## Overview

The special functions MAGSAC++ needs and NumPy does not provide, implemented without SciPy, the MAGSAC++ kernel built from them, and the uniform-grid table that evaluates them fast inside the estimation loop.

## Components

| Component | Description |
| --------- | ----------- |
| [`incomplete_gamma.py`](./incomplete_gamma.py) | `IncompleteGamma`, lower, upper and regularised incomplete gamma functions |
| [`chi_distribution.py`](./chi_distribution.py) | `ChiDistribution`, cumulative distribution and quantile |
| [`magsac_kernel.py`](./magsac_kernel.py) | `MagsacKernel`, MAGSAC++ loss and weight on the normalised residual, tabulated once per degree of freedom |
| [`uniform_grid_function.py`](./uniform_grid_function.py) | `UniformGridFunction`, linear interpolation on a uniform grid by direct indexing |

## Examples

```python
import numpy as np

from sample_consensus import ChiDistribution, IncompleteGamma, MagsacKernel, UniformGridFunction

IncompleteGamma.upper(1.5, np.array([0.5, 2.0, 10.0]))
IncompleteGamma.upper(0.0, np.array([0.5]))  # the exponential integral E1
ChiDistribution(4).quantile(0.99)  # 3.6437..., MAGSAC++'s k for four degrees of freedom
UniformGridFunction.tabulate(np.sqrt, end=4.0, node_count=4097)(np.array([2.0, 9.0]))
MagsacKernel.of(2).loss_function.rescaled(4.5)  # the loss table for maximum_threshold 4.5
```
