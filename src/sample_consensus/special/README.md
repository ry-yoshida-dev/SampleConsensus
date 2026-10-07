# special

## Overview

The special functions MAGSAC++ needs and NumPy does not provide, implemented without
SciPy.

`IncompleteGamma` evaluates the lower and upper incomplete gamma functions for any
positive order, vectorised over the argument: the power series where `x < a + 1`, the
Legendre continued fraction by the modified Lentz method elsewhere, each converging to
machine precision in its region. `ChiDistribution` builds on it for the cumulative
distribution of a chi variable and its quantile, found by bisection.

## Components

| Component | Description |
| --------- | ----------- |
| [`incomplete_gamma.py`](./incomplete_gamma.py) | `IncompleteGamma`, lower, upper and regularised incomplete gamma functions |
| [`chi_distribution.py`](./chi_distribution.py) | `ChiDistribution`, cumulative distribution and quantile |

## Examples

```python
import numpy as np

from sample_consensus import ChiDistribution, IncompleteGamma

IncompleteGamma.upper(1.5, np.array([0.5, 2.0, 10.0]))
ChiDistribution(4).quantile(0.99)  # 3.6437..., MAGSAC++'s k for four-column rows
```
