# tests

## Overview

The suite checks contracts and mathematics rather than implementations.

- **Special functions** are checked against closed forms — `Gamma(1/2, x)` against
  `erfc`, `Gamma(1, x)` against `exp(-x)` — against the recurrence and the
  complement identity, and against the constant the MAGSAC++ reference implementation
  hard-codes.
- **Model evaluators** are checked for their defining properties: MAGSAC++'s loss rises
  from zero to one, its weights fall from one to zero, its tables match the exact
  functions to `1e-6`, and its loss is the M-estimator of its weights.
- **Samplers** are checked for uniformity over subsets, for PROSAC's schedule, and for
  PROSAC's termination with informative, uninformative and coincidental rankings.
- **The runner** is checked end to end on line fitting: every evaluator recovers the
  line, runs are reproducible, termination and the iteration cap hold, PROSAC exploits
  a good ranking, refinement never raises the loss, and failures raise.

The package implements no model, so the suite brings its own: `LineSolver` and
`LineResidualCalculator` are a complete line model used only here, and `LineScene` generates points from a known line
among clutter, so tests can assert recall, precision and distance to the truth.

## Components

| Component | Description |
| --------- | ----------- |
| [`conftest.py`](./conftest.py) | Line scenes with moderate and heavy clutter |
| [`line_solver.py`](./line_solver.py) | `LineSolver`, the test implementation of `Solver` |
| [`solutionless_line_solver.py`](./solutionless_line_solver.py) | `SolutionlessLineSolver`, a `LineSolver` whose samples yield no model |
| [`line_residual_calculator.py`](./line_residual_calculator.py) | `LineResidualCalculator`, the test implementation of `ResidualCalculator` |
| [`line_scene.py`](./line_scene.py) | `LineScene`, points from a known line with known outliers |
| [`test_special.py`](./test_special.py) | Incomplete gamma functions and the chi distribution |
| [`test_sampling.py`](./test_sampling.py) | Batched sampling without replacement, uniform and PROSAC sampling and termination |
| [`test_quality.py`](./test_quality.py) | RANSAC, MSAC, LMedS and MAGSAC++ losses, masks and weights |
| [`test_runner.py`](./test_runner.py) | End-to-end fitting, reproducibility, termination, refinement and errors |

## Examples

```bash
pytest
pytest tests/test_runner.py -k prosac
pytest -q
```
