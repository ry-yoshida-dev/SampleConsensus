# tests

## Overview

Pytest suite. The package implements no model, so the suite brings its own line model and a scene generator with known inliers.

## Components

| Component | Description |
| --------- | ----------- |
| [`conftest.py`](./conftest.py) | Line scenes with moderate and heavy clutter |
| [`line_solver.py`](./line_solver.py) | `LineSolver`, the test implementation of `Solver` |
| [`solutionless_line_solver.py`](./solutionless_line_solver.py) | `SolutionlessLineSolver`, a `LineSolver` whose samples yield no model |
| [`misdeclared_line_solver.py`](./misdeclared_line_solver.py) | `MisdeclaredLineSolver`, a `LineSolver` declaring the wrong row width |
| [`warm_start_line_solver.py`](./warm_start_line_solver.py) | `WarmStartLineSolver`, a `LineSolver` recording the starting model of every weighted fit |
| [`line_residual_calculator.py`](./line_residual_calculator.py) | `LineResidualCalculator`, the test implementation of `ResidualCalculator` |
| [`counting_line_residual_calculator.py`](./counting_line_residual_calculator.py) | `CountingLineResidualCalculator`, a `LineResidualCalculator` counting the residuals it computes |
| [`line_scene.py`](./line_scene.py) | `LineScene`, points from a known line with known outliers |
| [`test_special.py`](./test_special.py) | Incomplete gamma functions, the chi distribution and uniform-grid tables |
| [`test_sampling.py`](./test_sampling.py) | Uniform and PROSAC sampling, PROSAC's pool fixing and termination |
| [`test_termination.py`](./test_termination.py) | Sample bounds with and without a sequential test's rejection history |
| [`test_quality.py`](./test_quality.py) | RANSAC, MSAC, LMedS and MAGSAC++ losses, masks and weights |
| [`test_verification.py`](./test_verification.py) | Exhaustive and SPRT verification and the SPRT design |
| [`test_local_optimization.py`](./test_local_optimization.py) | LO+ and iterative re-fitting |
| [`test_runner.py`](./test_runner.py) | End-to-end fitting, reproducibility, batching, termination, refinement, errors and non-raising runs |
