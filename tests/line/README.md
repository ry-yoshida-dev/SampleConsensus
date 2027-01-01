# line

## Overview

A line model for the test suite: solvers and residual calculators implementing the package's interfaces, and a scene generator with known inliers.

## Components

| Component | Description |
| --------- | ----------- |
| [`solver.py`](./solver.py) | `LineSolver`, the test implementation of `Solver` |
| [`solutionless_solver.py`](./solutionless_solver.py) | `SolutionlessLineSolver`, a `LineSolver` whose samples yield no model |
| [`unfittable_solver.py`](./unfittable_solver.py) | `UnfittableLineSolver`, a `LineSolver` whose weighted fits all fail |
| [`misdeclared_solver.py`](./misdeclared_solver.py) | `MisdeclaredLineSolver`, a `LineSolver` declaring the wrong row width |
| [`warm_start_solver.py`](./warm_start_solver.py) | `WarmStartLineSolver`, a `LineSolver` recording the starting model of every weighted fit |
| [`residual_calculator.py`](./residual_calculator.py) | `LineResidualCalculator`, the test implementation of `ResidualCalculator` |
| [`counting_residual_calculator.py`](./counting_residual_calculator.py) | `CountingLineResidualCalculator`, a `LineResidualCalculator` counting the residuals it computes |
| [`scene.py`](./scene.py) | `LineScene`, points from a known line with known outliers |
