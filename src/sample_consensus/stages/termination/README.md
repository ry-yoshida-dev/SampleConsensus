# termination

## Overview

When to stop drawing samples, accounting for good models that verification may have discarded.

## Components

| Component | Description |
| --------- | ----------- |
| [`criterion.py`](./criterion.py) | `TerminationCriterion`, the confidence target, iteration cap and sample bounds |
| [`rejection_history.py`](./rejection_history.py) | `RejectionHistory`, how often verification may have discarded a good model |
