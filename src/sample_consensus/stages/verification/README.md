# verification

## Overview

How hypotheses are checked against the data rows. A `Verifier` is configuration; `start` returns a `VerificationRun` holding the state of one run and reporting, as a `RejectionHistory`, how likely it was to discard a good model.

## Components

| Component | Description |
| --------- | ----------- |
| [`verifier.py`](./verifier.py) | `Verifier`, the configuration interface |
| [`verification_run.py`](./verification_run.py) | `VerificationRun`, one run's verification state |
| [`methods/`](./methods/README.md) | Exhaustive and SPRT verification |
