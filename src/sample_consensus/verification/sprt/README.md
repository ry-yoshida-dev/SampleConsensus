# sprt

## Overview

Randomised verification by Wald's sequential probability ratio test (Matas and Chum, 2005; Chum and Matas, 2008), vectorised over a batch of hypotheses on rows visited in a shuffled order, with exact pruning by the best loss.

## Components

| Component | Description |
| --------- | ----------- |
| [`verifier.py`](./verifier.py) | `SprtVerifier`, the configuration |
| [`verification_run.py`](./verification_run.py) | `SprtVerificationRun`, the test with its adaptive parameters |
| [`design.py`](./design.py) | `SprtDesign`, one optimal test design and its rejection probability for a good model |
