# methods

## Overview

One package per verification strategy, holding its configuration and its per-run state.

## Components

| Component | Description |
| --------- | ----------- |
| [`exhaustive/`](./exhaustive/README.md) | Every hypothesis against every row |
| [`sprt/`](./sprt/README.md) | Wald's sequential probability ratio test with exact loss pruning |
