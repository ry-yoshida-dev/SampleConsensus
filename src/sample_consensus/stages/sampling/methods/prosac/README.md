# prosac

## Overview

Progressive sample consensus (Chum and Matas, 2005): samples drawn from the best-ranked rows first.

## Components

| Component | Description |
| --------- | ----------- |
| [`sampler.py`](./sampler.py) | `ProsacSampler`, the configuration |
| [`sample_stream.py`](./sample_stream.py) | `ProsacStream`, the growing pool and its termination |
| [`schedule.py`](./schedule.py) | `ProsacSchedule`, the growth schedule and non-randomness thresholds, cached per configuration |
| [`termination.py`](./termination.py) | `ProsacTermination`, when PROSAC has drawn enough samples |
