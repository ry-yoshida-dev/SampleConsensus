"""Classic RANSAC sampling: every subset of rows is equally likely."""

from .sample_stream import UniformStream
from .sampler import UniformSampler

__all__ = ["UniformSampler", "UniformStream"]
