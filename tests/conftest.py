from __future__ import annotations

import pytest

from tests.line.scene import LineScene


@pytest.fixture(scope="session")
def line_scene() -> LineScene:
    """
    Six hundred points, 40 % clutter, half-unit noise.

    Returns
    -------
    LineScene
        Scene within reach of every evaluator, LMedS included.
    """
    return LineScene.generate(count=600, outlier_ratio=0.4, noise=0.5, seed=17)


@pytest.fixture(scope="session")
def cluttered_line_scene() -> LineScene:
    """
    Six hundred points, 85 % clutter, half-unit noise.

    Returns
    -------
    LineScene
        Scene that takes uniform sampling a few hundred samples.
    """
    return LineScene.generate(count=600, outlier_ratio=0.85, noise=0.5, seed=19)
