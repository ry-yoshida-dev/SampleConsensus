from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from sample_consensus import BoolArray, Float64Array


@dataclass(frozen=True, eq=False)
class LineScene:
    """
    Points near a known line among uniform clutter.

    Attributes
    ----------
    points : Float64Array
        All points, shape ``(N, 2)``.
    truth : Float64Array
        Coefficients ``(a, b, c)`` of the generating line, unit normal, ``a > 0``.
    is_inlier : BoolArray
        ``True`` for the points generated from the line.
    """

    points: Float64Array
    truth: Float64Array
    is_inlier: BoolArray

    @classmethod
    def generate(cls, count: int, outlier_ratio: float, noise: float, seed: int) -> LineScene:
        """
        Sample a scene around the line ``3 x - 4 y + 20 = 0``.

        Parameters
        ----------
        count : int
            Number of points.
        outlier_ratio : float
            Expected fraction of clutter points.
        noise : float
            Standard deviation of the perpendicular noise on line points.
        seed : int
            Seed of the generator.

        Returns
        -------
        LineScene
            Generated scene.
        """
        generator = np.random.default_rng(seed)
        truth = np.array([3.0, -4.0, 20.0]) / 5.0
        along = generator.uniform(-200.0, 200.0, count)
        points = -truth[2] * truth[:2] + along[:, np.newaxis] * np.array([-truth[1], truth[0]])
        points += truth[:2] * generator.normal(0.0, noise, count)[:, np.newaxis]
        is_outlier = generator.random(count) < outlier_ratio
        points[is_outlier] = generator.uniform(
            -200.0, 200.0, (int(np.count_nonzero(is_outlier)), 2)
        )
        return cls(points=points, truth=truth, is_inlier=np.logical_not(is_outlier))

    def recall(self, is_inlier: BoolArray) -> float:
        """
        Fraction of true inliers a mask accepts.

        Parameters
        ----------
        is_inlier : BoolArray
            Estimated inlier mask.

        Returns
        -------
        float
            Recall in ``[0, 1]``.
        """
        return float(np.mean(is_inlier[self.is_inlier]))

    def precision(self, is_inlier: BoolArray) -> float:
        """
        Fraction of accepted points that are true inliers.

        Parameters
        ----------
        is_inlier : BoolArray
            Estimated inlier mask.

        Returns
        -------
        float
            Precision in ``[0, 1]``.
        """
        return float(np.mean(self.is_inlier[is_inlier]))

    def error(self, coefficients: Float64Array) -> float:
        """
        How far an estimated line is from the truth, measured over the inliers.

        Parameters
        ----------
        coefficients : Float64Array
            Estimated coefficients with a unit normal.

        Returns
        -------
        float
            Median absolute difference between the estimated and true signed
            distances of the inliers.
        """
        inliers = self.points[self.is_inlier]
        estimated = inliers @ coefficients[:2] + coefficients[2]
        true = inliers @ self.truth[:2] + self.truth[2]
        return float(np.median(np.abs(estimated - true)))
