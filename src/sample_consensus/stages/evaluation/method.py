"""``EvaluatorMethod``, the choice of rule."""

from __future__ import annotations

from enum import Enum


class EvaluatorMethod(Enum):
    """
    How sample consensus ranks models and separates inliers from outliers.

    Each member names the parameters of its rule in a config section;
    :meth:`EvaluatorParameters.build_default` builds their defaults.

    Attributes
    ----------
    MAGSAC_PLUS_PLUS : EvaluatorMethod
        MAGSAC++ (Barath et al., 2020): the loss marginalized over noise scales up to a
        multiple of the threshold, with sigma-consensus++ weights for the refinement. The
        least sensitive to the threshold and the most accurate models.
    MSAC : EvaluatorMethod
        Truncated quadratic loss: residuals count up to the threshold. Cheaper than MAGSAC++
        and more accurate than RANSAC, but it depends on the threshold.
    RANSAC : EvaluatorMethod
        Inlier count. The classic, insensitive to how well the inliers fit.
    LMEDS : EvaluatorMethod
        Least median of squares: no threshold, the noise scale follows from the median
        residual. Breaks down beyond half outliers.
    """

    MAGSAC_PLUS_PLUS = "magsac_plus_plus"
    MSAC = "msac"
    RANSAC = "ransac"
    LMEDS = "lmeds"

    @property
    def is_threshold_used(self) -> bool:
        """
        Whether the evaluator takes an inlier threshold.

        Returns
        -------
        bool
            False only for LMedS.
        """
        match self:
            case EvaluatorMethod.MAGSAC_PLUS_PLUS | EvaluatorMethod.MSAC | EvaluatorMethod.RANSAC:
                return True
            case EvaluatorMethod.LMEDS:
                return False
