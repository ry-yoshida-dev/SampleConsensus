from __future__ import annotations

from enum import Enum

from .evaluator_config import EvaluatorConfig
from .evaluator_configs import (
    LmedsEvaluatorConfig,
    MagsacEvaluatorConfig,
    MsacEvaluatorConfig,
    RansacEvaluatorConfig,
)


class ConsensusEvaluator(Enum):
    """
    How sample consensus ranks models and separates inliers from outliers.

    Each member builds the default configuration of its rule; construct the configuration
    class directly to tune it further, such as the marginalization factor of MAGSAC++.

    Attributes
    ----------
    MAGSAC_PLUS_PLUS : ConsensusEvaluator
        MAGSAC++ (Barath et al., 2020): the loss marginalized over noise scales up to a
        multiple of the threshold, with sigma-consensus++ weights for the refinement. The
        least sensitive to the threshold and the most accurate models.
    MSAC : ConsensusEvaluator
        Truncated quadratic loss: residuals count up to the threshold. Cheaper than MAGSAC++
        and more accurate than RANSAC, but it depends on the threshold.
    RANSAC : ConsensusEvaluator
        Inlier count. The classic, insensitive to how well the inliers fit.
    LMEDS : ConsensusEvaluator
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
            case (
                ConsensusEvaluator.MAGSAC_PLUS_PLUS
                | ConsensusEvaluator.MSAC
                | ConsensusEvaluator.RANSAC
            ):
                return True
            case ConsensusEvaluator.LMEDS:
                return False

    def build(self, threshold: float) -> EvaluatorConfig:
        """
        Return the configuration of the evaluator for an inlier threshold.

        Parameters
        ----------
        threshold : float
            Largest residual of an inlier, in the units of the residual calculator; ignored
            by LMedS.

        Returns
        -------
        EvaluatorConfig
            The configuration, to pass to `SACRunner` as ``evaluator_config``.

        Raises
        ------
        ValueError
            If the evaluator uses the threshold and it is not positive and finite.
        """
        match self:
            case ConsensusEvaluator.MAGSAC_PLUS_PLUS:
                return MagsacEvaluatorConfig(threshold=threshold)
            case ConsensusEvaluator.MSAC:
                return MsacEvaluatorConfig(threshold=threshold)
            case ConsensusEvaluator.RANSAC:
                return RansacEvaluatorConfig(threshold=threshold)
            case ConsensusEvaluator.LMEDS:
                return LmedsEvaluatorConfig()
