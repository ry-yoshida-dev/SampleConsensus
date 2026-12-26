"""``SACRunnerConfig``, the runner's settings as a config section builds them."""

from __future__ import annotations

from dataclasses import dataclass, field

from ..fitting.residual_calculator import ResidualCalculator
from ..fitting.solver import Solver
from ..stages.evaluation.method_config import EvaluatorMethodConfig
from ..stages.local_optimization.method import LocalOptimizerMethod
from ..stages.local_optimization.method_config import LocalOptimizerMethodConfig
from ..stages.sampling.method import SamplerMethod
from ..stages.sampling.method_config import SamplerMethodConfig
from ..stages.termination.criterion import TerminationCriterion
from ..stages.verification.method import VerifierMethod
from ..stages.verification.method_config import VerifierMethodConfig
from .runner import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_FINAL_ITERATIONS,
    DEFAULT_INITIAL_BATCH_SIZE,
    SACRunner,
)


def _default_sampler() -> SamplerMethodConfig:
    return SamplerMethodConfig(SamplerMethod.UNIFORM)


def _default_verifier() -> VerifierMethodConfig:
    return VerifierMethodConfig(VerifierMethod.SPRT)


def _default_local_optimizer() -> LocalOptimizerMethodConfig:
    return LocalOptimizerMethodConfig(LocalOptimizerMethod.LO_PLUS)


def _default_final_optimizer() -> LocalOptimizerMethodConfig:
    return LocalOptimizerMethodConfig(
        LocalOptimizerMethod.ITERATIVE_REFIT, {"iterations": DEFAULT_FINAL_ITERATIONS}
    )


@dataclass(frozen=True)
class SACRunnerConfig:
    """
    The settings of a :class:`SACRunner`, independent of the model it fits.

    Builds from a config section through DataclassInitializer or DictConfigHandler,
    each switchable stage written as its ``method`` and ``parameters``; see the
    ``runner.yaml`` preset of the package's ``config`` folder. The defaults match
    those of :class:`SACRunner`.

    Attributes
    ----------
    evaluator : EvaluatorMethodConfig
        Rule ranking models and classifying rows.
    sampler : SamplerMethodConfig
        Strategy choosing minimal samples; uniform by default.
    verifier : VerifierMethodConfig
        Strategy checking hypotheses against the rows; SPRT by default.
    local_optimizer : LocalOptimizerMethodConfig
        Polishes every new best model while sampling; LO+ by default.
    final_optimizer : LocalOptimizerMethodConfig
        Polishes the winning model after sampling; ten iterative re-fits by default.
    termination : TerminationCriterion
        Confidence target and iteration cap.
    batch_size : int
        Largest number of minimal samples processed together.
    initial_batch_size : int
        Number of samples in the first batch, at most ``batch_size``.
    seed : int | None
        Seed for the random generator of each run; ``None`` for a fresh one.
    """

    evaluator: EvaluatorMethodConfig
    sampler: SamplerMethodConfig = field(default_factory=_default_sampler)
    verifier: VerifierMethodConfig = field(default_factory=_default_verifier)
    local_optimizer: LocalOptimizerMethodConfig = field(default_factory=_default_local_optimizer)
    final_optimizer: LocalOptimizerMethodConfig = field(default_factory=_default_final_optimizer)
    termination: TerminationCriterion = field(default_factory=TerminationCriterion)
    batch_size: int = DEFAULT_BATCH_SIZE
    initial_batch_size: int = DEFAULT_INITIAL_BATCH_SIZE
    seed: int | None = None

    def __post_init__(self) -> None:
        """Validate the batch sizes."""
        SACRunner.validate_batch_sizes(self.batch_size, self.initial_batch_size)

    def build_runner[DataT, ModelT](
        self,
        solver: Solver[DataT, ModelT],
        residual_calculator: ResidualCalculator,
    ) -> SACRunner[DataT, ModelT]:
        """
        Build the runner for a model.

        Parameters
        ----------
        solver : Solver[DataT, ModelT]
            Computes model parameters from rows.
        residual_calculator : ResidualCalculator
            Measures the distance from rows to models, in the parameter layout of
            ``solver``.

        Returns
        -------
        SACRunner[DataT, ModelT]
            The runner.
        """
        return SACRunner(
            solver=solver,
            residual_calculator=residual_calculator,
            evaluator=self.evaluator.build_parameters(),
            sampler=self.sampler.build_parameters(),
            verifier=self.verifier.build_parameters(),
            local_optimizer=self.local_optimizer.build_parameters(),
            final_optimizer=self.final_optimizer.build_parameters(),
            termination=self.termination,
            batch_size=self.batch_size,
            initial_batch_size=self.initial_batch_size,
            seed=self.seed,
        )
