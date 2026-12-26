"""Robust model fitting by sample consensus, independent of any model."""

from array_type import BoolArray, Float64Array, IndexArray

from .estimation import ConsensusResult, SACRunner, SACRunnerConfig
from .fitting import Candidate, FittingProblem, ResidualCalculator, Solver
from .special import BinomialTail, ChiDistribution, IncompleteGamma, UniformGridFunction
from .stages.evaluation import (
    EvaluatorMethod,
    EvaluatorMethodConfig,
    EvaluatorParameters,
    LmedsEvaluator,
    LmedsEvaluatorParameters,
    MagsacEvaluator,
    MagsacEvaluatorParameters,
    MagsacKernel,
    ModelEvaluator,
    MsacEvaluator,
    MsacEvaluatorParameters,
    RansacEvaluator,
    RansacEvaluatorParameters,
    ThresholdEvaluator,
)
from .stages.local_optimization import (
    IterativeRefitLocalOptimizer,
    LocalOptimizer,
    LocalOptimizerMethod,
    LocalOptimizerMethodConfig,
    LoPlusLocalOptimizer,
)
from .stages.sampling import (
    ProsacSampler,
    ProsacTermination,
    Sampler,
    SamplerMethod,
    SamplerMethodConfig,
    SampleStream,
    UniformSampler,
)
from .stages.termination import RejectionHistory, TerminationCriterion
from .stages.verification import (
    ExhaustiveVerifier,
    SprtVerifier,
    VerificationRun,
    Verifier,
    VerifierMethod,
    VerifierMethodConfig,
)

__all__ = [
    "BinomialTail",
    "BoolArray",
    "Candidate",
    "ChiDistribution",
    "ConsensusResult",
    "EvaluatorMethod",
    "EvaluatorMethodConfig",
    "EvaluatorParameters",
    "ExhaustiveVerifier",
    "FittingProblem",
    "Float64Array",
    "IncompleteGamma",
    "IndexArray",
    "IterativeRefitLocalOptimizer",
    "LmedsEvaluator",
    "LmedsEvaluatorParameters",
    "LoPlusLocalOptimizer",
    "LocalOptimizer",
    "LocalOptimizerMethod",
    "LocalOptimizerMethodConfig",
    "MagsacEvaluator",
    "MagsacEvaluatorParameters",
    "MagsacKernel",
    "ModelEvaluator",
    "MsacEvaluator",
    "MsacEvaluatorParameters",
    "ProsacSampler",
    "ProsacTermination",
    "RansacEvaluator",
    "RansacEvaluatorParameters",
    "RejectionHistory",
    "ResidualCalculator",
    "SACRunner",
    "SACRunnerConfig",
    "SampleStream",
    "Sampler",
    "SamplerMethod",
    "SamplerMethodConfig",
    "Solver",
    "SprtVerifier",
    "TerminationCriterion",
    "ThresholdEvaluator",
    "UniformGridFunction",
    "UniformSampler",
    "VerificationRun",
    "Verifier",
    "VerifierMethod",
    "VerifierMethodConfig",
]
