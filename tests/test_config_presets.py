from __future__ import annotations

from collections.abc import Callable
from importlib.resources import files
from importlib.resources.abc import Traversable

import pytest
from dictconfig_handler import DictConfigHandler
from omegaconf import DictConfig, OmegaConf

from sample_consensus import (
    EvaluatorMethod,
    EvaluatorMethodConfig,
    ExhaustiveVerifier,
    IterativeRefitLocalOptimizer,
    LmedsEvaluatorParameters,
    LocalOptimizerMethod,
    LocalOptimizerMethodConfig,
    LoPlusLocalOptimizer,
    MagsacEvaluatorParameters,
    MsacEvaluatorParameters,
    ProsacSampler,
    RansacEvaluatorParameters,
    SACRunnerConfig,
    Sampler,
    SamplerMethod,
    SamplerMethodConfig,
    SprtVerifier,
    UniformSampler,
    VerifierMethod,
    VerifierMethodConfig,
)
from tests.line.residual_calculator import LineResidualCalculator
from tests.line.scene import LineScene
from tests.line.solver import LineSolver

CONFIG: Traversable = files("sample_consensus") / "config"
PRESET_THRESHOLD = 1.0


def _handler(preset: Traversable) -> DictConfigHandler:
    cfg = OmegaConf.create({"section": OmegaConf.create(preset.read_text())})
    assert isinstance(cfg, DictConfig)
    return DictConfigHandler(cfg)


def _preset_names(stage: str) -> list[str]:
    return sorted(
        entry.name.removesuffix(".yaml")
        for entry in (CONFIG / stage).iterdir()
        if entry.name.endswith(".yaml")
    )


def _evaluator(handler: DictConfigHandler) -> object:
    return handler.build_dataclass(EvaluatorMethodConfig, "section").build_parameters()


def _sampler(handler: DictConfigHandler) -> object:
    return handler.build_dataclass(SamplerMethodConfig, "section").build_parameters()


def _verifier(handler: DictConfigHandler) -> object:
    return handler.build_dataclass(VerifierMethodConfig, "section").build_parameters()


def _local_optimizer(handler: DictConfigHandler) -> object:
    return handler.build_dataclass(LocalOptimizerMethodConfig, "section").build_parameters()


BUILDERS: dict[str, Callable[[DictConfigHandler], object]] = {
    "evaluation": _evaluator,
    "sampling": _sampler,
    "verification": _verifier,
    "local_optimization": _local_optimizer,
}
DEFAULTS: dict[str, dict[str, object]] = {
    "evaluation": {
        "magsac": MagsacEvaluatorParameters(threshold=PRESET_THRESHOLD),
        "msac": MsacEvaluatorParameters(threshold=PRESET_THRESHOLD),
        "ransac": RansacEvaluatorParameters(threshold=PRESET_THRESHOLD),
        "lmeds": LmedsEvaluatorParameters(),
    },
    "sampling": {"uniform": UniformSampler(), "prosac": ProsacSampler()},
    "verification": {"sprt": SprtVerifier(), "exhaustive": ExhaustiveVerifier()},
    "local_optimization": {
        "lo_plus": LoPlusLocalOptimizer(),
        "iterative_refit": IterativeRefitLocalOptimizer(),
    },
}
METHOD_COUNTS: dict[str, int] = {
    "evaluation": len(EvaluatorMethod),
    "sampling": len(SamplerMethod),
    "verification": len(VerifierMethod),
    "local_optimization": len(LocalOptimizerMethod),
}


@pytest.mark.parametrize("stage", sorted(DEFAULTS))
def test_every_stage_preset_holds_the_defaults_of_its_method(stage: str) -> None:
    defaults = DEFAULTS[stage]
    assert _preset_names(stage) == sorted(defaults)
    for name, expected in defaults.items():
        assert BUILDERS[stage](_handler(CONFIG / stage / f"{name}.yaml")) == expected


@pytest.mark.parametrize("stage", sorted(DEFAULTS))
def test_every_method_has_a_preset(stage: str) -> None:
    built = {
        type(BUILDERS[stage](_handler(CONFIG / stage / f"{name}.yaml")))
        for name in _preset_names(stage)
    }
    assert len(built) == METHOD_COUNTS[stage]


def test_runner_preset_holds_the_runner_defaults() -> None:
    config = _handler(CONFIG / "runner.yaml").build_dataclass(SACRunnerConfig, "section")
    expected = SACRunnerConfig(
        evaluator=EvaluatorMethodConfig(
            EvaluatorMethod.MAGSAC_PLUS_PLUS, {"threshold": PRESET_THRESHOLD}
        )
    )
    assert config == expected


def test_runner_preset_builds_a_working_runner(line_scene: LineScene) -> None:
    config = _handler(CONFIG / "runner.yaml").build_dataclass(SACRunnerConfig, "section")
    result = config.build_runner(LineSolver(), LineResidualCalculator()).run(line_scene.points)
    assert line_scene.recall(result.is_inlier) > 0.9


def test_section_inside_an_application_config() -> None:
    cfg = OmegaConf.create(
        {
            "sample_consensus": {
                "evaluator": {"method": "msac", "parameters": {"threshold": 1.5}},
                "sampler": {"method": "prosac"},
                "seed": 0,
            }
        }
    )
    config = DictConfigHandler(cfg).build_dataclass(SACRunnerConfig, "sample_consensus")
    runner = config.build_runner(LineSolver(), LineResidualCalculator())
    assert runner.evaluator == MsacEvaluatorParameters(threshold=1.5)
    assert runner.sampler == ProsacSampler()
    assert runner.seed == 0


def test_method_configs_reject_unknown_methods_and_parameters() -> None:
    with pytest.raises(ValueError):
        _ = DictConfigHandler(OmegaConf.create({"s": {"method": "unknown"}})).build_dataclass(
            SamplerMethodConfig, "s"
        )
    with pytest.raises(ValueError):
        _ = SamplerMethodConfig(SamplerMethod.UNIFORM, {"growth_horizon": 10})
    with pytest.raises(ValueError, match="threshold"):
        _ = EvaluatorMethodConfig(EvaluatorMethod.MSAC, {"threshold": -1.0})


def test_method_configs_are_equal_when_they_build_equal_parameters() -> None:
    written_out = EvaluatorMethodConfig(
        EvaluatorMethod.MAGSAC_PLUS_PLUS, {"threshold": 2.0, "marginalization_factor": 3.0}
    )
    assert written_out == EvaluatorMethodConfig(
        EvaluatorMethod.MAGSAC_PLUS_PLUS, {"threshold": 2.0}
    )
    assert written_out != EvaluatorMethodConfig(
        EvaluatorMethod.MAGSAC_PLUS_PLUS, {"threshold": 2.5}
    )
    assert written_out != EvaluatorMethodConfig(EvaluatorMethod.MSAC, {"threshold": 2.0})
    assert written_out != SamplerMethodConfig(SamplerMethod.UNIFORM)


def test_a_method_of_any_stage_takes_one_type_only() -> None:
    with pytest.raises(TypeError, match="already has parameters"):
        _ = type("Duplicate", (LmedsEvaluatorParameters,), {}, method=EvaluatorMethod.LMEDS)
    with pytest.raises(TypeError, match="already has a local optimizer"):
        _ = type("Duplicate", (LoPlusLocalOptimizer,), {}, method=LocalOptimizerMethod.LO_PLUS)
    with pytest.raises(TypeError, match="already has a verifier"):
        _ = type("Duplicate", (SprtVerifier,), {}, method=VerifierMethod.SPRT)


def test_runner_config_validates_batch_sizes() -> None:
    evaluator = EvaluatorMethodConfig(EvaluatorMethod.LMEDS)
    with pytest.raises(ValueError, match="initial_batch_size"):
        _ = SACRunnerConfig(evaluator=evaluator, batch_size=4, initial_batch_size=8)


def test_a_method_registers_one_type_and_unregistered_subclasses_stay_usable() -> None:
    with pytest.raises(TypeError, match="already"):
        _ = type("Duplicate", (UniformSampler,), {}, method=SamplerMethod.UNIFORM)

    class _Custom(UniformSampler):
        pass

    assert Sampler.type_of(SamplerMethod.UNIFORM) is UniformSampler
    assert _Custom.method is SamplerMethod.UNIFORM
