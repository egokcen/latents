"""Test the Group Factor Analysis progress callback.

The tests replace the callback module's ``tqdm`` constructor with a test double:
a lightweight substitute used to observe calls. The solver and callback run
normally, but progress operations are recorded in memory instead of producing
terminal output.
"""

from dataclasses import dataclass, field

import pytest
import torch

import latents.gfa.callbacks.progress as progress_module
from latents.data import GroupLayout
from latents.gfa.callbacks import GFACAVICallback, GFACAVICallbackContext
from latents.gfa.callbacks.progress import ProgressCallback
from latents.gfa.fitting.initialization import initialize_gfa_variational_state
from latents.gfa.fitting.solvers import CAVI
from latents.observation.gaussian import BayesianGaussianObservationPrior


@dataclass
class _FakeProgressBar:
    """Implement the subset of the tqdm progress-bar interface used in tests.

    Constructor arguments and later method calls are stored for assertions.
    The test double deliberately omits terminal rendering and timing behavior,
    which would make the tests environment-dependent.
    """

    total: int
    initial: int
    desc: str
    updates: list[int] = field(default_factory=list)
    postfixes: list[dict[str, str]] = field(default_factory=list)
    closed: bool = False

    def update(self, increment: int) -> None:
        """Record one progress increment."""
        self.updates.append(increment)

    def set_postfix(self, postfix: dict[str, str]) -> None:
        """Record the displayed values at the time of this call."""
        # Copying prevents a later mutation from changing an earlier display snapshot.
        self.postfixes.append(postfix.copy())

    def close(self) -> None:
        """Record progress-bar closure."""
        self.closed = True


class _ProgressBarFactory:
    """Stand in for the callable ``tqdm`` constructor.

    Retaining every constructed bar lets a test inspect the instance that the
    callback owns internally.
    """

    def __init__(self) -> None:
        self.progress_bars: list[_FakeProgressBar] = []

    def __call__(self, *, total: int, initial: int, desc: str) -> _FakeProgressBar:
        """Construct a fake bar with the requested presentation settings."""
        progress_bar = _FakeProgressBar(total=total, initial=initial, desc=desc)
        self.progress_bars.append(progress_bar)
        return progress_bar


@pytest.fixture
def progress_bar_factory(
    monkeypatch: pytest.MonkeyPatch,
) -> _ProgressBarFactory:
    """Route callback progress operations to an in-memory recorder."""
    factory = _ProgressBarFactory()
    # ProgressCallback looks up tqdm through this module-level name. Pytest restores
    # the original constructor automatically after the requesting test completes.
    monkeypatch.setattr(progress_module, "tqdm", factory)
    return factory


def _make_observations() -> torch.Tensor:
    """Construct nonconstant feature-last observations."""
    return torch.tensor(
        [[1.0, 2.0, -1.0], [-1.0, 1.0, 2.0], [2.0, -2.0, 1.0], [0.0, 3.0, -2.0]],
        dtype=torch.float64,
    )


def _make_prior() -> BayesianGaussianObservationPrior:
    """Construct a homogeneous prior for a small overcomplete problem."""
    return BayesianGaussianObservationPrior.homogeneous(
        GroupLayout((2, 1)),
        4,
        ard_shape=1.0,
        ard_rate=1.0,
        offset_precision=2.0,
        noise_precision_shape=1.0,
        noise_precision_rate=1.0,
        dtype=torch.float64,
    )


def _make_generator(seed: int = 7) -> torch.Generator:
    """Construct an independently seeded generator."""
    return torch.Generator().manual_seed(seed)


class _InterruptAfterFirstIteration(GFACAVICallback):
    """Simulate a keyboard interrupt after one complete iteration."""

    def on_iteration_end(self, context: GFACAVICallbackContext) -> None:
        """Interrupt before a later callback observes the iteration."""
        if context.solver_state.status.completed_iterations == 1:
            raise KeyboardInterrupt


class TestProgressCallbackLifecycle:
    """Tests for progress-bar lifecycle behavior."""

    def test_displays_fresh_progress_and_warmup(
        self, progress_bar_factory: _ProgressBarFactory
    ) -> None:
        """A fresh fit advances from zero and reports convergence warmup."""
        callback = ProgressCallback(description="Experiment")

        CAVI(max_iterations=2, relative_tolerance=0.0).solve(
            _make_observations(),
            _make_prior(),
            generator=_make_generator(),
            callbacks=(callback,),
        )

        # The factory captured the bar that ProgressCallback created at fit start.
        progress_bar = progress_bar_factory.progress_bars[0]
        assert progress_bar.total == 2
        assert progress_bar.initial == 0
        assert progress_bar.desc == "Experiment"
        assert progress_bar.updates == [1, 1]
        assert progress_bar.postfixes[0]["convergence"] == "warmup 0/2"
        assert progress_bar.postfixes[-1]["convergence"] == "warmup 2/2"
        assert progress_bar.closed

    def test_continuation_starts_at_restored_iteration(
        self, progress_bar_factory: _ProgressBarFactory
    ) -> None:
        """A continued fit displays restored progress before new iterations."""
        observations = _make_observations()
        prior = _make_prior()
        partial = CAVI(max_iterations=2, relative_tolerance=0.0).solve(
            observations, prior, generator=_make_generator()
        )

        CAVI(max_iterations=4, relative_tolerance=0.0).solve(
            observations,
            prior,
            resume=partial,
            callbacks=(ProgressCallback(),),
        )

        progress_bar = progress_bar_factory.progress_bars[0]
        # The bar represents the combined run, not only the two new iterations.
        assert progress_bar.total == 4
        assert progress_bar.initial == 2
        assert progress_bar.updates == [1, 1]
        assert progress_bar.closed

    def test_displays_effective_convergence_tolerance(
        self, progress_bar_factory: _ProgressBarFactory
    ) -> None:
        """Eligible iterations compare objective change with solver tolerance."""
        observations = _make_observations()
        prior = _make_prior()
        initial = initialize_gfa_variational_state(
            observations, prior, generator=_make_generator()
        )
        # A reference trajectory provides the third-iteration change without
        # reproducing the callback's formatting or convergence calculation.
        reference = CAVI(max_iterations=3, relative_tolerance=0.0).solve(
            observations, prior, initial=initial
        )
        third_change = abs(
            (reference.history.elbo[3] - reference.history.elbo[2]).item()
        )
        absolute_tolerance = 2.0 * third_change

        result = CAVI(
            max_iterations=4,
            relative_tolerance=0.0,
            absolute_tolerance=absolute_tolerance,
        ).solve(
            observations,
            prior,
            initial=initial,
            callbacks=(ProgressCallback(),),
        )

        progress_bar = progress_bar_factory.progress_bars[0]
        postfix = progress_bar.postfixes[-1]
        assert result.status.stop_reason == "converged"
        assert postfix["Δ"] == f"{third_change:.2e}"
        assert postfix["tol"] == f"{absolute_tolerance:.2e}"
        assert float(postfix["|Δ|/tol"]) <= 1.0
        assert progress_bar.closed

    def test_combines_absolute_and_relative_tolerances(
        self, progress_bar_factory: _ProgressBarFactory
    ) -> None:
        """The displayed tolerance matches both configured contributions."""
        observations = _make_observations()
        prior = _make_prior()
        initial = initialize_gfa_variational_state(
            observations, prior, generator=_make_generator()
        )
        # At iteration four, the improvement from iterations two to three is
        # the scale multiplied by the relative tolerance.
        reference = CAVI(max_iterations=4, relative_tolerance=0.0).solve(
            observations, prior, initial=initial
        )
        third_change = abs(
            (reference.history.elbo[3] - reference.history.elbo[2]).item()
        )
        absolute_tolerance = 0.1 * third_change
        relative_tolerance = 0.25

        CAVI(
            max_iterations=4,
            relative_tolerance=relative_tolerance,
            absolute_tolerance=absolute_tolerance,
        ).solve(
            observations,
            prior,
            initial=initial,
            callbacks=(ProgressCallback(),),
        )

        postfix = progress_bar_factory.progress_bars[0].postfixes[-1]
        expected_tolerance = absolute_tolerance + relative_tolerance * third_change
        assert postfix["tol"] == f"{expected_tolerance:.2e}"

    def test_interrupt_advances_missed_iteration_and_closes(
        self, progress_bar_factory: _ProgressBarFactory
    ) -> None:
        """Interrupt cleanup reflects progress missed due to callback order."""
        with pytest.raises(KeyboardInterrupt):
            CAVI(max_iterations=3).solve(
                _make_observations(),
                _make_prior(),
                generator=_make_generator(),
                callbacks=(_InterruptAfterFirstIteration(), ProgressCallback()),
            )

        progress_bar = progress_bar_factory.progress_bars[0]
        # The interrupting callback ran first, so ProgressCallback catches up in
        # its interrupt hook before closing the bar.
        assert progress_bar.updates == [1]
        assert progress_bar.postfixes[-1]["convergence"] == "warmup 1/2"
        assert progress_bar.closed


def test_rejects_non_string_description() -> None:
    """The progress-bar description must be a string."""
    with pytest.raises(TypeError, match="description must be a string"):
        ProgressCallback(description=1)  # type: ignore[arg-type]
