"""Test group factor analysis simulation."""

from dataclasses import replace

import pytest
import torch

from latents.data import GroupLayout
from latents.gfa.simulation import (
    GFASimulationConfiguration,
    GFASimulationResult,
    simulate,
)
from latents.observation.gaussian import (
    BayesianGaussianObservationPrior,
    BayesianGaussianObservationSample,
    GaussianObservationParams,
)


def _make_prior(
    *,
    group_layout: GroupLayout | None = None,
    latent_dim: int = 2,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str = "cpu",
) -> BayesianGaussianObservationPrior:
    """Construct a homogeneous observation prior for contract tests."""
    if group_layout is None:
        group_layout = GroupLayout((2, 1))
    return BayesianGaussianObservationPrior.homogeneous(
        group_layout,
        latent_dim,
        ard_shape=2.0,
        ard_rate=3.0,
        offset_precision=4.0,
        noise_precision_shape=5.0,
        noise_precision_rate=6.0,
        dtype=dtype,
        device=device,
    )


def _make_differentiable_prior() -> BayesianGaussianObservationPrior:
    """Construct a prior whose floating-point tensors are autograd leaves."""
    prior = _make_prior()
    return BayesianGaussianObservationPrior(
        group_layout=prior.group_layout,
        ard_shape=prior.ard_shape.requires_grad_(),
        ard_rate=prior.ard_rate.requires_grad_(),
        offset_precision=prior.offset_precision.requires_grad_(),
        noise_precision_shape=prior.noise_precision_shape.requires_grad_(),
        noise_precision_rate=prior.noise_precision_rate.requires_grad_(),
        loading_mask=prior.loading_mask,
    )


def _make_observation_parameters(
    prior: BayesianGaussianObservationPrior,
    sample_shape: torch.Size | tuple[int, ...] = (),
    *,
    loading: torch.Tensor | None = None,
) -> BayesianGaussianObservationSample:
    """Construct deterministic observation parameters matching a prior."""
    tensor_options = {
        "dtype": prior.ard_shape.dtype,
        "device": prior.ard_shape.device,
    }
    if loading is None:
        loading = torch.ones(
            *sample_shape,
            prior.observation_dim,
            prior.latent_dim,
            **tensor_options,
        )
    return BayesianGaussianObservationSample(
        group_layout=prior.group_layout,
        params=GaussianObservationParams(
            loading=loading,
            offset=torch.zeros(
                *sample_shape,
                prior.observation_dim,
                **tensor_options,
            ),
            noise_precision=torch.ones(
                *sample_shape,
                prior.observation_dim,
                **tensor_options,
            ),
        ),
        ard=torch.ones(
            *sample_shape,
            prior.group_layout.n_groups,
            prior.latent_dim,
            **tensor_options,
        ),
        loading_mask=prior.loading_mask,
    )


def _make_result(
    *,
    sample_shape: tuple[int, ...] = (),
    signal_to_noise_ratio: float | torch.Tensor | None = None,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str = "cpu",
) -> GFASimulationResult:
    """Construct a coherent simulation result for focused validation tests."""
    configuration = GFASimulationConfiguration(
        n_samples=5,
        sample_shape=sample_shape,
        signal_to_noise_ratio=signal_to_noise_ratio,
        seed=7,
    )
    prior = _make_prior(dtype=dtype, device=device)
    return GFASimulationResult(
        configuration=configuration,
        prior=prior,
        observation_parameters=_make_observation_parameters(
            prior,
            configuration.sample_shape,
        ),
        latent_variables=torch.zeros(
            *configuration.sample_shape,
            configuration.n_samples,
            prior.latent_dim,
            dtype=dtype,
            device=device,
        ),
        observations=torch.zeros(
            *configuration.sample_shape,
            configuration.n_samples,
            prior.observation_dim,
            dtype=dtype,
            device=device,
        ),
    )


def _groupwise_signal_to_noise_ratio(
    sample: BayesianGaussianObservationSample,
) -> torch.Tensor:
    """Compute realized groupwise signal-to-noise ratios independently."""
    # Each reduction removes the group's observation and latent dimensions while
    # preserving any leading parameter-draw dimensions.
    # loading group: (*batch_shape, group_dim, latent_dim)
    #     -> signal energy: (*batch_shape,)
    signal_energy = torch.stack(
        tuple(
            sample.params.loading[..., group_slice, :].square().sum(dim=(-2, -1))
            for group_slice in sample.group_layout.slices
        ),
        dim=-1,
    )
    # noise precision group: (*batch_shape, group_dim)
    #     -> noise variance: (*batch_shape,)
    noise_variance = torch.stack(
        tuple(
            sample.params.noise_precision[..., group_slice].reciprocal().sum(dim=-1)
            for group_slice in sample.group_layout.slices
        ),
        dim=-1,
    )
    return signal_energy / noise_variance


class TestGFASimulationConfiguration:
    """Tests for simulation design and reproducibility settings."""

    @pytest.mark.parametrize("sample_shape", [(), (4,), (2, 3), torch.Size((5,))])
    def test_normalizes_supported_sample_shapes(
        self,
        sample_shape: tuple[int, ...] | torch.Size,
    ) -> None:
        """Supported dataset batch dimensions are stored as a torch.Size."""
        configuration = GFASimulationConfiguration(
            n_samples=10,
            sample_shape=sample_shape,
            seed=3,
        )

        assert configuration.sample_shape == torch.Size(sample_shape)
        assert isinstance(configuration.sample_shape, torch.Size)

    @pytest.mark.parametrize(
        "target",
        [
            None,
            5.0,
            torch.tensor(5.0),
            torch.tensor([2.0, 5.0]),
            torch.ones(2, 3, 4),
        ],
    )
    def test_accepts_supported_signal_to_noise_ratio_forms(
        self,
        target: float | torch.Tensor | None,
    ) -> None:
        """Signal-to-noise ratio targets support every documented form."""
        configuration = GFASimulationConfiguration(
            n_samples=10,
            sample_shape=(2, 3),
            signal_to_noise_ratio=target,
        )

        assert configuration.signal_to_noise_ratio is target

    def test_uses_identity_equality(self) -> None:
        """Equivalent configurations compare by identity."""
        configuration = GFASimulationConfiguration(n_samples=10)

        assert configuration == configuration
        assert configuration != GFASimulationConfiguration(n_samples=10)

    @pytest.mark.parametrize("n_samples", [3.0, True])
    def test_rejects_noninteger_sample_count(self, n_samples: object) -> None:
        """The number of data samples must be an integer."""
        with pytest.raises(TypeError, match="n_samples must be an integer"):
            GFASimulationConfiguration(n_samples=n_samples)  # type: ignore[arg-type]

    @pytest.mark.parametrize("n_samples", [0, -1])
    def test_rejects_nonpositive_sample_count(self, n_samples: int) -> None:
        """Every simulated dataset must contain data samples."""
        with pytest.raises(ValueError, match="n_samples must be positive"):
            GFASimulationConfiguration(n_samples=n_samples)

    def test_rejects_non_shape_sequence(self) -> None:
        """Dataset batch dimensions use an immutable shape sequence."""
        with pytest.raises(TypeError, match=r"tuple or torch\.Size"):
            GFASimulationConfiguration(n_samples=5, sample_shape=[2, 3])  # type: ignore[arg-type]

    @pytest.mark.parametrize("sample_shape", [(2.0,), (True,)])
    def test_rejects_noninteger_sample_shape(
        self,
        sample_shape: tuple[object, ...],
    ) -> None:
        """Every dataset batch dimension must be an integer."""
        with pytest.raises(TypeError, match="contain only integers"):
            GFASimulationConfiguration(
                n_samples=5,
                sample_shape=sample_shape,  # type: ignore[arg-type]
            )

    def test_rejects_negative_sample_shape(self) -> None:
        """Dataset batch dimensions cannot be negative."""
        with pytest.raises(ValueError, match="must be nonnegative"):
            GFASimulationConfiguration(n_samples=5, sample_shape=(2, -1))

    @pytest.mark.parametrize("target", [5, [5.0]])
    def test_rejects_invalid_signal_to_noise_ratio_type(
        self,
        target: object,
    ) -> None:
        """Signal-to-noise ratio targets must use a documented value type."""
        with pytest.raises(TypeError, match=r"float, torch\.Tensor, or None"):
            GFASimulationConfiguration(
                n_samples=5,
                signal_to_noise_ratio=target,  # type: ignore[arg-type]
            )

    @pytest.mark.parametrize("target", [0.0, -1.0, float("inf"), float("nan")])
    def test_rejects_invalid_float_signal_to_noise_ratio(self, target: float) -> None:
        """Python float signal-to-noise ratios must be positive and finite."""
        with pytest.raises(ValueError, match="positive and finite"):
            GFASimulationConfiguration(
                n_samples=5,
                signal_to_noise_ratio=target,
            )

    def test_rejects_nonfloating_tensor_signal_to_noise_ratio(self) -> None:
        """Tensor signal-to-noise ratio targets must use a floating-point dtype."""
        with pytest.raises(TypeError, match="floating-point tensor"):
            GFASimulationConfiguration(
                n_samples=5,
                signal_to_noise_ratio=torch.ones(2, dtype=torch.int64),
            )

    @pytest.mark.parametrize("shape", [(0,), (2, 3), (3, 2, 4)])
    def test_rejects_incompatible_signal_to_noise_ratio_shape(
        self,
        shape: tuple[int, ...],
    ) -> None:
        """Tensor signal-to-noise ratio targets use the documented shapes."""
        with pytest.raises(ValueError, match="signal_to_noise_ratio must have shape"):
            GFASimulationConfiguration(
                n_samples=5,
                sample_shape=(2, 3),
                signal_to_noise_ratio=torch.ones(shape),
            )

    @pytest.mark.parametrize("seed", [3.0, True])
    def test_rejects_noninteger_seed(self, seed: object) -> None:
        """A reproducibility seed must be an integer or absent."""
        with pytest.raises(TypeError, match="seed must be an integer or None"):
            GFASimulationConfiguration(n_samples=5, seed=seed)  # type: ignore[arg-type]

    def test_rejects_negative_seed(self) -> None:
        """A reproducibility seed cannot be negative."""
        with pytest.raises(ValueError, match="seed must be nonnegative"):
            GFASimulationConfiguration(n_samples=5, seed=-1)


class TestGFASimulationResult:
    """Tests for complete simulation outputs."""

    @pytest.mark.parametrize("sample_shape", [(), (4,), (2, 3)])
    def test_preserves_coherent_fields(
        self,
        sample_shape: tuple[int, ...],
    ) -> None:
        """A result stores coherent simulation objects without copying them."""
        result = _make_result(sample_shape=sample_shape)

        assert result.configuration.sample_shape == torch.Size(sample_shape)
        assert result.observation_parameters.batch_shape == torch.Size(sample_shape)
        assert result.latent_variables.shape == (*sample_shape, 5, 2)
        assert result.observations.shape == (*sample_shape, 5, 3)

    def test_preserves_tensor_identity_and_autograd(self) -> None:
        """Result construction neither copies tensors nor breaks their graphs."""
        configuration = GFASimulationConfiguration(n_samples=5)
        prior = _make_prior()
        loading_input = torch.ones(
            prior.observation_dim,
            prior.latent_dim,
            dtype=torch.float64,
            requires_grad=True,
        )
        observation_parameters = _make_observation_parameters(
            prior,
            loading=2.0 * loading_input,
        )
        latent_input = torch.ones(5, 2, dtype=torch.float64, requires_grad=True)
        observation_input = torch.ones(5, 3, dtype=torch.float64, requires_grad=True)
        latent_variables = 3.0 * latent_input
        observations = 4.0 * observation_input

        result = GFASimulationResult(
            configuration=configuration,
            prior=prior,
            observation_parameters=observation_parameters,
            latent_variables=latent_variables,
            observations=observations,
        )
        gradients = torch.autograd.grad(
            result.observation_parameters.params.loading.sum()
            + result.latent_variables.sum()
            + result.observations.sum(),
            (loading_input, latent_input, observation_input),
        )

        assert result.observation_parameters is observation_parameters
        assert result.latent_variables is latent_variables
        assert result.observations is observations
        assert all(torch.count_nonzero(gradient) > 0 for gradient in gradients)

    def test_accepts_compatible_tensor_signal_to_noise_ratio(self) -> None:
        """A tensor signal-to-noise ratio may vary by dataset and group."""
        target = torch.ones(2, 3, 2, dtype=torch.float64)

        result = _make_result(
            sample_shape=(2, 3),
            signal_to_noise_ratio=target,
        )

        assert result.configuration.signal_to_noise_ratio is target

    @pytest.mark.parametrize(
        ("field", "value", "match"),
        [
            ("configuration", object(), "GFASimulationConfiguration"),
            ("prior", object(), "BayesianGaussianObservationPrior"),
            (
                "observation_parameters",
                object(),
                "BayesianGaussianObservationSample",
            ),
            ("latent_variables", object(), r"latent_variables must be a torch\.Tensor"),
            ("observations", object(), r"observations must be a torch\.Tensor"),
        ],
    )
    def test_rejects_invalid_field_types(
        self,
        field: str,
        value: object,
        match: str,
    ) -> None:
        """Every result field must use its documented value type."""
        result = _make_result()
        fields = {
            "configuration": result.configuration,
            "prior": result.prior,
            "observation_parameters": result.observation_parameters,
            "latent_variables": result.latent_variables,
            "observations": result.observations,
        }
        fields[field] = value

        with pytest.raises(TypeError, match=match):
            GFASimulationResult(**fields)  # type: ignore[arg-type]

    @pytest.mark.parametrize("field", ["latent_variables", "observations"])
    def test_rejects_nonfloating_data_tensors(self, field: str) -> None:
        """Latent variables and observations must use floating-point dtypes."""
        result = _make_result()
        fields = {
            "configuration": result.configuration,
            "prior": result.prior,
            "observation_parameters": result.observation_parameters,
            "latent_variables": result.latent_variables,
            "observations": result.observations,
        }
        fields[field] = fields[field].to(torch.int64)

        with pytest.raises(TypeError, match=f"{field} must be a floating-point tensor"):
            GFASimulationResult(**fields)

    def test_rejects_incompatible_observation_parameter_layout(self) -> None:
        """Sampled parameters must follow the generating prior's group layout."""
        result = _make_result()
        other_prior = _make_prior(group_layout=GroupLayout((1, 2)))
        observation_parameters = _make_observation_parameters(other_prior)

        with pytest.raises(ValueError, match="same group layout"):
            GFASimulationResult(
                configuration=result.configuration,
                prior=result.prior,
                observation_parameters=observation_parameters,
                latent_variables=result.latent_variables,
                observations=result.observations,
            )

    def test_rejects_incompatible_observation_parameter_latent_dimension(self) -> None:
        """Sampled parameters and their prior must share latent dimensionality."""
        result = _make_result()
        other_prior = _make_prior(latent_dim=3)
        observation_parameters = _make_observation_parameters(other_prior)

        with pytest.raises(ValueError, match="same latent dimension"):
            GFASimulationResult(
                configuration=result.configuration,
                prior=result.prior,
                observation_parameters=observation_parameters,
                latent_variables=result.latent_variables,
                observations=result.observations,
            )

    def test_rejects_incompatible_parameter_batch_shape(self) -> None:
        """Parameter draws must follow the configured dataset batch shape."""
        result = _make_result(sample_shape=(2,))
        observation_parameters = _make_observation_parameters(result.prior)

        with pytest.raises(ValueError, match="batch shape sample_shape"):
            GFASimulationResult(
                configuration=result.configuration,
                prior=result.prior,
                observation_parameters=observation_parameters,
                latent_variables=result.latent_variables,
                observations=result.observations,
            )

    @pytest.mark.parametrize(
        ("field", "shape", "match"),
        [
            ("latent_variables", (2, 5, 3), r"latent_variables must have shape"),
            ("observations", (2, 5, 2), r"observations must have shape"),
        ],
    )
    def test_rejects_incompatible_data_shape(
        self,
        field: str,
        shape: tuple[int, ...],
        match: str,
    ) -> None:
        """Data tensors must follow configured batches and model dimensions."""
        result = _make_result(sample_shape=(2,))
        fields = {
            "configuration": result.configuration,
            "prior": result.prior,
            "observation_parameters": result.observation_parameters,
            "latent_variables": result.latent_variables,
            "observations": result.observations,
        }
        fields[field] = torch.zeros(shape, dtype=torch.float64)

        with pytest.raises(ValueError, match=match):
            GFASimulationResult(**fields)

    @pytest.mark.parametrize(
        "field",
        ["observation_parameters", "latent_variables", "observations"],
    )
    def test_rejects_mismatched_dtype(self, field: str) -> None:
        """Every simulated tensor must share the generating prior's dtype."""
        result = _make_result(dtype=torch.float64)
        fields = {
            "configuration": result.configuration,
            "prior": result.prior,
            "observation_parameters": result.observation_parameters,
            "latent_variables": result.latent_variables,
            "observations": result.observations,
        }
        if field == "observation_parameters":
            fields[field] = _make_observation_parameters(
                _make_prior(dtype=torch.float32)
            )
        else:
            fields[field] = fields[field].to(torch.float32)

        with pytest.raises(ValueError, match="identical dtypes"):
            GFASimulationResult(**fields)  # type: ignore[arg-type]

    @pytest.mark.parametrize(
        "field",
        ["observation_parameters", "latent_variables", "observations"],
    )
    def test_rejects_mismatched_device(self, field: str) -> None:
        """Every simulated tensor must share the generating prior's device."""
        result = _make_result()
        fields = {
            "configuration": result.configuration,
            "prior": result.prior,
            "observation_parameters": result.observation_parameters,
            "latent_variables": result.latent_variables,
            "observations": result.observations,
        }
        if field == "observation_parameters":
            fields[field] = _make_observation_parameters(_make_prior(device="meta"))
        else:
            fields[field] = fields[field].to("meta")

        with pytest.raises(ValueError, match="same device"):
            GFASimulationResult(**fields)  # type: ignore[arg-type]

    def test_rejects_signal_to_noise_ratio_with_wrong_group_count(self) -> None:
        """A tensor signal-to-noise ratio must cover every observation group."""
        with pytest.raises(ValueError, match="final dimension n_groups"):
            _make_result(signal_to_noise_ratio=torch.ones(3, dtype=torch.float64))

    @pytest.mark.parametrize(
        ("target", "match"),
        [
            (torch.ones(2, dtype=torch.float32), "identical dtypes"),
            (torch.ones(2, dtype=torch.float64, device="meta"), "same device"),
        ],
    )
    def test_rejects_incompatible_signal_to_noise_ratio_tensor(
        self,
        target: torch.Tensor,
        match: str,
    ) -> None:
        """Tensor signal-to-noise ratios must match the prior dtype and device."""
        with pytest.raises(ValueError, match=match):
            _make_result(signal_to_noise_ratio=target)


class TestSimulate:
    """Integration tests for complete group factor analysis simulations."""

    def test_returns_complete_unbatched_simulation(self) -> None:
        """A simulation combines its inputs with feature-last sampled tensors."""
        configuration = GFASimulationConfiguration(n_samples=7)
        prior = _make_prior(dtype=torch.float32)

        result = simulate(configuration, prior)

        assert result.configuration is configuration
        assert result.prior is prior
        assert result.observation_parameters.batch_shape == torch.Size()
        assert result.latent_variables.shape == (7, 2)
        assert result.observations.shape == (7, 3)
        assert result.observations.dtype == torch.float32
        assert result.observations.device == prior.ard_shape.device

    def test_propagates_dataset_batch_shape(self) -> None:
        """Every independent dataset dimension leads each sampled output."""
        configuration = GFASimulationConfiguration(
            n_samples=7,
            sample_shape=(2, 3),
            seed=11,
        )
        prior = _make_prior()

        result = simulate(configuration, prior)

        assert result.observation_parameters.batch_shape == torch.Size((2, 3))
        assert result.latent_variables.shape == (2, 3, 7, 2)
        assert result.observations.shape == (2, 3, 7, 3)

    def test_applies_groupwise_signal_to_noise_ratio(self) -> None:
        """The configured groupwise ratios reach the sampled parameter values."""
        signal_to_noise_ratio = torch.tensor([2.0, 5.0], dtype=torch.float64)
        configuration = GFASimulationConfiguration(
            n_samples=7,
            signal_to_noise_ratio=signal_to_noise_ratio,
            seed=11,
        )

        result = simulate(configuration, _make_prior())

        torch.testing.assert_close(
            _groupwise_signal_to_noise_ratio(result.observation_parameters),
            signal_to_noise_ratio,
        )

    @pytest.mark.parametrize(
        "target", [1.0, torch.tensor([2.0, 5.0], dtype=torch.float64)]
    )
    def test_rejects_signal_to_noise_ratio_for_fully_masked_group(
        self, target: float | torch.Tensor
    ) -> None:
        """A group with no active loadings cannot reach a positive target."""
        prior = replace(
            _make_prior(), loading_mask=torch.tensor([[True, False], [False, False]])
        )
        configuration = GFASimulationConfiguration(
            n_samples=7, signal_to_noise_ratio=target, seed=11
        )

        with pytest.raises(ValueError, match="at least one active loading"):
            simulate(configuration, prior)

    def test_incompatible_target_does_not_advance_global_generator(self) -> None:
        """Reject a target with the wrong group count before sampling parameters."""
        configuration = GFASimulationConfiguration(
            n_samples=7, signal_to_noise_ratio=torch.ones(3, dtype=torch.float64)
        )
        prior = _make_prior()

        # Restore the default CPU generator even if simulation draws before failing.
        with torch.random.fork_rng(devices=[]):
            before = torch.random.get_rng_state()
            with pytest.raises(ValueError, match="final dimension n_groups"):
                simulate(configuration, prior)
            assert torch.equal(torch.random.get_rng_state(), before)

    def test_fully_masked_group_preserves_prior_noise(self) -> None:
        """A fully masked group can be simulated with noise drawn from the prior."""
        prior = replace(
            _make_prior(), loading_mask=torch.tensor([[True, False], [False, False]])
        )
        configuration = GFASimulationConfiguration(n_samples=7, seed=11)
        expected = prior.sample(generator=torch.Generator().manual_seed(11))

        result = simulate(configuration, prior)

        params = result.observation_parameters.params
        masked_group = prior.group_layout.slices[1]
        assert torch.count_nonzero(params.loading[masked_group]) == 0
        torch.testing.assert_close(
            params.noise_precision, expected.params.noise_precision, rtol=0, atol=0
        )

    def test_fixed_seed_reproduces_complete_simulation(self) -> None:
        """Equivalent seeded calls reproduce every sampled tensor."""
        configuration = GFASimulationConfiguration(
            n_samples=7,
            sample_shape=(2,),
            seed=11,
        )
        prior = _make_prior()

        first = simulate(configuration, prior)
        second = simulate(configuration, prior)

        tensor_pairs = (
            (
                first.observation_parameters.params.loading,
                second.observation_parameters.params.loading,
            ),
            (
                first.observation_parameters.params.offset,
                second.observation_parameters.params.offset,
            ),
            (
                first.observation_parameters.params.noise_precision,
                second.observation_parameters.params.noise_precision,
            ),
            (first.observation_parameters.ard, second.observation_parameters.ard),
            (first.latent_variables, second.latent_variables),
            (first.observations, second.observations),
        )
        for first_tensor, second_tensor in tensor_pairs:
            torch.testing.assert_close(first_tensor, second_tensor, rtol=0, atol=0)

    def test_fixed_seed_does_not_advance_global_generator(self) -> None:
        """A configured seed isolates simulation from global random state."""
        global_state = torch.random.get_rng_state()
        try:
            simulate(
                GFASimulationConfiguration(n_samples=7, seed=11),
                _make_prior(),
            )

            torch.testing.assert_close(
                torch.random.get_rng_state(),
                global_state,
                rtol=0,
                atol=0,
            )
        finally:
            # Preserve test isolation if the assertion exposes a regression.
            torch.random.set_rng_state(global_state)

    def test_preserves_structural_loading_zeros(self) -> None:
        """Partially masked groups retain their zeros when adjusting noise."""
        prior = replace(
            _make_prior(), loading_mask=torch.tensor([[True, False], [False, True]])
        )

        result = simulate(
            GFASimulationConfiguration(n_samples=7, signal_to_noise_ratio=1.0, seed=11),
            prior,
        )
        observation_mask = result.observation_parameters.observation_loading_mask

        assert (
            torch.count_nonzero(
                result.observation_parameters.params.loading[~observation_mask]
            )
            == 0
        )

    def test_ordinary_simulation_disables_gradient_tracking(self) -> None:
        """Ordinary simulation detaches prior and signal-to-noise ratio inputs."""
        prior = _make_differentiable_prior()
        signal_to_noise_ratio = torch.tensor(
            [2.0, 5.0],
            dtype=torch.float64,
            requires_grad=True,
        )
        configuration = GFASimulationConfiguration(
            n_samples=7,
            signal_to_noise_ratio=signal_to_noise_ratio,
            seed=11,
        )

        result = simulate(configuration, prior)

        assert not result.observation_parameters.params.loading.requires_grad
        assert not result.observation_parameters.params.offset.requires_grad
        assert not result.observation_parameters.params.noise_precision.requires_grad
        assert not result.observation_parameters.ard.requires_grad
        assert not result.latent_variables.requires_grad
        assert not result.observations.requires_grad

    def test_reparameterized_simulation_preserves_prior_gradients(self) -> None:
        """Observation draws remain differentiable to active hyperparameters."""
        prior = _make_differentiable_prior()

        result = simulate(
            GFASimulationConfiguration(n_samples=7, seed=11),
            prior,
            reparameterized=True,
        )
        hyperparameters = (
            prior.ard_shape,
            prior.ard_rate,
            prior.offset_precision,
            prior.noise_precision_shape,
            prior.noise_precision_rate,
        )
        gradients = torch.autograd.grad(
            result.observations.square().sum(),
            hyperparameters,
        )

        assert all(torch.isfinite(gradient).all() for gradient in gradients)
        assert all(torch.count_nonzero(gradient) > 0 for gradient in gradients)
