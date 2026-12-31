# Changelog

All notable changes to this project will be documented here.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.0.6] - 2026-12-31

**Breaking changes for v0.0.5 users.** Group factor analysis (GFA) now uses
PyTorch. Models, checkpoints, simulation results, and recipes saved with
v0.0.5 cannot be loaded in this release. Keep a v0.0.5 environment if you
need to read those files.

### Added

- Python 3.15 support
- GPU support and optional compilation of GFA fitting iterations with `torch.compile`
- Automatic differentiation through individual posterior updates, latent inference,
  and reparameterized sampling
- Batched sampling from priors and posteriors, including simulation of multiple
  datasets in one call
- `predict_group()` and `predict_leave_group_out()` for obtaining predictions directly
- Plots of loading matrices and structural loading masks

### Changed

- Replaced `ObsStatic` with PyTorch tensors of shape `(n_samples, observation_dim)`.
  Transpose v0.0.5 observation arrays before converting them to tensors.
- Replaced `GFAFitConfig` with separate model and solver settings. Construct the
  model with `GFAModel(group_layout=(4, 6), latent_dim=3)`, for example. Pass a
  `CAVI` solver to `fit()` to customize coordinate ascent variational inference.
- `model.fit()` updates the model and now returns a `GFAFitResult` containing the
  training latent posterior and fit diagnostics. Use `model.posterior()` to infer
  latent variables for new observations.
- Fitting now keeps the latent dimensionality fixed. After fitting, use
  `analyze_dimensionality()` and `model.compact()` to create a smaller model
  retaining only latent variables significant in at least one group.
- Dimensionality analysis now uses expected loading energy and expected noise
  variance by default. Values equal to the significance thresholds now qualify.
- Replaced `GFASimConfig` with `GFASimulationConfiguration`. Simulation now
  preserves the noise precisions drawn from the prior by default. Set
  `signal_to_noise_ratio=1.0` to use the previous target.
- Raised the minimum Python version from 3.10 to 3.11.5. Latents now requires
  PyTorch 2.14 or later. SciPy is only needed for tests and benchmarks.
- Changed the license from MIT to Apache 2.0

### Removed

- The NumPy implementation and the unimplemented `latents.mdlag` package

### Security

- Updated Docutils to 0.23.2 to address vulnerabilities in documentation builds.
  The documentation toolchain now requires Python 3.13 or later.

## [0.0.5] - 2026-03-06

### Added

- Documentation hosted on [Read the Docs](https://latents.readthedocs.io), including an
  interactive example gallery and benchmark results
- Python 3.14 support
- An `observation/` subpackage with hyperpriors, priors that support `sample()`,
  posterior distributions, and realization containers
- A `state/` subpackage with `LatentsPriorStatic`, `LatentsPosteriorStatic`, and
  `LatentsRealization`; static latent posteriors support sampling and posterior means
- A `plotting/` subpackage with `hinton_diagram()`, `plot_dimensionalities()`,
  `plot_var_exp()`, and pairwise plotting functions
- `GFAFitConfig` and `GFASimConfig` frozen dataclasses for immutable configuration
- `GFASimulationResult` for bundling simulation outputs, with functions for saving and
  loading simulation results and recipes
- Model-fitting callbacks for progress reporting, structured logging, and periodic
  checkpoints
- `GFAModel.recompute_latents()` and `GFAModel.recompute_loadings()` for restoring
  cleared parameters after loading saved models

### Changed

- Reorganized `observation_model/` as `observation/` and `latents.data`,
  `state_model/` as `state/`, `plotting.py` as `plotting/`, and shared utilities as
  `_internal/`
- Reduced temporary allocations in the GFA fitting loop with `np.einsum` and reused
  intermediate arrays; across the benchmarked problem sizes, these changes reduced
  per-iteration runtime by 10–65%
- Changed the GFA coordinate-update order so latent variables are updated last,
  allowing saved observation parameters to reconstruct the latent posterior exactly;
  `resume_fit()` and `compute_lower_bound()` now work when `save_x=False`
- Changed `simulate()` to accept `config` and `hyperprior` and return a
  `GFASimulationResult`
- Methods with `in_place=True` now return `self` instead of `None`
- `random_seed` now accepts `int | Sequence[int] | None` for structured seeding in
  parallel experiments
- Raised the minimum supported Python version from 3.9 to 3.10

### Removed

- `pandas` dependency
- `GFAFitArgs`, replaced by `GFAFitConfig`
- `HyperPriorParams`, replaced by `ObsParamsHyperPrior`
- `StateParamsStatic`, absorbed into `LatentsPosteriorStatic`
- `verbose` parameter from fitting config (use `ProgressCallback` instead)
- `notebook` optional extra; install Jupyter separately if needed

## [0.0.4] - 2024-10-31

### Added

- Delayed latents across multiple groups (mDLAG) module shell
- Contributing guide and community documentation
- Code of conduct based on Contributor Covenant 2.1
- Issue templates and pull request template
- GitHub Actions workflows for testing and documentation

### Changed

- Refactored package structure for extensibility

## [0.0.3] - 2024-02-16

### Added

- Group factor analysis (GFA) implementation
- Initial documentation and Sphinx setup
- Unit tests for GFA module

## [0.0.2] - 2024-02-15

### Added

- Initial project structure
- Package scaffolding with setuptools

[Unreleased]: https://github.com/egokcen/latents/compare/v0.0.6...HEAD
[0.0.6]: https://github.com/egokcen/latents/compare/v0.0.5...v0.0.6
[0.0.5]: https://github.com/egokcen/latents/compare/v0.0.4...v0.0.5
[0.0.4]: https://github.com/egokcen/latents/compare/v0.0.3...v0.0.4
[0.0.3]: https://github.com/egokcen/latents/compare/v0.0.2...v0.0.3
[0.0.2]: https://github.com/egokcen/latents/releases/tag/v0.0.2
