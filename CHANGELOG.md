# Changelog

All notable changes to this project will be documented here.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Python 3.15 support
- `GroupLayout` for describing contiguous groups of observed features
- Batched prior and posterior sampling, together with reproducible group factor
  analysis (GFA) simulation using structured loading masks, group-specific
  signal-to-noise ratios, and reusable simulation recipes
- Analysis of loading energy, shared and total variance, signal-to-noise ratio,
  dimensionality, and group-pair structure
- Conditional group prediction, leave-group-out prediction, and predictive metrics
- Fitted-model compaction based on dimensionality analysis
- Autograd-compatible Gaussian observation, static latent-state, and GFA inference
  components for use in differentiable PyTorch workflows
- Loading and dimensionality visualizations

### Changed

- Rebuilt the GFA workflow around PyTorch tensors, including coordinate-ascent
  variational inference (CAVI), posterior inference, simulation, callbacks, and
  SafeTensors persistence
- GFA fitting now provides warm starts, convergence histories, interrupt-safe
  continuation, progress reporting, structured logging, and periodic checkpoints
- Simplified GFA construction around `GFAModel`, `GroupLayout`, and explicit prior
  customization through `GFAModel.from_prior()`
- Reorganized GFA functionality into focused model, fitting, simulation, analysis,
  prediction, callback, and plotting namespaces
- Rewrote the GFA examples to cover simulation, fitting, posterior uncertainty, and
  reproducible persistence workflows through the public PyTorch API
- Reduced the runtime dependency set by moving SciPy to the test and benchmark
  environments
- Added PyTorch 2.14 or newer as a runtime dependency
- Raised the minimum supported Python version from 3.10 to 3.11.5
- Changed the project license from the MIT License to the Apache License 2.0

### Removed

- Legacy NumPy GFA configuration, inference, tracking, simulation, and model APIs
- Legacy NumPy data containers, probabilistic objects, fitting infrastructure, and
  unimplemented mDLAG placeholders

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

[Unreleased]: https://github.com/egokcen/latents/compare/v0.0.5...HEAD
[0.0.5]: https://github.com/egokcen/latents/compare/v0.0.4...v0.0.5
[0.0.4]: https://github.com/egokcen/latents/compare/v0.0.3...v0.0.4
[0.0.3]: https://github.com/egokcen/latents/compare/v0.0.2...v0.0.3
[0.0.2]: https://github.com/egokcen/latents/releases/tag/v0.0.2
