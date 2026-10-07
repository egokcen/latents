# Changelog

All notable changes to this project will be documented here.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Eager GFA CAVI solver with warm starts, convergence history, and variance bounds

- PyTorch as a runtime dependency for the native tensor implementation
- `GroupLayout` for validated feature-last tensor grouping
- `DiagonalGaussianPosterior` for independent Gaussian posterior statistics
- `FullCovarianceGaussianPosterior` for Gaussian covariance statistics
- `GammaPosterior` for reusable Gamma posterior parameters and statistics
- `GaussianObservationParams` for concrete linear-Gaussian model parameters
- Conditional Gaussian observation likelihoods backed by PyTorch distributions
- Homogeneous and structured Bayesian Gaussian observation priors
- `GaussianLoadingPosterior` with exact structural loading masks
- `BayesianGaussianObservationPosterior` for composed parameter posteriors
- `StaticLatentPosterior` for feature-last static latent-state posteriors
- `GFAVariationalState` for complete Group Factor Analysis variational iterates
- Functional Group Factor Analysis update for static latent posteriors
- Functional Group Factor Analysis update for masked loading posteriors
- Functional Group Factor Analysis update for Automatic Relevance Determination
- Functional Group Factor Analysis update for observation offsets
- Functional Group Factor Analysis update for observation-noise precisions
- Differentiable minimum-private-variance constraint for GFA inference
- Pure complete Group Factor Analysis coordinate update cycle
- Differentiable evidence lower bound for Group Factor Analysis
- Moment-balanced variational initialization for Group Factor Analysis

### Changed

- Replaced the legacy NumPy GFA workflow with the PyTorch model, fitting,
  analysis, prediction, simulation, callback, and persistence interfaces
- Reorganized GFA model and simulation implementations into focused public
  subpackages, with `GFAModel` as the sole `latents.gfa` convenience export
- Narrowed shared data, observation, and state namespaces to implemented PyTorch
  components
- Raise the minimum supported Python version to 3.11.5 to support security updates

### Removed

- Legacy NumPy GFA configuration, inference, tracking, simulation, and model APIs
- Legacy NumPy data containers, probabilistic objects, fitting infrastructure, and
  unimplemented mDLAG placeholders

### Fixed

- Saved models and simulations no longer silently corrupt non-contiguous arrays. safetensors 0.8.0 serializes directly from the array buffer and ignores strides, so F-contiguous arrays (produced by ARD pruning during fitting) were written in the wrong element order and loaded back transposed. All arrays are now normalized to C-contiguous before writing.

### Security

- Update Docutils to 0.23.2 to fix vulnerabilities in image and include directives.
  Documentation builds now require Python 3.13 or later. Latents still supports
  Python 3.11.5 and later.

## [0.0.5] - 2026-03-06

### Added

- Documentation hosted on [Read the Docs](https://latents.readthedocs.io) with interactive examples gallery and benchmark results
- Python 3.14 support
- `observation/` subpackage with full probabilistic hierarchy: hyperpriors, priors with `sample()` methods, posterior classes, and realization containers
- `state/` subpackage with probabilistic hierarchy: `LatentsPriorStatic`, `LatentsPosteriorStatic` with `sample()` and `posterior_mean`, and `LatentsRealization`
- `plotting/` subpackage: `hinton_diagram()` for matrix visualization, `plot_dimensionalities()`, `plot_var_exp()`, and pair-plot variants for observation model results
- `GFAFitConfig` and `GFASimConfig` frozen dataclasses for immutable configuration
- `GFASimulationResult` dataclass bundling simulation outputs with persistence functions (`save_simulation()`, `load_simulation()`, `save_simulation_recipe()`, `load_simulation_recipe()`)
- Callback system for model fitting: `ProgressCallback` (tqdm), `LoggingCallback` (structured logging), `CheckpointCallback` (periodic safetensors checkpoints)
- `GFAModel.recompute_latents(Y)` and `GFAModel.recompute_loadings(Y)` to restore cleared parameters after loading saved models

### Changed

- Package reorganized: `observation_model/` → `observation/` and `latents.data`, `state_model/` → `state/`, `plotting.py` → `plotting/`, internal utilities → `_internal/`
- GFA fitting loop optimized to reduce temporary memory allocations via `np.einsum` and pre-computed intermediate arrays. 10–65% faster per-iteration runtime depending on problem dimensions.
- GFA inference iteration order changed from d → X → C → α → φ to d → C → α → φ → X, enabling exact latent reconstruction from saved observation parameters (`resume_fit()` and `compute_lower_bound()` now work with `save_x=False`)
- `simulate()` signature changed to `simulate(config, hyperprior)` returning `GFASimulationResult`
- Methods with `in_place=True` now return `self` instead of `None`
- `random_seed` now accepts `int | Sequence[int] | None` for structured seeding in parallel experiments
- Minimum Python version raised from 3.9 to 3.10

### Removed

- Python 3.9 support
- `pandas` dependency
- `GFAFitArgs` class (replaced by `GFAFitConfig`), `HyperPriorParams` (replaced by `ObsParamsHyperPrior`), `StateParamsStatic` (absorbed into `LatentsPosteriorStatic`)
- `verbose` parameter from fitting config (use `ProgressCallback` instead)
- `notebook` optional extra; install Jupyter separately if needed

## [0.0.4] - 2024-10-31

### Added

- mDLAG (Delayed Latents Across Multiple Groups) module shell
- Contributing guide and community documentation
- Code of Conduct (Contributor Covenant 2.1)
- Issue templates and pull request template
- GitHub Actions workflows for testing and documentation

### Changed

- Refactored package structure for extensibility

## [0.0.3] - 2024-02-16

### Added

- Group Factor Analysis (GFA) implementation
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
