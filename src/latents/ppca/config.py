"""Configuration classes for PPCA model fitting and simulation."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from latents._internal.validation import validate_random_seed


@dataclass(frozen=True, slots=True, kw_only=True)
class PPCASimConfig:
    """Experimental design parameters for PPCA simulation.

    Defines the structure and reproducibility settings for generating synthetic
    PPCA data.

    All parameters except 'snr' and 'random_seed' are required. Instances are
    immutable (frozen).

    Parameters
    ----------
    n_samples : int
        Number of data points to generate. Must be >= 1.
    x_dim : int
        Number of latent dimensions. Must be >= 1.
    y_dim : int
        Number of observed dimensions. Must be >= x_dim.
    snr : float, default 1.0
        Signal-to-noise ratio. Must be > 0.
    random_seed : int, sequence of int, or None
        RNG seed for reproducibility. Accepts a single non-negative integer,
        a non-empty sequence of non-negative integers (for structured seeding
        in parallel experiments), or None for random initialization. Required
        for reproducible recipe saves.

    Examples
    --------
    >>> config = PPCASimConfig(
    ...     n_samples=100,
    ...     x_dim=5,
    ...     y_dim=10,
    ...     snr=1.0,
    ...     random_seed=42,
    ... )
    """

    n_samples: int
    x_dim: int
    y_dim: int
    snr: float | int = 1.0
    random_seed: int | Sequence[int] | None = None

    def __post_init__(self) -> None:
        """Validate configuration values."""
        # Validate n_samples
        if not isinstance(self.n_samples, int) or self.n_samples < 1:
            msg = f"n_samples must be an integer >= 1, got {self.n_samples!r}"
            raise ValueError(msg)

        # Validate x_dim
        if not isinstance(self.x_dim, int) or self.x_dim < 1:
            msg = f"x_dim must be an integer >= 1, got {self.x_dim!r}"
            raise ValueError(msg)

        # Validate y_dim
        if not isinstance(self.y_dim, int) or self.y_dim < self.x_dim:
            msg = (
                f"y_dim must be an integer >= x_dim, "
                f"got y_dim={self.y_dim!r}, x_dim={self.x_dim}"
            )
            raise ValueError(msg)

        # validate snr: float, must be > 0
        snr = self.snr
        if isinstance(snr, (float, int)):
            if snr <= 0:
                msg = f"snr must be > 0, got {snr}"
                raise ValueError(msg)
        else:
            msg = f"snr must be float or int, got {type(self.snr).__name__}"
            raise TypeError(msg)

        validate_random_seed(self.random_seed)


@dataclass(frozen=True, slots=True, kw_only=True)
class PPCAFitConfig:
    """Configuration for PPCA model fitting.

    All parameters have sensible defaults. Create with keyword arguments only.
    Instances are immutable (frozen).

    Parameters
    ----------
    x_dim : int
        Number of latent dimensions. Must be >= 1.
    fit_tol : float
        Convergence tolerance on the relative change in the marginal (data)
        log likelihood between EM iterations. Must be > 0.
    max_iter : int
        Maximum number of EM iterations. Must be >= 1.
    save_x : bool
        If True, save posterior latent estimates.
    save_fit_progress : bool
        If True, track the marginal log likelihood and runtime per iteration.
    random_seed : int, sequence of int, or None
        RNG seed for reproducibility. Accepts a single non-negative integer,
        a non-empty sequence of non-negative integers (for structured seeding
        in parallel experiments), or None for random initialization.

    Examples
    --------
    >>> config = PPCAFitConfig(x_dim=5)
    >>> config.x_dim
    5
    >>> # Configs are immutable
    >>> config.x_dim = 20  # Raises FrozenInstanceError
    Traceback (most recent call last):
        ...
    dataclasses.FrozenInstanceError: cannot assign to field 'x_dim'
    """

    # Model structure
    x_dim: int = 5

    # Convergence
    fit_tol: float = 1e-8
    max_iter: int = 1_000_000

    # Output control
    save_x: bool = False
    save_fit_progress: bool = True

    # Reproducibility
    random_seed: int | Sequence[int] | None = None

    def __post_init__(self) -> None:
        """Validate configuration values."""
        # Validate x_dim
        if not isinstance(self.x_dim, int) or self.x_dim < 1:
            msg = f"x_dim must be an integer >= 1, got {self.x_dim!r}"
            raise ValueError(msg)

        # Validate fit_tol
        if self.fit_tol <= 0:
            msg = f"fit_tol must be > 0, got {self.fit_tol}"
            raise ValueError(msg)

        # Validate max_iter
        if not isinstance(self.max_iter, int) or self.max_iter < 1:
            msg = f"max_iter must be an integer >= 1, got {self.max_iter!r}"
            raise ValueError(msg)

        validate_random_seed(self.random_seed)
