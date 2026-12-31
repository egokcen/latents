"""Static latent-state components."""

from dataclasses import dataclass

import torch

from latents.distributions import FullCovarianceGaussianPosterior


class StaticLatentPrior:
    """Represent an independent standard-normal prior over static latents."""

    def sample(
        self,
        n_samples: int,
        latent_dim: int,
        *,
        sample_shape: torch.Size | tuple[int, ...] | list[int] = (),
        generator: torch.Generator | None = None,
        dtype: torch.dtype = torch.float64,
        device: torch.device | str | None = None,
    ) -> torch.Tensor:
        """Draw independent standard-normal latent variables.

        Parameters
        ----------
        n_samples : int
            Number of data samples within each simulated dataset. Must be
            positive.
        latent_dim : int
            Latent dimensionality. Must be positive.
        sample_shape : torch.Size or sequence of int, optional
            Leading dimensions indexing independent simulated datasets.
        generator : torch.Generator, optional
            Random-number generator used for the draw. Its device must match
            `device`.
        dtype : torch.dtype, default torch.float64
            Floating-point dtype of the sampled latent variables.
        device : torch.device or str or None, default None
            Device of the sampled latent variables. `None` uses PyTorch's
            default device.

        Returns
        -------
        Tensor of float, shape `(*sample_shape, n_samples, latent_dim)`
            Independent standard-normal latent variables in feature-last form.

        Raises
        ------
        TypeError
            If `n_samples` or `latent_dim` is not an integer, or if `dtype` is
            not a floating-point PyTorch dtype.
        ValueError
            If `n_samples` or `latent_dim` is not positive.
        """
        dimensions = (
            ("n_samples", n_samples),
            ("latent_dim", latent_dim),
        )
        for name, value in dimensions:
            if type(value) is not int:
                msg = f"{name} must be an integer."
                raise TypeError(msg)
            if value <= 0:
                msg = f"{name} must be positive."
                raise ValueError(msg)
        if not isinstance(dtype, torch.dtype) or not dtype.is_floating_point:
            msg = "dtype must be a floating-point torch.dtype."
            raise TypeError(msg)

        sample_shape = torch.Size(sample_shape)
        return torch.randn(
            *sample_shape,
            n_samples,
            latent_dim,
            generator=generator,
            dtype=dtype,
            device=device,
        )


@dataclass(frozen=True, slots=True, eq=False)
class StaticLatentPosterior(FullCovarianceGaussianPosterior):
    """Represent a posterior over independent static latent variables.

    Every sample has its own posterior mean and shares one full covariance
    matrix with all other samples.

    Parameters
    ----------
    mean : Tensor of float, shape (n_samples, latent_dim)
        Posterior mean of each sample's latent variables.
    covariance_cholesky : Tensor of float, shape (latent_dim, latent_dim)
        Shared lower-triangular Cholesky factor of the posterior covariance.

    Raises
    ------
    TypeError
        If either parameter is not a floating-point tensor.
    ValueError
        If parameter shapes, dtypes, or devices are incompatible, or if the
        sample dimension or latent dimension is empty.

    Notes
    -----
    The inherited `covariance` and `second_moment` properties broadcast the
    shared covariance across samples. Use `summed_second_moment` for the
    sufficient statistic used by static latent-variable methods without
    retaining those per-sample matrices.
    """

    def __post_init__(self) -> None:
        FullCovarianceGaussianPosterior.__post_init__(self)

        if self.mean.ndim != 2:
            msg = "mean must have shape (n_samples, latent_dim)."
            raise ValueError(msg)
        if self.covariance_cholesky.ndim != 2:
            msg = "covariance_cholesky must have shape (latent_dim, latent_dim)."
            raise ValueError(msg)
        if self.mean.shape[0] == 0:
            msg = "mean must contain at least one sample."
            raise ValueError(msg)
        if self.mean.shape[1] == 0:
            msg = "mean must contain at least one latent dimension."
            raise ValueError(msg)

    @property
    def n_samples(self) -> int:
        """Number of samples represented by the posterior."""
        return self.mean.shape[0]

    @property
    def latent_dim(self) -> int:
        """Dimensionality of the latent space."""
        return self.mean.shape[1]

    @property
    def summed_second_moment(self) -> torch.Tensor:
        """Sum of expected latent outer products across samples."""
        # The covariance is shared, so summing its contribution only requires a
        # scalar multiplication rather than materializing one matrix per sample.
        # mean: (n_samples, latent_dim) -> result: (latent_dim, latent_dim)
        covariance = self.covariance_cholesky @ self.covariance_cholesky.mT
        return self.n_samples * covariance + self.mean.mT @ self.mean
