"""Reusable tensor value objects for probability distributions."""

from dataclasses import dataclass

import torch


@dataclass(frozen=True, slots=True, eq=False)
class DiagonalGaussianPosterior:
    """Represent an independent Gaussian posterior using means and standard deviations.

    Parameters
    ----------
    mean : Tensor of float, shape (...)
        Gaussian means.
    std : Tensor of float, shape (...)
        Strictly positive, finite Gaussian standard deviations. The tensor must
        match `mean` in shape, dtype, and device.

    Raises
    ------
    TypeError
        If either parameter is not a floating-point tensor.
    ValueError
        If parameter shapes, dtypes, or devices do not match.

    Notes
    -----
    The constructor assumes that standard deviations are positive and finite.
    Solvers and parameterizations are responsible for preserving those mathematical
    constraints without adding accelerator synchronization during construction.

    Examples
    --------
    >>> import torch
    >>> from latents.distributions import DiagonalGaussianPosterior
    >>> posterior = DiagonalGaussianPosterior(
    ...     mean=torch.tensor([1.0, 2.0]),
    ...     std=torch.tensor([0.5, 1.5]),
    ... )
    >>> posterior.variance
    tensor([0.2500, 2.2500])
    """

    mean: torch.Tensor
    std: torch.Tensor

    def __post_init__(self) -> None:
        for name, tensor in (("mean", self.mean), ("std", self.std)):
            if not isinstance(tensor, torch.Tensor):
                msg = f"{name} must be a torch.Tensor."
                raise TypeError(msg)
            if not torch.is_floating_point(tensor):
                msg = f"{name} must be a floating-point tensor."
                raise TypeError(msg)

        if self.mean.shape != self.std.shape:
            msg = "mean and std must have identical shapes."
            raise ValueError(msg)
        if self.mean.dtype != self.std.dtype:
            msg = "mean and std must have identical dtypes."
            raise ValueError(msg)
        if self.mean.device != self.std.device:
            msg = "mean and std must be on the same device."
            raise ValueError(msg)

    @property
    def variance(self) -> torch.Tensor:
        """Elementwise variance of the Gaussian random variable."""
        return self.std.square()

    @property
    def second_moment(self) -> torch.Tensor:
        """Elementwise expected squared value of the Gaussian random variable."""
        return self.variance + self.mean.square()

    def sample(
        self,
        sample_shape: torch.Size | tuple[int, ...] | list[int] = (),
        *,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Draw samples without tracking gradients.

        Parameters
        ----------
        sample_shape : torch.Size or sequence of int, optional
            Leading dimensions of independent draws.
        generator : torch.Generator, optional
            Random-number generator used to draw the samples. Its device must
            match the posterior parameter device.

        Returns
        -------
        Tensor of float, shape `(*sample_shape, ...)`
            Independent draws with the posterior parameter dimensions appended.
        """
        with torch.no_grad():
            return self.rsample(sample_shape, generator=generator)

    def rsample(
        self,
        sample_shape: torch.Size | tuple[int, ...] | list[int] = (),
        *,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Draw reparameterized samples that preserve autograd connectivity.

        Parameters
        ----------
        sample_shape : torch.Size or sequence of int, optional
            Leading dimensions of independent draws.
        generator : torch.Generator, optional
            Random-number generator used to draw the samples. Its device must
            match the posterior parameter device.

        Returns
        -------
        Tensor of float, shape `(*sample_shape, ...)`
            Independent draws with the posterior parameter dimensions appended.
        """
        noise = torch.randn(
            torch.Size(sample_shape) + self.mean.shape,
            dtype=self.mean.dtype,
            device=self.mean.device,
            generator=generator,
        )
        return self.mean + self.std * noise


@dataclass(frozen=True, slots=True, eq=False)
class FullCovarianceGaussianPosterior:
    """Represent a Gaussian posterior using a Cholesky covariance factor.

    Parameters
    ----------
    mean : Tensor of float, shape (..., dim)
        Gaussian mean vectors.
    covariance_cholesky : Tensor of float, shape (..., dim, dim)
        Lower-triangular Cholesky factors of the covariance matrices. Leading
        dimensions must be broadcast-compatible with those of `mean`. The tensor
        must match `mean` in dtype and device.

    Raises
    ------
    TypeError
        If either parameter is not a floating-point tensor.
    ValueError
        If parameter dimensions, dtypes, or devices are incompatible.

    Notes
    -----
    The constructor assumes that each covariance factor is lower triangular with
    a positive, finite diagonal. Solvers and parameterizations are responsible for
    preserving those mathematical constraints without adding accelerator
    synchronization during construction.

    A covariance factor may be shared across multiple mean vectors through
    broadcasting. For example, a mean with shape `(n_samples, dim)` and a factor
    with shape `(dim, dim)` represent `n_samples` Gaussian random vectors with a
    common covariance matrix.

    Examples
    --------
    >>> import torch
    >>> from latents.distributions import FullCovarianceGaussianPosterior
    >>> posterior = FullCovarianceGaussianPosterior(
    ...     mean=torch.tensor([[1.0, 2.0], [3.0, 4.0]]),
    ...     covariance_cholesky=torch.eye(2),
    ... )
    >>> posterior.covariance.shape
    torch.Size([2, 2, 2])
    """

    mean: torch.Tensor
    covariance_cholesky: torch.Tensor

    def __post_init__(self) -> None:
        parameters = (
            ("mean", self.mean),
            ("covariance_cholesky", self.covariance_cholesky),
        )
        for name, tensor in parameters:
            if not isinstance(tensor, torch.Tensor):
                msg = f"{name} must be a torch.Tensor."
                raise TypeError(msg)
            if not torch.is_floating_point(tensor):
                msg = f"{name} must be a floating-point tensor."
                raise TypeError(msg)

        if self.mean.ndim < 1:
            msg = "mean must have at least one dimension."
            raise ValueError(msg)
        if self.covariance_cholesky.ndim < 2:
            msg = "covariance_cholesky must have at least two dimensions."
            raise ValueError(msg)
        if self.covariance_cholesky.shape[-2] != self.covariance_cholesky.shape[-1]:
            msg = "covariance_cholesky matrices must be square."
            raise ValueError(msg)
        if self.mean.shape[-1] != self.covariance_cholesky.shape[-1]:
            msg = "mean and covariance_cholesky must have the same final dimension."
            raise ValueError(msg)
        if self.mean.dtype != self.covariance_cholesky.dtype:
            msg = "mean and covariance_cholesky must have identical dtypes."
            raise ValueError(msg)
        if self.mean.device != self.covariance_cholesky.device:
            msg = "mean and covariance_cholesky must be on the same device."
            raise ValueError(msg)

        try:
            torch.broadcast_shapes(
                self.mean.shape[:-1], self.covariance_cholesky.shape[:-2]
            )
        except RuntimeError as error:
            msg = "mean and covariance_cholesky batch dimensions must broadcast."
            raise ValueError(msg) from error

    @property
    def covariance(self) -> torch.Tensor:
        """Covariance matrices broadcast across the Gaussian mean vectors."""
        covariance = self.covariance_cholesky @ self.covariance_cholesky.mT
        batch_shape = torch.broadcast_shapes(
            self.mean.shape[:-1], self.covariance_cholesky.shape[:-2]
        )
        return covariance.expand(*batch_shape, *covariance.shape[-2:])

    @property
    def second_moment(self) -> torch.Tensor:
        """Expected outer products of the Gaussian random vectors."""
        mean_outer_product = self.mean.unsqueeze(-1) * self.mean.unsqueeze(-2)
        return self.covariance + mean_outer_product

    def sample(
        self,
        sample_shape: torch.Size | tuple[int, ...] | list[int] = (),
        *,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Draw samples without tracking gradients.

        Parameters
        ----------
        sample_shape : torch.Size or sequence of int, optional
            Leading dimensions of independent draws.
        generator : torch.Generator, optional
            Random-number generator used to draw the samples. Its device must
            match the posterior parameter device.

        Returns
        -------
        Tensor of float, shape `(*sample_shape, *batch_shape, dim)`
            Independent Gaussian vectors with the broadcast parameter dimensions
            appended.
        """
        with torch.no_grad():
            return self.rsample(sample_shape, generator=generator)

    def rsample(
        self,
        sample_shape: torch.Size | tuple[int, ...] | list[int] = (),
        *,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Draw reparameterized samples that preserve autograd connectivity.

        Parameters
        ----------
        sample_shape : torch.Size or sequence of int, optional
            Leading dimensions of independent draws.
        generator : torch.Generator, optional
            Random-number generator used to draw the samples. Its device must
            match the posterior parameter device.

        Returns
        -------
        Tensor of float, shape `(*sample_shape, *batch_shape, dim)`
            Independent Gaussian vectors with the broadcast parameter dimensions
            appended.
        """
        # The leading parameter dimensions identify batches of Gaussian vectors.
        # Broadcasting supports, for example, one covariance factor shared by all
        # mean vectors without expanding its storage.
        batch_shape = torch.broadcast_shapes(
            self.mean.shape[:-1], self.covariance_cholesky.shape[:-2]
        )

        # Requested draws lead the broadcast parameter dimensions, while the final
        # dimension contains one standard-normal vector per Gaussian.
        # noise: (*sample_shape, *batch_shape, dim)
        noise_shape = torch.Size(sample_shape) + batch_shape + self.mean.shape[-1:]
        noise = torch.randn(
            noise_shape,
            dtype=self.mean.dtype,
            device=self.mean.device,
            generator=generator,
        )

        # Matrix multiplication broadcasts the covariance factor across both the
        # requested sample dimensions and any shared posterior batch dimensions.
        deviation = torch.matmul(self.covariance_cholesky, noise.unsqueeze(-1)).squeeze(
            -1
        )
        return self.mean + deviation


@dataclass(frozen=True, slots=True, eq=False)
class GammaPosterior:
    """Represent a Gamma posterior using shape and rate parameters.

    Parameters
    ----------
    shape : Tensor of float, shape (...)
        Strictly positive, finite Gamma shape parameters.
    rate : Tensor of float, shape (...)
        Strictly positive, finite Gamma rate parameters. The tensor must match
        `shape` in shape, dtype, and device.

    Raises
    ------
    TypeError
        If either parameter is not a floating-point tensor.
    ValueError
        If parameter shapes, dtypes, or devices do not match.

    Notes
    -----
    The constructor assumes that parameter values are positive and finite. Solvers
    and parameterizations are responsible for preserving those mathematical
    constraints without adding accelerator synchronization during construction.

    Examples
    --------
    >>> import torch
    >>> from latents.distributions import GammaPosterior
    >>> posterior = GammaPosterior(
    ...     shape=torch.tensor([2.0, 3.0]),
    ...     rate=torch.tensor([1.0, 2.0]),
    ... )
    >>> posterior.mean
    tensor([2.0000, 1.5000])
    """

    shape: torch.Tensor
    rate: torch.Tensor

    def __post_init__(self) -> None:
        for name, tensor in (("shape", self.shape), ("rate", self.rate)):
            if not isinstance(tensor, torch.Tensor):
                msg = f"{name} must be a torch.Tensor."
                raise TypeError(msg)
            if not torch.is_floating_point(tensor):
                msg = f"{name} must be a floating-point tensor."
                raise TypeError(msg)

        if self.shape.shape != self.rate.shape:
            msg = "shape and rate must have identical shapes."
            raise ValueError(msg)
        if self.shape.dtype != self.rate.dtype:
            msg = "shape and rate must have identical dtypes."
            raise ValueError(msg)
        if self.shape.device != self.rate.device:
            msg = "shape and rate must be on the same device."
            raise ValueError(msg)

    @property
    def mean(self) -> torch.Tensor:
        """Expected value of the Gamma random variable."""
        return self.shape / self.rate

    @property
    def variance(self) -> torch.Tensor:
        """Variance of the Gamma random variable."""
        return self.shape / self.rate.square()

    @property
    def expected_log(self) -> torch.Tensor:
        """Expected logarithm of the Gamma random variable."""
        return torch.digamma(self.shape) - torch.log(self.rate)

    @property
    def expected_reciprocal(self) -> torch.Tensor:
        """Expected reciprocal of the Gamma random variable.

        Entries with shape at most one are positive infinity because their
        reciprocal moment diverges.
        """
        has_finite_moment = self.shape > 1

        # ``torch.where`` evaluates both branches. Use a safe denominator so the
        # unused branch does not introduce division by zero or negative values.
        shape_offset = torch.where(
            has_finite_moment,
            self.shape - 1,
            torch.ones_like(self.shape),
        )
        finite_moment = self.rate / shape_offset
        return torch.where(
            has_finite_moment,
            finite_moment,
            torch.full_like(finite_moment, torch.inf),
        )

    def sample(
        self,
        sample_shape: torch.Size | tuple[int, ...] | list[int] = (),
        *,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Draw samples without tracking gradients.

        Parameters
        ----------
        sample_shape : torch.Size or sequence of int, optional
            Leading dimensions of independent draws.
        generator : torch.Generator, optional
            Random-number generator used to draw the samples. Its device must
            match the posterior parameter device.

        Returns
        -------
        Tensor of float, shape `(*sample_shape, ...)`
            Independent draws with the posterior parameter dimensions appended.
        """
        with torch.no_grad():
            return self.rsample(sample_shape, generator=generator)

    def rsample(
        self,
        sample_shape: torch.Size | tuple[int, ...] | list[int] = (),
        *,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Draw reparameterized samples that preserve autograd connectivity.

        Parameters
        ----------
        sample_shape : torch.Size or sequence of int, optional
            Leading dimensions of independent draws.
        generator : torch.Generator, optional
            Random-number generator used to draw the samples. Its device must
            match the posterior parameter device.

        Returns
        -------
        Tensor of float, shape `(*sample_shape, ...)`
            Independent draws with the posterior parameter dimensions appended.
        """
        distribution = torch.distributions.Gamma(
            concentration=self.shape,
            rate=self.rate,
        )
        return distribution.rsample(torch.Size(sample_shape), generator=generator)
