"""Tensor metrics shared across benchmark studies."""

import torch
from scipy.optimize import linear_sum_assignment
from torch import Tensor


def _validate_floating_tensor_pair(reference: Tensor, estimate: Tensor) -> None:
    """Validate properties shared by paired tensor metrics."""
    if not isinstance(reference, Tensor) or not isinstance(estimate, Tensor):
        msg = "reference and estimate must be tensors."
        raise TypeError(msg)
    if not reference.is_floating_point() or not estimate.is_floating_point():
        msg = "reference and estimate must be floating-point tensors."
        raise TypeError(msg)
    if reference.dtype != estimate.dtype:
        msg = "reference and estimate must have the same dtype."
        raise ValueError(msg)
    if reference.device != estimate.device:
        msg = "reference and estimate must be on the same device."
        raise ValueError(msg)


def _validate_matrix_pair(reference: Tensor, estimate: Tensor) -> None:
    """Validate matrices that represent subspaces of one ambient space."""
    _validate_floating_tensor_pair(reference, estimate)
    if reference.ndim != 2 or estimate.ndim != 2:
        msg = "reference and estimate must be matrices."
        raise ValueError(msg)
    if reference.shape[0] != estimate.shape[0]:
        msg = "reference and estimate must have the same ambient dimension."
        raise ValueError(msg)


def relative_l2_error(reference: Tensor, estimate: Tensor) -> Tensor:
    r"""Compute the relative Euclidean error between two tensors.

    Parameters
    ----------
    reference : Tensor
        Reference values of any nonempty shape.
    estimate : Tensor
        Estimated values with the same shape, data type, and device as
        `reference`.

    Returns
    -------
    Tensor
        Scalar relative error on the input data type and device.

    Notes
    -----
    The metric is

    .. math::

        \frac{\lVert A - \hat{A} \rVert_2}{\lVert A \rVert_2}.

    A zero reference norm leaves the relative error undefined.
    """
    _validate_floating_tensor_pair(reference, estimate)
    if reference.shape != estimate.shape:
        msg = "reference and estimate must have the same shape."
        raise ValueError(msg)
    if reference.numel() == 0:
        msg = "reference and estimate must be nonempty."
        raise ValueError(msg)

    return torch.linalg.vector_norm(reference - estimate) / torch.linalg.vector_norm(
        reference
    )


def energy_outside_subspace_fraction(loadings: Tensor, basis: Tensor) -> Tensor:
    r"""Measure the fraction of loading energy outside a column space.

    Parameters
    ----------
    loadings : Tensor of shape (ambient_dim, loading_dim)
        Loading matrix whose squared entries define the total energy.
    basis : Tensor of shape (ambient_dim, basis_dim)
        Matrix whose columns span the comparison subspace. A matrix with zero
        columns represents the zero subspace.

    Returns
    -------
    Tensor
        Scalar fraction on the input data type and device. Returns NaN when
        the total loading energy is zero.

    Notes
    -----
    The asymmetric metric is

    .. math::

        \frac{\lVert A - P_B A \rVert_F^2}{\lVert A \rVert_F^2},
        \qquad
        P_B = BB^{+},

    Here A is the loading matrix and B⁺ is the Moore-Penrose pseudoinverse of
    the comparison matrix. Swapping the inputs measures energy in the opposite
    direction. The square root of a defined fraction gives the relative norm
    of the residual.
    """
    _validate_matrix_pair(loadings, basis)

    # Apply the projector without forming an ambient-by-ambient matrix.
    projected = basis @ (torch.linalg.pinv(basis) @ loadings)
    residual_norm = torch.linalg.matrix_norm(loadings - projected)
    loading_norm = torch.linalg.matrix_norm(loadings)
    return (residual_norm / loading_norm).square()


def symmetric_subspace_error(reference: Tensor, estimate: Tensor) -> Tensor:
    r"""Measure symmetric disagreement between two matrix column spaces.

    Parameters
    ----------
    reference : Tensor of shape (ambient_dim, reference_dim)
        Matrix whose columns span the reference subspace.
    estimate : Tensor of shape (ambient_dim, estimate_dim)
        Matrix whose columns span the estimated subspace.

    Returns
    -------
    Tensor
        Scalar error between zero and one on the input data type and device.
        Zero identifies equal subspaces, while one identifies orthogonal
        subspaces.

    Notes
    -----
    The metric compares the orthogonal projectors :math:`P` and
    :math:`\hat{P}`:

    .. math::

        \frac{\lVert P - \hat{P} \rVert_F}
             {\sqrt{\operatorname{rank}(A) +
                    \operatorname{rank}(\hat{A})}}.

    The metric gives equal weight to each direction in either subspace.
    Dividing by the square root of the summed ranks bounds the error between
    zero and one. Two zero subspaces have zero error.
    """
    _validate_matrix_pair(reference, estimate)

    reference_projector = reference @ torch.linalg.pinv(reference)
    estimate_projector = estimate @ torch.linalg.pinv(estimate)
    projector_distance = torch.linalg.matrix_norm(
        reference_projector - estimate_projector,
        ord="fro",
    )
    total_rank = torch.linalg.matrix_rank(reference) + torch.linalg.matrix_rank(
        estimate
    )
    normalizer = total_rank.to(reference.dtype).sqrt()
    return torch.where(
        normalizer > 0,
        projector_distance / normalizer,
        torch.zeros_like(projector_distance),
    )


def match_latent_dimensions(reference: Tensor, estimate: Tensor) -> Tensor:
    """Match estimated latent dimensions to reference dimensions.

    The assignment maximizes the total absolute Pearson correlation. Absolute
    correlations make the result insensitive to latent sign reversals.

    Parameters
    ----------
    reference : Tensor of shape (n_samples, latent_dim)
        Reference latent values in feature-last form.
    estimate : Tensor of shape (n_samples, latent_dim)
        Estimated latent values with the same shape, data type, and device as
        `reference`.

    Returns
    -------
    Tensor of shape (latent_dim,)
        Integer indices on the input device. ``estimate[:, indices]`` orders
        the estimated dimensions to correspond to the reference dimensions.

    Notes
    -----
    The assignment problem is discrete and is solved on the central processing
    unit (CPU) with SciPy. The returned indices are not differentiable. A
    constant latent dimension has zero correlation with every dimension.
    """
    _validate_floating_tensor_pair(reference, estimate)
    if reference.ndim != 2 or estimate.ndim != 2:
        msg = "reference and estimate must be matrices."
        raise ValueError(msg)
    if reference.shape != estimate.shape:
        msg = "reference and estimate must have the same shape."
        raise ValueError(msg)
    if reference.shape[0] < 2:
        msg = "reference and estimate must contain at least two samples."
        raise ValueError(msg)
    if reference.shape[1] == 0:
        msg = "reference and estimate must contain at least one latent dimension."
        raise ValueError(msg)

    reference_centered = reference - reference.mean(dim=0)
    estimate_centered = estimate - estimate.mean(dim=0)
    # Pair every reference dimension with every estimated dimension.
    # Shapes: covariance and denominator are both (latent_dim, latent_dim).
    covariance = reference_centered.mT @ estimate_centered
    denominator = torch.outer(
        torch.linalg.vector_norm(reference_centered, dim=0),
        torch.linalg.vector_norm(estimate_centered, dim=0),
    )
    correlation = torch.nan_to_num(
        covariance / denominator,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )

    # SciPy provides the mature linear-assignment implementation. This explicit
    # transfer is the only host boundary in the metric.
    _, column_indices = linear_sum_assignment(-correlation.abs().detach().cpu().numpy())
    return torch.as_tensor(column_indices, dtype=torch.long, device=reference.device)
