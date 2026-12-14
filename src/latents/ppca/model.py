"""PPCAModel class for probabilistic Principal Component Analysis."""

from __future__ import annotations

import os

_NOT_IMPLEMENTED_MSG = "PPCA not yet implemented"


class PPCAModel:
    """High-level interface for PPCA.

    Raises
    ------
    NotImplementedError
        Always raised; this class is a placeholder for future implementation.
    """

    def __init__(self) -> None:
        raise NotImplementedError(_NOT_IMPLEMENTED_MSG)

    def fit(self):
        """Fit model to data via Expectation-Maximization.

        Raises
        ------
        NotImplementedError
            PPCA is not yet implemented.
        """
        raise NotImplementedError(_NOT_IMPLEMENTED_MSG)

    def infer_latents(self):
        """Infer latent posterior for new data given fitted parameters.

        Raises
        ------
        NotImplementedError
            PPCA is not yet implemented.
        """
        raise NotImplementedError(_NOT_IMPLEMENTED_MSG)

    def save(self, path: str | os.PathLike[str]) -> None:
        """Save model to a safetensors file.

        Parameters
        ----------
        path : str or PathLike
            Output file path (conventionally ends in .safetensors).

        Raises
        ------
        NotImplementedError
            PPCA is not yet implemented.
        """
        raise NotImplementedError(_NOT_IMPLEMENTED_MSG)

    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> PPCAModel:
        """Load model from a safetensors file.

        Parameters
        ----------
        path : str or PathLike
            Path to .safetensors file.

        Returns
        -------
        PPCAModel
            Loaded model, ready for inference or continued fitting.

        Raises
        ------
        NotImplementedError
            PPCA is not yet implemented.
        """
        raise NotImplementedError(_NOT_IMPLEMENTED_MSG)
