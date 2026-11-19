"""Reproducible random streams for benchmark studies."""

from enum import Enum

import numpy as np
import torch


class RandomStreamRole(Enum):
    """Identify independent sources of benchmark randomness.

    The explicit integer values are part of benchmark seed derivation. Preserve
    existing values when adding another role.
    """

    GENERATING_PARAMETERS = 0
    TRAINING_LATENTS = 1
    TRAINING_NOISE = 2
    HELD_OUT_LATENTS = 3
    HELD_OUT_NOISE = 4
    FIT_INITIALIZATION = 5


def seed_sequence(
    base_seed: int,
    *,
    role: RandomStreamRole,
    identifiers: tuple[int, ...] = (),
) -> np.random.SeedSequence:
    """Derive a NumPy seed sequence for one benchmark random stream.

    Parameters
    ----------
    base_seed : int
        Nonnegative seed shared by a benchmark invocation.
    role : RandomStreamRole
        Scientific role of the requested random stream.
    identifiers : tuple of int, default ()
        Stable nonnegative identifiers for the study, condition, and repetition.
        Their meaning and order are defined by the calling study.

    Returns
    -------
    numpy.random.SeedSequence
        Seed sequence determined only by the supplied inputs.

    Raises
    ------
    TypeError
        If an input has an incompatible type.
    ValueError
        If the base seed or an identifier is negative.

    Notes
    -----
    Seed derivation is independent of execution order. Fixed inputs repeat a random
    stream in a compatible environment, but do not promise identical draws across
    dependency versions, devices, or hardware.
    """
    if type(base_seed) is not int:
        msg = "base_seed must be an integer."
        raise TypeError(msg)
    if base_seed < 0:
        msg = "base_seed must be nonnegative."
        raise ValueError(msg)
    if not isinstance(role, RandomStreamRole):
        msg = "role must be a RandomStreamRole."
        raise TypeError(msg)
    if not isinstance(identifiers, tuple) or any(
        type(identifier) is not int for identifier in identifiers
    ):
        msg = "identifiers must be a tuple of integers."
        raise TypeError(msg)
    if any(identifier < 0 for identifier in identifiers):
        msg = "identifiers must be nonnegative."
        raise ValueError(msg)

    # ``spawn_key`` represents the path to one stream within the base seed's
    # hierarchy. Appending the role keeps scientific sources independent even
    # when their study, condition, and repetition identifiers are identical.
    spawn_key = (*identifiers, role.value)
    return np.random.SeedSequence(base_seed, spawn_key=spawn_key)


def numpy_generator(
    base_seed: int,
    *,
    role: RandomStreamRole,
    identifiers: tuple[int, ...] = (),
) -> np.random.Generator:
    """Construct a local NumPy generator for one benchmark stream.

    Parameters
    ----------
    base_seed : int
        Nonnegative seed shared by a benchmark invocation.
    role : RandomStreamRole
        Scientific role of the requested random stream.
    identifiers : tuple of int, default ()
        Stable nonnegative identifiers for the study, condition, and repetition.

    Returns
    -------
    numpy.random.Generator
        Local generator initialized from the derived seed sequence.
    """
    return np.random.default_rng(
        seed_sequence(base_seed, role=role, identifiers=identifiers)
    )


def torch_seed(
    base_seed: int,
    *,
    role: RandomStreamRole,
    identifiers: tuple[int, ...] = (),
) -> int:
    """Derive an integer seed for one PyTorch benchmark stream.

    Parameters
    ----------
    base_seed : int
        Nonnegative seed shared by a benchmark invocation.
    role : RandomStreamRole
        Scientific role of the requested random stream.
    identifiers : tuple of int, default ()
        Stable nonnegative identifiers for the study, condition, and repetition.

    Returns
    -------
    int
        Unsigned 64-bit seed accepted by :meth:`torch.Generator.manual_seed`.
    """
    sequence = seed_sequence(base_seed, role=role, identifiers=identifiers)
    return int(sequence.generate_state(1, dtype=np.uint64)[0])


def torch_generator(
    base_seed: int,
    *,
    role: RandomStreamRole,
    identifiers: tuple[int, ...] = (),
    device: torch.device | str = "cpu",
) -> torch.Generator:
    """Construct a local PyTorch generator for one benchmark stream.

    Parameters
    ----------
    base_seed : int
        Nonnegative seed shared by a benchmark invocation.
    role : RandomStreamRole
        Scientific role of the requested random stream.
    identifiers : tuple of int, default ()
        Stable nonnegative identifiers for the study, condition, and repetition.
    device : torch.device or str, default "cpu"
        Device on which random draws will be made.

    Returns
    -------
    torch.Generator
        Local generator initialized from the derived PyTorch seed.
    """
    generator = torch.Generator(device=device)
    return generator.manual_seed(
        torch_seed(base_seed, role=role, identifiers=identifiers)
    )
