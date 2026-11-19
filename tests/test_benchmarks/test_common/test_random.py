"""Tests for benchmark random-stream derivation."""

import numpy as np
import pytest
import torch

from benchmarks._common.random import (
    RandomStreamRole,
    numpy_generator,
    seed_sequence,
    torch_generator,
    torch_seed,
)

BASE_SEED = 42
IDENTIFIERS = (2, 7, 3)


class TestSeedSequence:
    """Tests for deterministic stream derivation."""

    def test_repeats_for_same_key(self) -> None:
        """Identical inputs produce identical derived state."""
        first = seed_sequence(
            BASE_SEED,
            role=RandomStreamRole.TRAINING_LATENTS,
            identifiers=IDENTIFIERS,
        ).generate_state(4)
        second = seed_sequence(
            BASE_SEED,
            role=RandomStreamRole.TRAINING_LATENTS,
            identifiers=IDENTIFIERS,
        ).generate_state(4)

        np.testing.assert_array_equal(first, second)

    @pytest.mark.parametrize(
        ("role", "identifiers"),
        [
            (RandomStreamRole.TRAINING_NOISE, IDENTIFIERS),
            (RandomStreamRole.TRAINING_LATENTS, (2, 7, 4)),
            (RandomStreamRole.TRAINING_LATENTS, (2, 3, 7)),
        ],
    )
    def test_changes_with_stream_key(
        self,
        role: RandomStreamRole,
        identifiers: tuple[int, ...],
    ) -> None:
        """Changing a role, identifier, or identifier order changes the stream."""
        reference = torch_seed(
            BASE_SEED,
            role=RandomStreamRole.TRAINING_LATENTS,
            identifiers=IDENTIFIERS,
        )
        actual = torch_seed(
            BASE_SEED,
            role=role,
            identifiers=identifiers,
        )

        assert actual != reference

    @pytest.mark.parametrize(
        ("base_seed", "role", "identifiers", "exception", "message"),
        [
            (1.0, RandomStreamRole.TRAINING_LATENTS, (), TypeError, "base_seed"),
            (-1, RandomStreamRole.TRAINING_LATENTS, (), ValueError, "base_seed"),
            (1, 0, (), TypeError, "role"),
            (1, RandomStreamRole.TRAINING_LATENTS, [0], TypeError, "identifiers"),
            (1, RandomStreamRole.TRAINING_LATENTS, (0.0,), TypeError, "identifiers"),
            (1, RandomStreamRole.TRAINING_LATENTS, (-1,), ValueError, "identifiers"),
        ],
    )
    def test_rejects_invalid_key(
        self,
        base_seed: object,
        role: object,
        identifiers: object,
        exception: type[Exception],
        message: str,
    ) -> None:
        """Invalid seed-key components fail with a focused error."""
        with pytest.raises(exception, match=message):
            seed_sequence(
                base_seed,
                role=role,
                identifiers=identifiers,
            )


class TestGeneratorFactories:
    """Tests for framework-specific local generators."""

    def test_numpy_generator_repeats_draws(self) -> None:
        """A repeated NumPy stream key reproduces its draws."""
        first = numpy_generator(
            BASE_SEED,
            role=RandomStreamRole.GENERATING_PARAMETERS,
            identifiers=IDENTIFIERS,
        ).standard_normal(5)
        second = numpy_generator(
            BASE_SEED,
            role=RandomStreamRole.GENERATING_PARAMETERS,
            identifiers=IDENTIFIERS,
        ).standard_normal(5)

        np.testing.assert_array_equal(first, second)

    def test_torch_generator_repeats_draws(self) -> None:
        """A repeated PyTorch stream key reproduces its draws."""
        first_generator = torch_generator(
            BASE_SEED,
            role=RandomStreamRole.FIT_INITIALIZATION,
            identifiers=IDENTIFIERS,
        )
        second_generator = torch_generator(
            BASE_SEED,
            role=RandomStreamRole.FIT_INITIALIZATION,
            identifiers=IDENTIFIERS,
        )

        first = torch.randn(5, generator=first_generator)
        second = torch.randn(5, generator=second_generator)
        torch.testing.assert_close(first, second, rtol=0, atol=0)

    def test_request_order_does_not_change_stream(self) -> None:
        """Constructing an unrelated stream does not advance the target stream."""
        first = torch.randn(
            5,
            generator=torch_generator(
                BASE_SEED,
                role=RandomStreamRole.TRAINING_LATENTS,
                identifiers=IDENTIFIERS,
            ),
        )
        _ = torch.randn(
            5,
            generator=torch_generator(
                BASE_SEED,
                role=RandomStreamRole.HELD_OUT_NOISE,
                identifiers=(9, 1),
            ),
        )
        second = torch.randn(
            5,
            generator=torch_generator(
                BASE_SEED,
                role=RandomStreamRole.TRAINING_LATENTS,
                identifiers=IDENTIFIERS,
            ),
        )

        torch.testing.assert_close(first, second, rtol=0, atol=0)
