"""Shared implementation helpers for Group Factor Analysis plots."""

from collections.abc import Sequence

from latents.data import GroupLayout


def _resolve_group_names(
    group_layout: GroupLayout,
    group_names: Sequence[str] | None,
) -> list[str]:
    """Resolve plot-specific, layout-provided, or numeric group labels."""
    if group_names is None:
        if group_layout.names is not None:
            return list(group_layout.names)
        return [str(index + 1) for index in range(group_layout.n_groups)]

    labels = list(group_names)
    if len(labels) != group_layout.n_groups:
        msg = "group_names must contain one label per observation group."
        raise ValueError(msg)
    if not all(isinstance(label, str) for label in labels):
        msg = "Each group name must be a string."
        raise TypeError(msg)
    return labels
