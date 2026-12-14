"""Display tables for group factor analysis performance studies."""

from collections.abc import Mapping
from pathlib import Path

import pandas as pd
from pandas.io.formats.style import Styler

from benchmarks._common.manifest import load_manifest

_WORKLOAD_LABELS = {
    "gallery_sized": "Gallery-sized",
    "scaling_baseline": "Scaling baseline",
    "more_samples": "More samples",
}


def format_fit_timing_table(summary: pd.DataFrame) -> Styler:
    """Format workload dimensions, fit times, and completed iteration counts.

    Parameters
    ----------
    summary : pandas.DataFrame
        One row per workload with elapsed-time summaries and iteration counts.

    Returns
    -------
    Styler
        Display table with median fit times and measured ranges in seconds.
    """
    displayed_times = [
        f"{median:#.3g} [{low:#.3g}, {high:#.3g}]"
        for median, low, high in zip(
            summary["median_elapsed_seconds"],
            summary["min_elapsed_seconds"],
            summary["max_elapsed_seconds"],
            strict=True,
        )
    ]
    table = pd.DataFrame(
        {
            "Workload": summary["workload"].map(_WORKLOAD_LABELS),
            "Samples": summary["n_samples"],
            "Observed dimensions": summary["observation_dim"],
            "Groups": summary["n_groups"],
            "Fitted latents": summary["fitted_latent_dim"],
            "Fit time (s)": displayed_times,
            "Iterations": summary["completed_iterations"],
        }
    )
    return table.style.hide(axis="index").format(thousands=",")


def format_environment_table(manifest_paths: Mapping[str, Path]) -> Styler:
    """Format the hardware and software provenance for each benchmark study.

    Parameters
    ----------
    manifest_paths : mapping of str to Path
        Display labels and paths to the associated run manifests.

    Returns
    -------
    Styler
        Display table showing the processor, PyTorch version, and Git revision.
    """
    rows = []
    for study, path in manifest_paths.items():
        manifest = load_manifest(path)
        revision = manifest.source["git_commit"][:7]
        if manifest.source["git_dirty"]:
            revision += " + local changes"
        rows.append(
            {
                "Study": study,
                "Processor": manifest.environment["hardware"]["cpu_model"],
                "PyTorch": manifest.environment["software"]["torch"],
                "Git revision": revision,
            }
        )
    return pd.DataFrame(rows).style.hide(axis="index")
