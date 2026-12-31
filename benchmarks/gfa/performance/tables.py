"""Display tables for group factor analysis performance studies."""

from collections.abc import Mapping
from math import ceil
from pathlib import Path

import pandas as pd
from pandas.io.formats.style import Styler

from benchmarks._common.manifest import load_manifest

_WORKLOAD_LABELS = {
    "gallery_sized": "Gallery-sized",
    "scaling_baseline": "Scaling baseline",
    "more_samples": "More samples",
    "latent_heavy": "100 fitted latents",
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


def format_compilation_table(summary: pd.DataFrame) -> Styler:
    """Show the warmed speedup and estimated break-even iteration count.

    Parameters
    ----------
    summary : pandas.DataFrame
        Execution comparison summary with paired eager and compiled timings
        for the four named workloads, both devices, and both data types.

    Returns
    -------
    Styler
        One row per named workload and device. Break-even estimates include
        the first compiled call, which already completes one iteration.
    """
    named = summary.loc[summary["workload"].notna() & (summary["num_threads"] == 8)]
    rows = {}
    settings = ["workload", "device", "dtype"]
    for (workload, device, dtype), measurements in named.groupby(settings, sort=False):
        timing = measurements.set_index("mode")
        warmed = timing["median_seconds_per_iteration"]
        eager, compiled = warmed["eager"], warmed["compiled"]
        first_call = timing.loc["compiled", "first_compiled_call_seconds"]
        row = rows.setdefault(
            (workload, device),
            {
                "Workload": _WORKLOAD_LABELS[workload],
                "Device": "CPU" if device == "cpu" else "GPU",
            },
        )
        row[f"{dtype} speedup"] = eager / compiled
        # The first call does one iteration as well as paying the startup cost.
        row[f"{dtype} break-even"] = (
            max(1, ceil((first_call - compiled) / (eager - compiled)))
            if eager > compiled
            else None
        )

    formats = {}
    for dtype in ("float64", "float32"):
        formats[f"{dtype} speedup"] = "{:.2f}\N{MULTIPLICATION SIGN}"
        formats[f"{dtype} break-even"] = "{:,.0f}"
    table = pd.DataFrame(rows.values())
    return table.style.hide(axis="index").format(formats, na_rep="—")


def format_precision_table(summary: pd.DataFrame) -> Styler:
    """Compare fitted structure, held-out prediction, and complete-fit time.

    Parameters
    ----------
    summary : pandas.DataFrame
        One row per matched precision pair with held-out scores, group-sharing
        agreement, and elapsed times.

    Returns
    -------
    Styler
        A table with one row per training sample count and device. Agreement is
        counted across evaluable pairs. Fit-time ratios divide double-precision
        time by single-precision time within each pair before taking the median.
    """
    rows = []
    for (n_samples, device), pairs in summary.groupby(["n_samples", "device"]):
        sharing_matches = pairs["group_sharing_match"].dropna()
        n_matches = int(sharing_matches.sum())
        score_change = pairs["held_out_r2_float32"] - pairs["held_out_r2_float64"]
        time_ratio = pairs["elapsed_seconds_float64"] / pairs["elapsed_seconds_float32"]
        rows.append(
            {
                "Training samples": n_samples,
                "Device": "CPU" if device == "cpu" else "GPU",
                "Dimensionality agreement": f"{n_matches}/{len(sharing_matches)}",
                "Largest absolute R² change": score_change.abs().max(),
                "Median fit-time ratio": time_ratio.median(),
            }
        )

    formats = {
        "Training samples": "{:,}",
        "Largest absolute R² change": "{:.2g}",
        "Median fit-time ratio": "{:.2f}\N{MULTIPLICATION SIGN}",
    }
    return pd.DataFrame(rows).style.hide(axis="index").format(formats, na_rep="—")


def format_environment_table(manifest_paths: Mapping[str, Path]) -> Styler:
    """Format the hardware and software provenance for each benchmark study.

    Parameters
    ----------
    manifest_paths : mapping of str to Path
        Display labels and paths to the associated run manifests.

    Returns
    -------
    Styler
        Display table with hardware, the public Latents version, and the PyTorch
        build. The manifest retains the full source revision and build identifier.
    """
    rows = []
    for study, path in manifest_paths.items():
        manifest = load_manifest(path)
        version = str(manifest.source["latents_version"]).partition("+")[0]
        device = manifest.environment["device"]
        rows.append(
            {
                "Study": study,
                "CPU": manifest.environment["hardware"]["cpu_model"],
                "GPU": device.get("model") if device["type"] == "cuda" else None,
                "Latents": version,
                "PyTorch": manifest.environment["software"]["torch"],
            }
        )
    return pd.DataFrame(rows).dropna(axis="columns", how="all").style.hide(axis="index")
