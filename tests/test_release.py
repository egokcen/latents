"""Test the maintainer release checks without building or publishing Latents."""

import subprocess
import sys
import tarfile
from pathlib import Path
from zipfile import ZipFile

import pytest

_VALIDATOR = Path(__file__).resolve().parents[1] / ".github/scripts/validate_release.py"


def _validate_release(
    directory: Path,
    *,
    citation: str = "1.2.3",
    wheel: str = "1.2.3",
    source: str = "1.2.3",
    changelog: str = "## [1.2.3] - 2026-01-01\n\nRelease notes",
) -> subprocess.CompletedProcess[str]:
    """Run the command against a minimal checkout with independently set versions."""
    (directory / "CITATION.cff").write_text(f"version: {citation}\n", encoding="utf-8")
    (directory / "CHANGELOG.md").write_text(changelog, encoding="utf-8")

    # Keep the filenames correct even when the version inside an archive is stale.
    dist = directory / "dist"
    dist.mkdir()
    with ZipFile(dist / "latents-1.2.3-py3-none-any.whl", "w") as archive:
        archive.writestr(
            "latents-1.2.3.dist-info/METADATA", f"Name: latents\nVersion: {wheel}\n"
        )
    metadata = directory / "PKG-INFO"
    metadata.write_text(f"Name: latents\nVersion: {source}\n", encoding="utf-8")
    with tarfile.open(dist / "latents-1.2.3.tar.gz", "w:gz") as archive:
        archive.add(metadata, arcname="latents-1.2.3/PKG-INFO")

    return subprocess.run(
        [sys.executable, str(_VALIDATOR), "1.2.3"],
        cwd=directory,
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.mark.parametrize(
    "boundary", ["## [1.2.2] - 2025-12-01", "[1.2.3]: https://example.org"]
)
def test_prints_only_the_matching_release_notes(tmp_path: Path, boundary: str) -> None:
    """Keep Markdown subsections and stop before older releases or comparison links."""
    notes = "### Added\n\n- A new feature\n\n### Fixed\n\n- A bug fix"
    changelog = f"## [Unreleased]\n\n## [1.2.3] - 2026-01-01\n\n{notes}\n\n{boundary}\n"

    result = _validate_release(tmp_path, changelog=changelog)

    assert result.returncode == 0, result.stderr
    assert result.stdout == notes + "\n"


@pytest.mark.parametrize(
    "changelog", ["## [1.2.30]\nOther release", "## [1.2.3]\n\n## [1.2.2]\nOlder notes"]
)
def test_rejects_missing_or_empty_notes(tmp_path: Path, changelog: str) -> None:
    """A missing or empty section prevents publication."""
    result = _validate_release(tmp_path, changelog=changelog)

    assert result.returncode != 0
    assert "CHANGELOG.md" in result.stderr


@pytest.mark.parametrize(
    ("field", "filename"),
    [("citation", "CITATION.cff"), ("wheel", ".whl"), ("source", ".tar.gz")],
)
def test_rejects_version_mismatch(tmp_path: Path, field: str, filename: str) -> None:
    """Report which file disagrees with the requested version."""
    result = _validate_release(tmp_path, **{field: "1.2.2"})

    assert result.returncode != 0
    assert filename in result.stderr
    assert "1.2.3" in result.stderr
