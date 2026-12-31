"""Validate a Latents release from the repository root and print its release notes."""

import argparse
import re
import sys
import tarfile
from email.parser import BytesHeaderParser
from pathlib import Path
from zipfile import ZipFile


def _release_notes(version: str) -> str:
    """Read one changelog section, excluding its heading and comparison links."""
    heading = f"## [{version}]"
    collecting = False
    lines = []
    for line in Path("CHANGELOG.md").read_text(encoding="utf-8").splitlines():
        if not collecting:
            collecting = line == heading or line.startswith(f"{heading} - ")
        elif line.startswith("## ") or re.match(r"^\[[^]]+\]:", line):
            break
        else:
            lines.append(line)

    notes = "\n".join(lines).strip()
    if not notes:
        sys.exit(f"CHANGELOG.md needs a nonempty section for [{version}].")
    return notes


def _check_metadata(path: Path, content: bytes, version: str) -> None:
    """Check the package identity recorded inside a distribution."""
    metadata = BytesHeaderParser().parsebytes(content)
    if metadata["Name"] != "latents" or metadata["Version"] != version:
        sys.exit(
            f"{path} declares {metadata['Name']} {metadata['Version']}. "
            f"Expected latents {version}."
        )


def _check_distributions(version: str) -> None:
    """Check both archives and reject leftover builds in the publication directory."""
    dist = Path("dist")
    wheels = list(dist.glob("*.whl"))
    sources = list(dist.glob("*.tar.gz"))
    if len(wheels) != 1 or len(sources) != 1:
        sys.exit("Expected exactly one wheel and one source distribution in dist/.")

    wheel, source = wheels[0], sources[0]
    stem = f"latents-{version}"
    if not wheel.name.startswith(f"{stem}-") or source.name != f"{stem}.tar.gz":
        sys.exit(
            f"Expected {stem} distributions. Found {wheel.name} and {source.name}."
        )

    # Both formats use the same metadata headers, stored at different paths.
    with ZipFile(wheel) as archive:
        _check_metadata(wheel, archive.read(f"{stem}.dist-info/METADATA"), version)
    with tarfile.open(source) as archive:
        metadata = archive.extractfile(f"{stem}/PKG-INFO")
        if metadata is None:
            sys.exit(f"Could not read PKG-INFO in {source}.")
        _check_metadata(source, metadata.read(), version)


def main() -> None:
    """Check release metadata and print the notes for the GitHub release."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("version", help="Expected package version, e.g. 0.0.6")
    version = parser.parse_args().version

    # CITATION.cff records the release in a top-level, unquoted version field.
    citation = Path("CITATION.cff").read_text(encoding="utf-8")
    if f"version: {version}" not in citation.splitlines():
        sys.exit(f"CITATION.cff must declare version: {version}")

    notes = _release_notes(version)
    _check_distributions(version)
    print(notes)


if __name__ == "__main__":
    main()
