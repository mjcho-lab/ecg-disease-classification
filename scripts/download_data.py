"""Download PTB-XL v1.0.3 and verify the extracted 100 Hz files."""

import argparse
import hashlib
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath

URL = "https://physionet.org/content/ptb-xl/get-zip/1.0.3/"
VERSION = "ptb-xl-1.0.3"
ROOT = "ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3"
METADATA = {"ptbxl_database.csv", "scp_statements.csv", "LICENSE.txt"}


def download(archive: Path) -> None:
    """Write to a temporary file so interrupted downloads cannot masquerade as archives."""
    archive.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=archive.parent) as temporary:
        partial = Path(temporary) / archive.name
        with urllib.request.urlopen(URL, timeout=120) as response, partial.open("wb") as file:
            shutil.copyfileobj(response, file, length=1024 * 1024)
        with zipfile.ZipFile(partial) as zipped:
            zipped.getinfo(f"{ROOT}/SHA256SUMS.txt")
        partial.replace(archive)


def extract(archive: Path, destination: Path) -> None:
    """Check ZIP CRCs and bundled SHA-256 digests for all extracted files."""
    if destination.exists():
        raise FileExistsError(f"{destination} already exists; use the existing dataset.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temporary, zipfile.ZipFile(archive) as zipped:
        stage = Path(temporary) / VERSION
        stage.mkdir()
        manifest = zipped.read(f"{ROOT}/SHA256SUMS.txt")
        (stage / "SHA256SUMS.txt").write_bytes(manifest)
        verified = 0
        for line in manifest.decode().splitlines():
            digest, name = line.split(maxsplit=1)
            relative = PurePosixPath(name)
            if name not in METADATA and not name.startswith("records100/"):
                continue
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError(f"Invalid archive member: {name}")
            contents = zipped.read(f"{ROOT}/{relative}")
            if hashlib.sha256(contents).hexdigest() != digest:
                raise ValueError(f"SHA-256 mismatch: {name}")
            output = stage / relative
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_bytes(contents)
            verified += 1
        stage.rename(destination)
    print(f"Verified and extracted {verified:,} files to {destination}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/raw"))
    parser.add_argument("--archive", type=Path, help="Reuse an official PhysioNet ZIP")
    args = parser.parse_args()
    archive = args.archive or args.output / f"{VERSION}.zip"
    if args.archive is None and not archive.exists():
        download(archive)
    extract(archive, args.output / VERSION)
