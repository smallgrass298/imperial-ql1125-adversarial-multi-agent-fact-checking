"""Download the official FEVER development claims and Wikipedia snapshot."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import urllib.error
import urllib.request
import zipfile
from pathlib import Path


BASE = "https://fever.ai/download/fever"
FILES = {
    "claims": ("shared_task_dev.jsonl", 4_349_935),
    "wiki": ("wiki-pages.zip", 1_713_485_474),
}


def download(url, output, expected_size=None):
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists() and (expected_size is None or output.stat().st_size == expected_size):
        print(f"Using existing {output} ({output.stat().st_size:,} bytes)")
        return
    temporary = output.with_suffix(output.suffix + ".part")
    print(f"Downloading {url} -> {output}", flush=True)
    try:
        with urllib.request.urlopen(url) as response, temporary.open("wb") as handle:
            shutil.copyfileobj(response, handle, length=1024 * 1024)
    except urllib.error.URLError as error:
        # Some macOS Python installations do not inherit the system keychain.
        # curl still performs normal certificate verification through Secure
        # Transport, so it is a safe fallback for the same official URL.
        if temporary.exists():
            temporary.unlink()
        print(f"Python downloader unavailable ({error}); trying system curl", flush=True)
        subprocess.run(
            ["curl", "--fail", "--location", "--output", str(temporary), url],
            check=True,
        )
    if expected_size is not None and temporary.stat().st_size != expected_size:
        raise RuntimeError(
            f"Unexpected size for {output.name}: {temporary.stat().st_size} "
            f"(expected {expected_size})"
        )
    temporary.replace(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="FEVER_in_domain_framework/data")
    parser.add_argument("--include-wiki", action="store_true")
    parser.add_argument("--extract", action="store_true")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    claims_name, claims_size = FILES["claims"]
    download(f"{BASE}/{claims_name}", data_dir / claims_name, claims_size)
    if args.include_wiki:
        wiki_name, wiki_size = FILES["wiki"]
        archive = data_dir / wiki_name
        download(f"{BASE}/{wiki_name}", archive, wiki_size)
        if args.extract:
            target = data_dir / "wiki-pages"
            marker = target / ".complete"
            if not marker.exists():
                target.mkdir(parents=True, exist_ok=True)
                print(f"Extracting {archive} -> {target}", flush=True)
                with zipfile.ZipFile(archive) as bundle:
                    bundle.extractall(target)
                marker.touch()
            else:
                print(f"Using extracted snapshot at {target}")


if __name__ == "__main__":
    main()
