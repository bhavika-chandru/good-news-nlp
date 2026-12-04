"""Download the Upworthy Research Archive package files from OSF into data/raw/.

    python data/scripts/download_data.py                 # exploratory file only
    python data/scripts/download_data.py --confirmatory  # also the confirmatory file

The archive (Matias et al., 2021, CC BY 4.0) lives at https://osf.io/jd64p/. The
script walks the project's OSF storage through the public OSF API and downloads the
files by name. If OSF changes its layout or the network blocks it, download the
files by hand from the link above (folder `upworthy-archive-datasets/`) into data/raw/.

The confirmatory file should not be opened until the final evaluation.
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from pathlib import Path

API_ROOT = "https://api.osf.io/v2/nodes/jd64p/files/osfstorage/"
FILES = {
    "exploratory": "upworthy-archive-exploratory-packages-03.12.2020.csv",
    "confirmatory": "upworthy-archive-confirmatory-packages-03.12.2020.csv",
}
RAW_DIR = Path(__file__).resolve().parents[1] / "raw"
EXPECTED_COLUMNS = {"clickability_test_id", "headline", "impressions", "clicks"}


def get_json(url: str) -> dict:
    """GET a JSON document from the OSF API."""
    with urllib.request.urlopen(url, timeout=60) as response:
        return json.load(response)


def find_download_links(url: str, wanted: set[str], found: dict[str, str] | None = None,
                        depth: int = 0) -> dict[str, str]:
    """Recursively search an OSF folder listing for the wanted file names; return name -> download URL."""
    found = {} if found is None else found
    while url and depth < 4 and len(found) < len(wanted):
        page = get_json(url)
        for item in page.get("data", []):
            attrs = item.get("attributes", {})
            if attrs.get("kind") == "file" and attrs.get("name") in wanted:
                found[attrs["name"]] = item["links"]["download"]
            elif attrs.get("kind") == "folder":
                sub = item["relationships"]["files"]["links"]["related"]["href"]
                find_download_links(sub, wanted, found, depth + 1)
        url = page.get("links", {}).get("next")
    return found


def check_file(path: Path) -> None:
    """Make sure the download is the package CSV and not an error page."""
    header = path.open(encoding="utf-8", errors="replace").readline()
    missing = EXPECTED_COLUMNS - set(header.strip().split(","))
    if missing:
        raise SystemExit(f"{path.name} does not look like the archive (missing columns {missing}).")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--confirmatory", action="store_true", help="Also download the confirmatory file")
    args = parser.parse_args()

    names = [FILES["exploratory"]] + ([FILES["confirmatory"]] if args.confirmatory else [])
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    todo = [n for n in names if not (RAW_DIR / n).exists()]
    if not todo:
        print("All requested files are already in data/raw/.")
        return

    try:
        links = find_download_links(API_ROOT, set(todo))
    except OSError as e:
        sys.exit(f"Could not reach OSF ({e}). Download the files by hand from https://osf.io/jd64p/ into data/raw/.")

    for name in todo:
        if name not in links:
            sys.exit(f"{name} not found on OSF. Download it by hand from https://osf.io/jd64p/ into data/raw/.")
        target = RAW_DIR / name
        print(f"Downloading {name} ...")
        urllib.request.urlretrieve(links[name], target)
        check_file(target)
        print(f"  saved {target} ({target.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
