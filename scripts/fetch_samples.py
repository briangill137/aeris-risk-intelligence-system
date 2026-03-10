"""
Fetch small satellite sample files when connectivity is available.
Falls back to synthetic demo rasters if download fails.
"""
from __future__ import annotations

import pathlib
import sys
import urllib.request

from ai.synth_data import generate_demo_rasters

SAMPLES = {
    "sentinel5p_gas.npy": "https://github.com/UNDataForum/synthetic-datasets/raw/main/atmospheric/sentinel5p_gas.npy",
    "sentinel3_aerosol.npy": "https://github.com/UNDataForum/synthetic-datasets/raw/main/atmospheric/sentinel3_aerosol.npy",
}


def download_or_fallback(data_dir: pathlib.Path) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    for fname, url in SAMPLES.items():
        dest = data_dir / fname
        if dest.exists():
            continue
        try:
            print(f"Downloading {fname} ...")
            urllib.request.urlretrieve(url, dest)
        except Exception as exc:  # noqa: BLE001
            print(f"Failed to download {fname}: {exc}")
    # If nothing downloaded, generate synthetic rasters
    if not any((data_dir / f).exists() for f in SAMPLES):
        print("No samples downloaded; generating synthetic demo rasters.")
        generate_demo_rasters(data_dir)


if __name__ == "__main__":
    target = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else pathlib.Path("data/demo")
    download_or_fallback(target)
