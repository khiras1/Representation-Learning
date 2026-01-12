import os
import zipfile
from pathlib import Path

import requests
from tqdm import tqdm

from src.config import MS_COCO_DIR

URLS = [
    "http://images.cocodataset.org/annotations/annotations_trainval2017.zip",
    "http://images.cocodataset.org/zips/val2017.zip"
    "http://images.cocodataset.org/zips/train2017.zip",
]
CHUNK_SIZE = 8192


def download_ms_coco(
    data_dir: str | Path = MS_COCO_DIR,
    skip_train: bool = False,
) -> None:
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)

    if skip_train:
        urls = URLS[:-1]
    else:
        urls = URLS

    for url in urls:
        filename = url.split("/")[-1]
        filepath = data_dir / filename

        print(f"Downloading {filename}...")

        response = requests.get(url, stream=True)
        response.raise_for_status()

        total_size = int(response.headers.get("content-length", 0))

        with open(filepath, "wb") as f:
            with tqdm(
                total=total_size,
                unit="iB",
                unit_scale=True,
                unit_divisor=1024,
                desc=filename,
            ) as pbar:
                for chunk in response.iter_content(chunk_size=CHUNK_SIZE):
                    if chunk:
                        size = f.write(chunk)
                        pbar.update(size)

        print(f"Extracting {filename}...")

        with zipfile.ZipFile(filepath, "r") as zip_ref:
            zip_ref.extractall(data_dir)

        os.remove(filepath)
        print(f"Removed {filename}")

    print("Done!")
