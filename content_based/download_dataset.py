from __future__ import annotations

import argparse
import logging
import shutil
import zipfile
from pathlib import Path
from urllib.request import urlretrieve


DEFAULT_URL = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download MovieLens dataset")
    parser.add_argument(
        "--url",
        type=str,
        default=DEFAULT_URL,
        help="Dataset URL",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data"),
        help="Directory where dataset will be extracted",
    )
    parser.add_argument(
        "--trace",
        action="store_true",
        help="Enable trace logs",
    )
    return parser.parse_args()


def download_and_extract(url: str, output_dir: Path) -> Path:
    logger.info("Preparing output directory: %s", output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    zip_path = output_dir / "movielens.zip"
    logger.info("Archive path: %s", zip_path)

    print(f"Downloading dataset from: {url}")
    urlretrieve(url, zip_path)
    print(f"Saved archive to: {zip_path}")

    with zipfile.ZipFile(zip_path, "r") as zip_ref:
        zip_ref.extractall(output_dir)
    print(f"Extracted to: {output_dir}")

    zip_path.unlink(missing_ok=True)

    extracted_dir = output_dir / "ml-latest-small"
    if not extracted_dir.exists():
        raise RuntimeError("Extraction finished but expected folder not found.")
    return extracted_dir


def main() -> None:
    args = parse_args()
    logging.basicConfig(
        level=logging.INFO if args.trace else logging.WARNING,
        format="[%(levelname)s] %(message)s",
    )
    logger.info("Starting dataset download with url=%s", args.url)
    extracted_dir = download_and_extract(args.url, args.output_dir)

    movies_csv = extracted_dir / "movies.csv"
    ratings_csv = extracted_dir / "ratings.csv"
    print("\nDataset ready.")
    print(f"- Movies file: {movies_csv}")
    print(f"- Ratings file: {ratings_csv}")

    # Keep a tiny copy of the dataset structure info for convenience.
    manifest = args.output_dir / "README_DATA.txt"
    logger.info("Writing dataset manifest: %s", manifest)
    manifest.write_text(
        "MovieLens small dataset was downloaded automatically.\n"
        f"Location: {extracted_dir}\n"
        "Use movies.csv with recommender.py.\n"
    )

    # Ensure downloader does not leave empty directories from failed runs.
    temp_dir = args.output_dir / "__pycache__"
    if temp_dir.exists():
        logger.info("Removing temp cache directory: %s", temp_dir)
        shutil.rmtree(temp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
