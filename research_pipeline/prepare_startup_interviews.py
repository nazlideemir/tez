"""Download the pinned startup-interviews dataset and create an annotation CSV."""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any, Iterable
from urllib.request import urlopen


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "startup_interviews"
DATASET_REVISION = "53b60be6fd664850b4d8bb4a653c81a93bf9e7c9"
DATASET_URL = (
    "https://huggingface.co/datasets/Glavin001/startup-interviews/"
    f"resolve/{DATASET_REVISION}/train.jsonl"
)

OUTPUT_FIELDS = (
    "sample_id",
    "title",
    "start",
    "instruction",
    "input",
    "output",
    "label_ip",
    "label_go",
    "label_ceo",
    "annotator",
    "review_notes",
)


def download_dataset(destination: Path) -> None:
    """Download the source file atomically, without replacing an existing copy."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        return

    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=destination.parent, prefix=f".{destination.name}.", delete=False
        ) as temp_file:
            temp_path = Path(temp_file.name)
            with urlopen(DATASET_URL, timeout=60) as response:
                shutil.copyfileobj(response, temp_file)
        os.replace(temp_path, destination)
    except Exception:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
        raise


def load_records(source: Path) -> Iterable[dict[str, Any]]:
    with source.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON on line {line_number} of {source}"
                ) from error
            if not isinstance(record, dict):
                raise ValueError(f"Expected a JSON object on line {line_number}")
            yield record


def normalize_record(record: dict[str, Any], index: int) -> dict[str, str]:
    if not str(record.get("output") or "").strip():
        raise ValueError(f"Dataset row {index} has no output text")

    normalized = {
        field: str(record.get(field) or "").strip()
        for field in ("title", "start", "instruction", "input", "output")
    }
    return {
        "sample_id": f"startup_interviews_{index:06d}",
        **normalized,
        "label_ip": "",
        "label_go": "",
        "label_ceo": "",
        "annotator": "",
        "review_notes": "",
    }


def write_annotation_template(records: Iterable[dict[str, Any]], destination: Path) -> int:
    if destination.exists():
        raise FileExistsError(
            f"Refusing to overwrite {destination}; it may contain human annotations."
        )

    destination.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8-sig",
            newline="",
            dir=destination.parent,
            prefix=f".{destination.name}.",
            delete=False,
        ) as handle:
            temp_path = Path(handle.name)
            writer = csv.DictWriter(handle, fieldnames=OUTPUT_FIELDS)
            writer.writeheader()
            for count, record in enumerate(records, start=1):
                writer.writerow(normalize_record(record, count))

        if count == 0:
            raise ValueError("The dataset contains no records")
        os.link(temp_path, destination)
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
    return count


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--raw-file",
        type=Path,
        default=DATA_DIR / "raw" / "train.jsonl",
        help="Local path for the downloaded JSONL source",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DATA_DIR / "annotation_template.csv",
        help="New annotation CSV path (existing files are never overwritten)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    download_dataset(args.raw_file)
    count = write_annotation_template(load_records(args.raw_file), args.output)
    print(f"Annotation template created: {args.output} ({count} rows)")
    print(f"Dataset revision: {DATASET_REVISION}")
    print("Labels are intentionally blank and require human annotation.")


if __name__ == "__main__":
    main()
