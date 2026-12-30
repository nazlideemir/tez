"""Add document-level source groups to the startup interview annotation CSV."""

import argparse
import csv
from pathlib import Path
from urllib.parse import parse_qsl, urlencode, urlsplit

from train_baseline import normalize

GROUP_FIELD = "source_group_id"
REQUIRED_FIELDS = {"sample_id", "title", "source_url"}
TRACKING_PARAMETERS = {"fbclid", "gclid", "trk", "mc_cid", "mc_eid"}


def source_group(row):
    title = normalize(row["title"])
    if not title:
        raise ValueError(f"Blank source title: {row['sample_id']}")
    if row["sample_id"].startswith("startup_interviews_"):
        # This dataset stores section titles after a spaced hyphen, without video IDs.
        return "upstream:" + title.partition(" - ")[0]
    if not row["source_url"].strip():
        # Earlier interview excerpts have a shared inventor/firm title but no URL column value.
        return "title:" + title
    url = urlsplit(row["source_url"].strip())
    if url.scheme not in {"http", "https"} or not url.hostname:
        raise ValueError(f"Invalid source URL for {row['sample_id']}")
    parameters = sorted((key, value) for key, value in parse_qsl(url.query, keep_blank_values=True)
                        if not key.casefold().startswith("utm_") and key.casefold() not in TRACKING_PARAMETERS)
    query = "?" + urlencode(parameters) if parameters else ""
    return "url:" + url.netloc.casefold().removeprefix("www.") + url.path.rstrip("/") + query


def generate(input_path, output_path):
    with input_path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames or []
        if not REQUIRED_FIELDS.issubset(fields) or GROUP_FIELD in fields or len(set(fields)) != len(fields):
            raise ValueError("Expected a unique CSV header containing IDs, titles and URLs, without a source group column.")
        rows = list(reader)
    sample_ids = set()
    for row in rows:
        if None in row or None in row.values():
            raise ValueError("Malformed CSV record.")
        sample_id = row["sample_id"].strip()
        if not sample_id or sample_id in sample_ids:
            raise ValueError(f"Missing or duplicate sample ID: {sample_id!r}")
        sample_ids.add(sample_id)
        row[GROUP_FIELD] = source_group(row)
    with output_path.open("x", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=[*fields, GROUP_FIELD])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    generate(args.input, args.output)
