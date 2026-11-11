#!/usr/bin/env python3
"""Extract founder/entrepreneur responses from pilot corpus v1.

The extractor uses a source-specific parser for each document family. It keeps
the nearest available question or section as context, never assigns thesis
labels, and leaves all inclusion decisions for human review.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable


WORKSPACE = Path(__file__).resolve().parents[1]
DEFAULT_CORPUS = WORKSPACE / "data" / "pilot_corpus_v1"
EXTRACTION_VERSION = "1.0"

OUTPUT_FIELDS = [
    "response_id",
    "document_id",
    "sequence_in_document",
    "source_item_number",
    "founder_id",
    "source_id",
    "speaker_name",
    "speaker_role",
    "speaker_label",
    "language",
    "source_format",
    "context_type",
    "question_context",
    "founder_text",
    "start_timestamp",
    "word_count",
    "character_count",
    "paragraph_count",
    "extraction_method",
    "extraction_version",
    "auto_flags",
    "human_speaker_check",
    "human_text_check",
    "keep_for_annotation",
    "review_notes",
    "source_url",
    "text_path",
]


BRAZIL_TURN_RE = re.compile(
    r"^\[(?P<timestamp>\d{2}:\d{2}:\d{2})\]\s+"
    r"(?:\[(?P<bracket_speaker>[^\]]+)\]|(?P<plain_speaker>[^:\n]+)):"
    r"\s*(?P<text>.*?)"
    r"(?=^\[\d{2}:\d{2}:\d{2}\]\s+(?:\[[^\]]+\]|[^:\n]+):|\Z)",
    flags=re.MULTILINE | re.DOTALL,
)
BANGLADESH_ITEM_RE = re.compile(r"(?<!\d)(?P<number>\d{1,2})\.(?!\d)\s*")
BANGLADESH_SECTION_RE = re.compile(
    r"^Section\s+(?P<letter>[A-H]):\s*(?P<title>.+?)\s*$", flags=re.MULTILINE
)


def normalize_block(text: str) -> str:
    paragraphs = []
    for paragraph in re.split(r"\n\s*\n", text.strip()):
        cleaned = re.sub(r"[\t ]+", " ", paragraph).strip()
        if cleaned:
            paragraphs.append(cleaned)
    return "\n\n".join(paragraphs)


def word_count(text: str) -> int:
    return len(re.findall(r"\b[\w'-]+\b", text, flags=re.UNICODE))


def flags_for(text: str, *, question_missing: bool = False) -> str:
    flags: list[str] = []
    count = word_count(text)
    if count < 5:
        flags.append("short_response")
    if question_missing:
        flags.append("question_text_unavailable")
    return "; ".join(flags)


def base_row(document: dict, *, response_id: str, sequence: int) -> dict:
    return {
        "response_id": response_id,
        "document_id": document["document_id"],
        "sequence_in_document": sequence,
        "source_item_number": "",
        "founder_id": document["founder_id"],
        "source_id": document["source_id"],
        "speaker_name": document["speaker_name"],
        "speaker_role": document["speaker_role"],
        "speaker_label": "",
        "language": document["language"],
        "source_format": "",
        "context_type": "",
        "question_context": "",
        "founder_text": "",
        "start_timestamp": "",
        "word_count": 0,
        "character_count": 0,
        "paragraph_count": 0,
        "extraction_method": "",
        "extraction_version": EXTRACTION_VERSION,
        "auto_flags": "",
        "human_speaker_check": "Pending",
        "human_text_check": "Pending",
        "keep_for_annotation": "Pending",
        "review_notes": "",
        "source_url": document["source_url"],
        "text_path": document["text_path"],
    }


def finalize_row(row: dict, text: str) -> dict:
    founder_text = normalize_block(text)
    row["founder_text"] = founder_text
    row["word_count"] = word_count(founder_text)
    row["character_count"] = len(founder_text)
    row["paragraph_count"] = founder_text.count("\n\n") + 1 if founder_text else 0
    return row


def parse_brazil(document: dict, text: str) -> list[dict]:
    turns = []
    for match in BRAZIL_TURN_RE.finditer(text):
        speaker = (match.group("bracket_speaker") or match.group("plain_speaker")).strip()
        turns.append(
            {
                "timestamp": match.group("timestamp"),
                "speaker": speaker,
                "text": normalize_block(match.group("text")),
            }
        )
    if not turns:
        raise ValueError(f"No timestamped turns found in {document['document_id']}")

    rows: list[dict] = []
    last_interviewer_text = ""
    for turn in turns:
        speaker_key = turn["speaker"].casefold()
        if "interviewer" in speaker_key or "researcher" in speaker_key:
            last_interviewer_text = turn["text"]
            continue

        sequence = len(rows) + 1
        row = base_row(
            document,
            response_id=f"{document['document_id']}_T{sequence:03d}",
            sequence=sequence,
        )
        row.update(
            {
                "source_item_number": sequence,
                "speaker_label": turn["speaker"],
                "source_format": "timestamped_speaker_turns",
                "context_type": "preceding_interviewer_turn" if last_interviewer_text else "none",
                "question_context": last_interviewer_text,
                "start_timestamp": turn["timestamp"],
                "extraction_method": "timestamp_and_speaker_regex",
                "auto_flags": flags_for(turn["text"], question_missing=not bool(last_interviewer_text)),
            }
        )
        rows.append(finalize_row(row, turn["text"]))
    return rows


def section_for_position(section_matches: list[re.Match], position: int) -> str:
    preceding = [match for match in section_matches if match.start() < position]
    if not preceding:
        return "Section unavailable"
    latest = preceding[-1]
    return f"Section {latest.group('letter')}: {latest.group('title').strip()}"


def remove_trailing_section_header(text: str) -> str:
    return re.sub(
        r"(?:\n\s*)*Section\s+[A-H]:[^\n]*(?:\n\s*)*$",
        "",
        text,
        flags=re.IGNORECASE,
    ).strip()


def parse_bangladesh(document: dict, text: str) -> list[dict]:
    item_matches = list(BANGLADESH_ITEM_RE.finditer(text))
    numbers = [int(match.group("number")) for match in item_matches]
    expected = list(range(1, 34))
    if numbers != expected:
        raise ValueError(
            f"Expected numbered responses 1-33 in {document['document_id']}; found {numbers}"
        )
    section_matches = list(BANGLADESH_SECTION_RE.finditer(text))

    rows: list[dict] = []
    for index, match in enumerate(item_matches):
        item_number = int(match.group("number"))
        end = item_matches[index + 1].start() if index + 1 < len(item_matches) else len(text)
        answer = remove_trailing_section_header(text[match.end() : end])
        sequence = index + 1
        row = base_row(
            document,
            response_id=f"{document['document_id']}_A{sequence:03d}",
            sequence=sequence,
        )
        row.update(
            {
                "source_item_number": item_number,
                "speaker_label": document["speaker_name"],
                "source_format": "numbered_public_responses",
                "context_type": "section_only",
                "question_context": section_for_position(section_matches, match.start()),
                "extraction_method": "sequential_numbered_item_parser",
                "auto_flags": flags_for(answer, question_missing=True),
            }
        )
        rows.append(finalize_row(row, answer))
    return rows


def parse_indonesia(document: dict, text: str) -> list[dict]:
    paragraphs = [normalize_block(part) for part in re.split(r"\n\s*\n", text) if part.strip()]
    if not paragraphs:
        raise ValueError(f"No paragraphs found in {document['document_id']}")

    rows: list[dict] = []
    index = 1  # First paragraph is the document title.
    while index < len(paragraphs):
        question = paragraphs[index]
        if not question.endswith("?"):
            raise ValueError(
                f"Expected a question at paragraph {index + 1} in {document['document_id']}: {question[:80]!r}"
            )
        index += 1
        answer_parts: list[str] = []
        while index < len(paragraphs) and not paragraphs[index].endswith("?"):
            answer_parts.append(paragraphs[index])
            index += 1
        if not answer_parts:
            raise ValueError(f"Question without answer in {document['document_id']}: {question!r}")

        sequence = len(rows) + 1
        answer = "\n\n".join(answer_parts)
        row = base_row(
            document,
            response_id=f"{document['document_id']}_A{sequence:03d}",
            sequence=sequence,
        )
        row.update(
            {
                "source_item_number": sequence,
                "speaker_label": "Greenhouse entrepreneur",
                "source_format": "alternating_question_answer_paragraphs",
                "context_type": "preceding_question_paragraph",
                "question_context": question,
                "extraction_method": "alternating_paragraph_parser",
                "auto_flags": flags_for(answer),
            }
        )
        rows.append(finalize_row(row, answer))

    if len(rows) != 12:
        raise ValueError(f"Expected 12 Indonesian responses; found {len(rows)}")
    return rows


def parse_document(document: dict, text: str) -> list[dict]:
    document_id = document["document_id"]
    if document_id.startswith("BR_"):
        return parse_brazil(document, text)
    if document_id.startswith("BD_"):
        return parse_bangladesh(document, text)
    if document_id.startswith("ID_"):
        return parse_indonesia(document, text)
    raise ValueError(f"No parser configured for {document_id}")


def write_csv(path: Path, rows: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=OUTPUT_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def build(corpus_dir: Path) -> dict:
    manifest_path = corpus_dir / "metadata" / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    all_rows: list[dict] = []
    document_report: list[dict] = []

    for document in manifest["documents"]:
        text_path = WORKSPACE / document["text_path"]
        text = text_path.read_text(encoding="utf-8")
        rows = parse_document(document, text)
        if not rows or any(not row["founder_text"] for row in rows):
            raise ValueError(f"Empty extracted response in {document['document_id']}")
        if len({row["response_id"] for row in rows}) != len(rows):
            raise ValueError(f"Duplicate response ID inside {document['document_id']}")
        all_rows.extend(rows)
        document_report.append(
            {
                "document_id": document["document_id"],
                "source_id": document["source_id"],
                "language": document["language"],
                "source_format": rows[0]["source_format"],
                "response_count": len(rows),
                "response_word_count": sum(row["word_count"] for row in rows),
                "short_response_count": sum(
                    "short_response" in row["auto_flags"] for row in rows
                ),
                "question_text_unavailable_count": sum(
                    "question_text_unavailable" in row["auto_flags"] for row in rows
                ),
                "status": "Extracted; human review pending",
            }
        )

    if len({row["response_id"] for row in all_rows}) != len(all_rows):
        raise ValueError("Duplicate response IDs across corpus")

    processed_dir = corpus_dir / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)
    csv_path = processed_dir / "founder_responses_v1.csv"
    json_path = processed_dir / "founder_responses_v1.json"
    report_path = processed_dir / "extraction_report.json"
    write_csv(csv_path, all_rows)
    json_path.write_text(
        json.dumps(all_rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    source_counts = Counter(row["source_format"] for row in all_rows)
    language_counts = Counter(row["language"] for row in all_rows)
    flag_counts: defaultdict[str, int] = defaultdict(int)
    for row in all_rows:
        for flag in filter(None, (part.strip() for part in row["auto_flags"].split(";"))):
            flag_counts[flag] += 1

    report = {
        "extraction_version": EXTRACTION_VERSION,
        "corpus_name": manifest["corpus_name"],
        "document_count": len(manifest["documents"]),
        "response_count": len(all_rows),
        "response_word_count": sum(row["word_count"] for row in all_rows),
        "source_format_counts": dict(sorted(source_counts.items())),
        "language_counts": dict(sorted(language_counts.items())),
        "flag_counts": dict(sorted(flag_counts.items())),
        "human_review_status": "Pending",
        "documents": document_report,
        "outputs": {
            "csv": csv_path.relative_to(WORKSPACE).as_posix(),
            "json": json_path.relative_to(WORKSPACE).as_posix(),
        },
    }
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus-dir", type=Path, default=DEFAULT_CORPUS)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report = build(args.corpus_dir.resolve())
    print(f"Founder responses ready: {report['response_count']}")
    print(f"Response words: {report['response_word_count']}")
    print(f"Human review: {report['human_review_status']}")


if __name__ == "__main__":
    main()
