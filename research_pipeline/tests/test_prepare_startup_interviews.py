import csv
import tempfile
import unittest
from pathlib import Path

from research_pipeline.prepare_startup_interviews import (
    load_records,
    normalize_record,
    write_annotation_template,
)


class PrepareStartupInterviewsTests(unittest.TestCase):
    def test_normalize_record_preserves_text_and_leaves_labels_blank(self):
        row = normalize_record(
            {"instruction": "Question?", "output": "Founder answer.", "title": "Episode"},
            3,
        )

        self.assertEqual(row["sample_id"], "startup_interviews_000003")
        self.assertEqual(row["instruction"], "Question?")
        self.assertEqual(row["output"], "Founder answer.")
        self.assertEqual(row["label_ip"], "")
        self.assertEqual(row["label_go"], "")
        self.assertEqual(row["label_ceo"], "")

    def test_template_writes_rows_and_refuses_to_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "annotations.csv"
            count = write_annotation_template(
                [{"output": "A useful answer.", "title": "Episode"}], output
            )

            self.assertEqual(count, 1)
            with output.open(encoding="utf-8-sig", newline="") as handle:
                row = next(csv.DictReader(handle))
            self.assertEqual(row["output"], "A useful answer.")
            self.assertEqual(row["label_ip"], "")

            with self.assertRaises(FileExistsError):
                write_annotation_template([], output)
            self.assertEqual(output.read_text(encoding="utf-8-sig").count("A useful answer."), 1)

    def test_load_records_reports_invalid_json_line(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "bad.jsonl"
            source.write_text('{"output":"ok"}\nnot-json\n', encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "line 2"):
                list(load_records(source))

    def test_normalize_record_rejects_empty_text(self):
        with self.assertRaisesRegex(ValueError, "no output text"):
            normalize_record({"output": "  "}, 1)

    def test_invalid_input_does_not_leave_partial_template(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "annotations.csv"
            records = [{"output": "valid"}, {"output": ""}]

            with self.assertRaisesRegex(ValueError, "no output text"):
                write_annotation_template(records, output)

            self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
