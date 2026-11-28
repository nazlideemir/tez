"""Regression tests use synthetic fixtures only, never thesis observations."""
import csv
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

MODULE_PATH = Path(__file__).resolve().parents[1] / "train_baseline.py"
SPEC = importlib.util.spec_from_file_location("baseline_under_test", MODULE_PATH)
baseline = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(baseline)


class BaselineTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.csv = self.root / "annotations.csv"

    def tearDown(self):
        self.temp.cleanup()

    def save(self, rows):
        with self.csv.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    def fixture(self, n=48):
        return [{"sample_id": f"s{i}", "title": f"source {i}",
                 "instruction": "promptonlymarker", "input": "questiononlymarker",
                 "output": f"response number{i} " + ("invent joyful " if i % 2 else "routine work ") + ("expand markets " if i % 3 else "maintain scale ") + ("recycle priority " if i % 4 else "linear materials "),
                 "label_ip": str(i % 2), "label_go": str(int(i % 3 != 0)),
                 "label_ceo": str(int(i % 4 != 0))} for i in range(n)]

    def test_output_only_ignores_prompt(self):
        text = baseline.combine_text(self.fixture(1)[0])
        self.assertNotIn("promptonlymarker", text)
        self.assertNotIn("questiononlymarker", text)

    def test_unknown_and_blank_are_excluded_not_negative(self):
        rows = self.fixture(3)
        rows[0]["label_go"] = "U"
        rows[1]["label_ip"] = ""
        self.save(rows)
        labeled, skipped = baseline.read_labeled_rows(self.csv)
        self.assertEqual(skipped, 2)
        self.assertEqual([r["sample_id"] for r in labeled], ["s2"])

    def test_missing_title_cannot_fall_back_to_sample_id(self):
        rows = self.fixture(1)
        rows[0]["title"] = "  "
        self.save(rows)
        with self.assertRaisesRegex(ValueError, "Blank title"):
            baseline.read_labeled_rows(self.csv)

    def test_malformed_csv_and_duplicate_headers_fail(self):
        self.csv.write_text("title,output,label_ip,label_go,label_ceo\na,text,1,0\n")
        with self.assertRaisesRegex(ValueError, "Malformed"):
            baseline.read_labeled_rows(self.csv)
        self.csv.write_text("title,output,label_ip,label_go,label_ceo,label_ceo\na,text,1,0,0,0\n")
        with self.assertRaisesRegex(ValueError, "Duplicate CSV"):
            baseline.read_labeled_rows(self.csv)

    def test_duplicates_merge_transitively_and_conflicts_fail(self):
        rows = self.fixture(4)
        for row in rows:
            row.update(label_ip="0", label_go="0", label_ceo="0")
        rows[0].update(title="A", output="shared one")
        rows[1].update(title="B", output=" SHARED   ONE ")
        rows[2].update(title="B", output="shared two")
        rows[3].update(title="C", output="shared two")
        self.save(rows)
        labeled, _ = baseline.read_labeled_rows(self.csv)
        unique, duplicates = baseline.deduplicate_and_group(labeled)
        self.assertEqual(len(unique), 2)
        self.assertEqual(len(duplicates), 2)
        self.assertEqual(len({r["_split_group"] for r in labeled}), 1)
        rows[1]["label_ip"] = "1"
        self.save(rows)
        labeled, _ = baseline.read_labeled_rows(self.csv)
        with self.assertRaisesRegex(ValueError, "Conflicting labels"):
            baseline.deduplicate_and_group(labeled)

    def test_metrics_no_test_positives_do_not_claim_success(self):
        metric = baseline.binary_metrics([0, 0, 0], [0, 0, 0])
        self.assertEqual(metric["accuracy"], 1)
        self.assertIsNone(metric["f1"])
        self.assertIsNone(metric["recall"])
        self.assertIsNone(metric["precision"])
        self.assertIsNone(metric["balanced_accuracy"])
        self.assertFalse(metric["positive_class_evaluable"])
        false_alarm = baseline.binary_metrics([0, 0], [1, 0])
        self.assertEqual(false_alarm["precision"], 0)
        self.assertEqual(false_alarm["confusion_matrix"]["fp"], 1)

    def test_go_numbers_match_user_report(self):
        truth = [1] * 11 + [0] * 80
        prediction = [1] * 5 + [0] * 6 + [1] + [0] * 79
        metric = baseline.binary_metrics(truth, prediction)
        self.assertEqual(metric["confusion_matrix"], {"tn":79,"fp":1,"fn":6,"tp":5})
        self.assertAlmostEqual(metric["f1"], 0.5882352941176471)
        self.assertAlmostEqual(metric["precision"], 5/6)
        self.assertAlmostEqual(metric["recall"], 5/11)

    def test_api_validates_arguments(self):
        for test_size in (0, 1, float("nan")):
            with self.assertRaisesRegex(ValueError, "test-size"):
                baseline.evaluate(self.csv, self.root / "out", test_size, 42)

    def test_end_to_end_reproducible_serializable_and_no_leakage(self):
        import joblib
        rows = self.fixture()
        rows.append({**rows[0], "sample_id": "copy0", "title": "different title"})
        self.save(rows)
        one = baseline.evaluate(self.csv, self.root / "one", .25, 42)
        two = baseline.evaluate(self.csv, self.root / "two", .25, 42)
        self.assertEqual(one, two)
        self.assertEqual(one["rows_removed_duplicate"], 1)
        self.assertEqual(one["rows_used"], 48)
        manifest = json.loads((self.root / "one/split_manifest.json").read_text())
        source_splits = {}
        for row in manifest["rows"]:
            source_splits.setdefault(row["split_group"], set()).add(row["split"])
        self.assertTrue(all(len(v) == 1 for v in source_splits.values()))
        assignments = {r["record_id"]: r["split"] for r in manifest["rows"]}
        self.assertEqual(assignments["s0"], assignments["copy0"])
        bundle = joblib.load(self.root / "one/startup_interviews_svm.joblib")
        terms = bundle["model"].named_steps["tfidf"].vocabulary_
        self.assertNotIn("promptonlymarker", terms)
        self.assertNotIn("questiononlymarker", terms)
        with (self.root / "one/test_predictions.csv").open(encoding="utf-8-sig") as handle:
            test = list(csv.DictReader(handle))
        held_out = {r["record_id"] for r in test}
        train = {r["record_id"] for r in manifest["rows"] if r["split"] == "train"}
        self.assertTrue(held_out.isdisjoint(train))
        for row in rows[:48]:
            if row["sample_id"] in held_out:
                self.assertNotIn(f"number{row['sample_id'][1:]}", terms)
        texts = [next(r["output"] for r in rows if r["sample_id"] == p["record_id"]) for p in test]
        predicted = bundle["model"].predict(texts).tolist()
        expected = [[int(p[f"{label}_pred"]) for label in baseline.LABEL_FIELDS] for p in test]
        self.assertEqual(predicted, expected)
        self.assertEqual(bundle["text_fields"], ("output",))
        json.dumps(one, allow_nan=False)
        with self.assertRaises(FileExistsError):
            baseline.evaluate(self.csv, self.root / "one", .25, 42)

    def test_missing_training_class_fails_without_seed_shopping(self):
        rows = self.fixture()
        for row in rows:
            row["label_ceo"] = "0"
        self.save(rows)
        with self.assertRaisesRegex(ValueError, "Training split for label_ceo needs both classes"):
            baseline.evaluate(self.csv, self.root / "out", .25, 42)
        self.assertFalse((self.root / "out").exists())

    def test_empty_test_class_is_explicit_in_export(self):
        from sklearn.model_selection import GroupShuffleSplit
        rows = self.fixture()
        groups = [baseline.normalize(r["title"]) for r in rows]
        train, test = next(GroupShuffleSplit(test_size=.25, random_state=42).split(rows, groups=groups))
        for row in rows:
            row["label_ceo"] = "0"
        rows[int(train[0])]["label_ceo"] = "1"
        self.save(rows)
        report = baseline.evaluate(self.csv, self.root / "out", .25, 42)
        self.assertIsNone(report["per_label"]["label_ceo"]["f1"])
        self.assertIsNone(report["per_label"]["label_ceo"]["recall"])
        self.assertNotIn("label_ceo", report["macro_f1_included_labels"])
        self.assertTrue(any("no test positives" in s for s in report["warnings"]))


if __name__ == "__main__":
    unittest.main()
