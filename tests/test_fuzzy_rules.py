import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fuzzy_rules import CUTOFF, CUES, FuzzyFeatures, degrees, infer


class FuzzyRulesTest(unittest.TestCase):
    def check(self, label, high, low):
        for text, degree in zip(high, degrees(label, high)):
            self.assertGreaterEqual(degree, CUTOFF, text)
        for text, degree in zip(low, degrees(label, low)):
            self.assertLess(degree, CUTOFF, text)

    def test_invention_passion_needs_feeling_and_invention(self):
        self.check("label_ip", ["I love inventing new tools."],
                   ["I love my morning coffee.", "The prototype has two sensors.", "I do not love inventing."])

    def test_growth_needs_intent_not_only_past_growth(self):
        self.check("label_go", ["We plan to expand to new markets."], ["Sales grew 20% in 2023.", ""])

    def test_circular_needs_concrete_practice(self):
        self.check("label_ceo", ["We refurbish returned laptops for resale."],
                   ["Sustainability is important to us.", "We are exploring recycling options."])

    def test_degrees_stay_in_unit_interval_and_long_text_uses_best_sentence(self):
        for label, cues in CUES.items():
            for value in (0.0, 0.5, 1.0):
                self.assertTrue(0 <= infer(label, dict.fromkeys(cues, value)) <= 1)
        text = "We refurbish laptops."
        self.assertEqual(*degrees("label_ceo", [text, "Nothing here. " * 50 + text]))
        self.assertEqual(FuzzyFeatures("label_ceo").transform([text]).shape, (1, 1 + len(CUES["label_ceo"])))


if __name__ == "__main__":
    unittest.main()
