import unittest
from unittest.mock import patch

from benchmarks.data import corrected_label
from benchmarks.mer import evaluate
from benchmarks.metrics import final_answer, score, summarize


class ScoringTests(unittest.TestCase):
    def test_reasoning(self):
        row = dict(choices=["one", "two"], reference="B")
        for text in ("<think>A</think><answer>B</answer>", "A or B?\nAnswer: B", r"\boxed{B}"):
            self.assertTrue(score("mmlu_redux", dict(row, prediction=text))["correct"])
        for text in ("<think>Answer: B", "<answer>A</answer><answer>B</answer>", "Answer: A\nAnswer: B"):
            self.assertEqual(final_answer(text), "")

    def test_option_text(self):
        row = dict(choices=["Man", "Woman"], reference="Man")
        self.assertTrue(score("mmau", dict(row, prediction="(A) Man"))["correct"])
        self.assertFalse(score("mmau", dict(row, prediction="(B) Man"))["correct"])

    def test_missing_reference(self):
        row = dict(choices=["circle", "square"], reference="triangle", prediction="circle")
        result = score("mmau_pro", dict(row, subset="closed"))
        self.assertTrue(result["reference_mismatch"])
        self.assertFalse(result["correct"])

    def test_accuracy(self):
        rows = [dict(benchmark="mmau_pro", truncated=False, final="bird", correct=True),
                dict(benchmark="mmau_pro", truncated=True, final=None, correct=False),
                dict(benchmark="mmau_pro", truncated=False, pending_judge=True)]
        result = summarize(rows)
        self.assertEqual(result["closed_accuracy_pct"], 50)
        self.assertEqual(result["unparsed"], 1)
        self.assertEqual(result["pending_judge"], 1)

    def test_wer(self):
        rows = [dict(truncated=False, **score("librispeech", dict(reference=r, prediction=p)))
                for r, p in [("I'm a cat.", "i'm a dog"), ("Yes", "YES!")]]
        self.assertEqual(summarize(rows)["wer_pct"], 25)

    def test_correction(self):
        row = dict(error_type="wrong_groundtruth", choices=["x", "y", "x", "z"])
        self.assertEqual(corrected_label(dict(row, correct_answer="z")), "D")
        self.assertIsNone(corrected_label(dict(row, correct_answer="x")))

    @patch("benchmarks.mer.mappings", return_value=[{"joy": "joy", "fear": "fear"}] * 5)
    def test_emotion_metrics(self, _):
        predictions = {"a": dict(subset="meld", reference="joy", final="joy and fear"),
                       "b": dict(subset="ovmerdplus", reference=["joy"], final="joy and fear")}
        judgments = {k: dict(final=row["final"], emotions=["joy", "fear"]) for k, row in predictions.items()}
        result = evaluate(predictions, judgments, None)
        self.assertEqual(result["meld"], 100)
        self.assertAlmostEqual(result["ovmerdplus"], 200 / 3)
        self.assertNotIn("mean", result)
        judgments["a"]["final"] = "fear"
        with self.assertRaises(ValueError):
            evaluate(predictions, judgments, None)
