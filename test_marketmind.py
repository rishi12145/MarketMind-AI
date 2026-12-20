import tempfile
import unittest
from pathlib import Path
from backend.engine import ROOT, investigate


class InvestigationTests(unittest.TestCase):
    def test_demo_evidence(self):
        report = investigate(ROOT / "datasets")
        self.assertEqual(report["signals"][0]["change"], -20.1)
        self.assertEqual(len(report["signals"][0]["evidence"]), 4)
        self.assertEqual(report["opportunities"][0]["mentions"], 2)
        self.assertTrue(report["opportunities"][0]["headlines"])

    def test_duplicate_and_invalid_price(self):
        with tempfile.TemporaryDirectory() as folder:
            Path(folder, "test.csv").write_text(
                "date,product,retailer,price\n2026-01-01,A,B,5\n"
                "2026-01-01,A,B,5\n2026-01-02,A,B,nan\n"
            )
            report = investigate(Path(folder))
        self.assertEqual(len(report["series"][0]["history"]), 1)
        self.assertEqual(len(report["issues"]), 1)
        self.assertFalse(report["signals"])
