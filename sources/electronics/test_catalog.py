"""Offline regression tests for bounded ingestion and provenance fidelity."""
import io
import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from backend import catalog


class CatalogTests(unittest.TestCase):
    def test_uci_preserves_source_line_and_label(self):
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as archive:
            archive.writestr("sentiment labelled sentences/amazon_cells_labelled.txt",
                             "Phone case example.\t1\nHeadset fixture text.\t0\n")
        records = list(catalog.reviews(buffer.getvalue()))
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["sentiment_label"], 0)
        self.assertEqual(records[0]["id"], "uci-audio-2")
        self.assertIsNone(records[0]["date"])

    def test_refresh_verify_tampering_and_recovery(self):
        payload = json.dumps({"hits":[{"objectID":"42","title":"Earbuds test fixture",
                                      "created_at":"2021-11-10T12:00:00Z"}]}).encode()
        with tempfile.TemporaryDirectory() as folder, patch.object(catalog, "ROOT", Path(folder)):
            with patch.object(catalog, "fetch", return_value=payload):
                self.assertTrue(catalog.refresh("hn-earbuds")["ok"])
            saved = catalog.load_records()[0]
            self.assertTrue(catalog.verify_record(saved))
            self.assertFalse(catalog.verify_record(dict(saved, text="tampered")))
            with patch.object(catalog, "fetch", side_effect=OSError("offline")):
                status = catalog.refresh("hn-earbuds")
                self.assertFalse(status["ok"])
                self.assertIsNotNone(status["last_success"])
            self.assertEqual(catalog.load_records(), [saved])
            (catalog.ROOT / "archive" / saved["source_sha256"]).write_bytes(b"tampered")
            self.assertFalse(catalog.verify_record(saved))

    def test_measurement_index_is_not_an_offer(self):
        rows=list(catalog.measured_models(b"- [Fixture Wireless Buds](./fixture)\n- [Generic cable](./cable)"))
        self.assertEqual(len(rows),1)
        self.assertNotIn("price",rows[0])
        self.assertIn("#L1",rows[0]["url"])

    def test_album_or_non_audio_review_does_not_pass_customer_filter(self):
        payload = {"hits":[{"objectID":"42","title":"Tech markets","created_at":"2020-01-01"}]}
        self.assertFalse(list(catalog.discussions(json.dumps(payload).encode())))
