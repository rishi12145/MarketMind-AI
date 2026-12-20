import unittest
from unittest.mock import patch
from backend import market_ml as ml


class MLTests(unittest.TestCase):
    def test_rank_ties_filters_empty_and_preserves_provenance(self):
        docs = [dict(id="b",title="Battery",text="charging case",url="https://example.org/b"),
                dict(id="a",title="Battery",text="charging case",url="https://example.org/a"),
                dict(id="c",title="unrelated",text="sound",url="https://example.org/c")]
        with patch.dict("os.environ", {"MARKET_EMBEDDING_MODEL":""}):
            result=ml.rank("charging",docs)
        self.assertEqual([r["id"] for r in result],["a","b"])
        self.assertEqual(result[0]["url"],docs[1]["url"])
        self.assertFalse(ml.rank("",docs))
        self.assertNotIn("score",docs[0])

    def test_mismatch_model_name(self):
        self.assertFalse(ml.match_entities("Buds Pro 2","Buds Pro 3")["matched"])
        self.assertTrue(ml.match_entities("Alpha Buds Pro 2","alpha buds pro 2")["matched"])

    def test_nb_can_abstain(self):
        model=ml.train_nb([("wonderful quality",1),("awful build",0)])
        self.assertEqual(ml.predict_nb("quality",model)["label"],"positive")
        self.assertEqual(ml.predict_nb("painful",model)["label"],"unknown")

    def test_aspect_excerpt(self):
        with patch.object(ml,"sentiment",return_value={"label":"unknown","method":"test","confidence":None}):
            result=ml.aspect_sentiments("Battery lasts hours. Comfort is poor.")
        self.assertEqual([r["aspect"] for r in result],["battery","comfort"])
        self.assertEqual(result[0]["excerpt"],"Battery lasts hours.")

    def test_topic_evidence_has_unique_partition(self):
        records=[dict(id=str(i),title="charging battery" if i<4 else "microphone voice",text="") for i in range(8)]
        groups=ml.discover_topics(records)
        self.assertEqual(len(groups),2)
        self.assertEqual(sorted(i for g in groups for i in g["evidence"]),sorted(r["id"] for r in records))

    def test_date_filter_excludes_unknown_and_deduplicates(self):
        rows=[dict(id="a",title="buds",text="",date="2024-01-01",kind="product"),
              dict(id="b",title="buds",text="",date=None,kind="product")]
        with patch.dict("os.environ", {"MARKET_EMBEDDING_MODEL":""}):
            matched=ml.search_evidence("buds",rows+rows,after="2024-01-01")
        self.assertEqual([r["id"] for r in matched],["a"])
