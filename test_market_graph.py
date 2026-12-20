import unittest
from backend.market_graph import InvestigationCancelled, run, verified


class Offline:
    def plan(self, *args):
        raise OSError("Offline by test design")


def review(i, text):
    return {"id":str(i),"kind":"review","text":text,"title":"Battery endurance",
            "url":"https://example.org/item/"+str(i),"source":"test fixture","date":None}


class ResearchGraphTests(unittest.TestCase):
    def test_changed_archive_digest_is_rejected(self):
        row=review(1,"The battery failed.")
        row.update(source_sha256="invalid",source_url="https://example.org/feed")
        result=run("battery complaints",[row],{},planner=Offline(),max_rounds=1)
        self.assertEqual(result["findings"],[])

    def test_checkpoint_resume_does_not_repeat_planning(self):
        checkpoints=[]
        rows=[review(1,"The battery failed."),review(2,"Battery life was excellent.")]
        original=run("battery complaints",rows,{},planner=Offline(),checkpoint=checkpoints.append)
        resumed=run("battery complaints",rows,{},planner=Offline(),resume=checkpoints[0])
        self.assertEqual(original["findings"],resumed["findings"])
        self.assertEqual(sum(ev["tool"]=="plan" for ev in resumed["trace"]),1)

    def test_same_date_price_contradiction_is_reported(self):
        records=[dict(review(i,"Observed price for the earbuds."),kind="product",
                      price=price,currency="INR",date="2026-12-01",product_id="test",
                      geography="India") for i,price in [(1,100),(2,120)]]
        result=run("Compare the price of earbuds",records,{},planner=Offline(),max_rounds=1)
        self.assertEqual(len(result["conflicts"]),1)
        self.assertIn("pricing",result["gaps"])
        prices=next(a for a in result["analysis"] if a["measure"]=="retrieved listing prices")
        self.assertEqual(prices["median"],110)

    def test_sparse_evidence_triggers_followup_and_verification(self):
        events=[]
        checkpoints=[]
        records=[review(1,"The battery failed.")]
        result=run("customer battery complaints",records,{},planner=Offline(),
                   acquire=lambda query:[review(2,"Battery stopped charging.")],
                   on_event=events.append,checkpoint=checkpoints.append)
        self.assertEqual(result["round"],2)
        self.assertEqual(result["provider"]["mode"],"deterministic")
        self.assertTrue(any(e["tool"]=="collect" for e in events))
        self.assertEqual({f["id"] for f in result["findings"]},{"1","2"})
        self.assertTrue(result["recommendations"])
        self.assertEqual(checkpoints[-1]["completed_stage"],"strategy")
        for finding in result["findings"]:
            self.assertIn(finding["quote"], ("Battery stopped charging.","The battery failed."))

    def test_rejects_changed_quote_and_unsafe_citation(self):
        source=review(1,"Battery life was good.")
        self.assertFalse(verified({"url":source["url"],"quote":"Life was poor."},source))
        source["url"]="javascript:alert(1)"
        self.assertFalse(verified({"url":source["url"],"quote":source["text"]},source))

    def test_budget_and_no_unsupported_findings(self):
        r=run("compare pricing",[],{},planner=Offline(),max_rounds=1)
        self.assertEqual(r["findings"],[])
        self.assertEqual(r["recommendations"],[])
        self.assertTrue(r["gaps"])

    def test_cancellation_stops_before_planning(self):
        with self.assertRaises(InvestigationCancelled):
            run("battery",[],{},planner=Offline(),cancelled=lambda:True)
