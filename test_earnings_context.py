import unittest
from datetime import datetime,date,timedelta
from earnings_context import earnings_context,apply_earnings_guard,ET
class EarningsTests(unittest.TestCase):
    def setUp(self): self.now=datetime(2026,12,30,10,tzinfo=ET)
    def test_near_earnings(self):
        ctx=earnings_context("NVDA",{"state":"ready","dates":[date(2026,12,31)],"fetched_at":self.now},now=self.now)
        self.assertTrue(ctx["hold"])
        self.assertEqual(apply_earnings_guard({"execution_action":"CALL","action":"CALL","signal":"CALL"},ctx)["execution_action"],"WAIT")
    def test_future_clear(self):
        ctx=earnings_context("NVDA",{"state":"ready","dates":[date(2027,2,24)],"fetched_at":self.now},now=self.now)
        self.assertFalse(ctx["hold"])
    def test_unknown_or_old(self):
        for snap in ({},{"state":"ready","dates":[date(2027,2,24)],"fetched_at":self.now-timedelta(hours=3)}):
            self.assertTrue(earnings_context("NVDA",snap,now=self.now)["hold"])
    def test_etf(self):self.assertFalse(earnings_context("QQQ",{},now=self.now)["hold"])
    def test_headline_caution(self):
        self.assertTrue(earnings_context("NVDA",{},{"items":[{"title":"Nvidia reports earnings results","time":self.now-timedelta(hours=2)}]},now=self.now)["hold"])
        self.assertEqual(earnings_context("NVDA",{},{"items":[{"title":"Nvidia reports earnings results","time":self.now-timedelta(hours=2)}]},now=self.now)["state"],"caution")
    def test_does_not_override_existing_wait_or_no_trade(self):
        self.assertEqual(apply_earnings_guard({"execution_action":"DO NOT TRADE"},{"hold":True,"reason":"test"})["execution_action"],"DO NOT TRADE")
