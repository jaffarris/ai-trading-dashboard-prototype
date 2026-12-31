import unittest
import pandas as pd
from indicators import assess_data_quality, calculate_indicators

def bars(when, vol=100):
    t = pd.Timestamp(when,tz="America/New_York")
    return pd.DataFrame({"Open":[10.],"High":[11.],"Low":[9.],"Close":[10.],"Volume":[vol]},index=pd.DatetimeIndex([t]))

class TestDataSafeguards(unittest.TestCase):
    def test_prior_date_is_stale(self):
        self.assertTrue(assess_data_quality(bars("2026-12-28 15:55"),"5m",pd.Timestamp("2026-12-29 10:00",tz="America/New_York"))["delayed"])
    def test_closed_session_is_not_actionable(self):
        self.assertTrue(assess_data_quality(bars("2026-12-28 15:55"),"5m",pd.Timestamp("2026-12-28 16:04",tz="America/New_York"))["delayed"])
    def test_recent_regular_bar(self):
        self.assertFalse(assess_data_quality(bars("2026-12-28 10:00"),"5m",pd.Timestamp("2026-12-28 10:05",tz="America/New_York"))["delayed"])
    def test_vwap_does_not_carry_previous_day(self):
        frame=pd.concat([bars("2026-12-28 15:55"),bars("2026-12-29 09:30",0)])
        self.assertTrue(pd.isna(calculate_indicators(frame).VWAP.iloc[-1]))

if __name__ == "__main__": unittest.main()
