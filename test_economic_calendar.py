import unittest
from datetime import datetime,timedelta
from zoneinfo import ZoneInfo
from economic_calendar import parse_export,calendar_context
ET=ZoneInfo('America/New_York')
NOW=datetime(2026,12,30,13,50,tzinfo=ET)
class CalendarTests(unittest.TestCase):
    def test_filter_red_us_and_timezone(self):
        rows=[{'title':'FOMC minutes','country':'USD','date':'2026-12-30T19:00:00+00:00','impact':'High'},{'title':'Low event','country':'USD','date':'2026-12-30T19:00:00+00:00','impact':'Low'},{'title':'Other','country':'JPY','date':'2026-12-30T19:00:00+00:00','impact':'High'}]
        events=parse_export(rows,NOW)
        self.assertEqual(len(events),1);self.assertEqual(events[0]['time'].hour,14)
        snap={'state':'ready','events':events,'fetched_at':NOW-timedelta(minutes=5)}
        self.assertEqual(len(calendar_context(snap,NOW)['active']),1)
        self.assertEqual(calendar_context(snap,NOW+timedelta(minutes=31))['active'],[])
        self.assertEqual(calendar_context({**snap,'state':'unavailable'},NOW)['state'],'unavailable')
    def test_old_export_rejected(self):
        with self.assertRaises(ValueError):parse_export([{'title':'old','date':'2026-12-01T12:00:00-05:00','country':'USD','impact':'High'}],NOW)
