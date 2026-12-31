import unittest
from datetime import datetime
from zoneinfo import ZoneInfo
from stock_news import parse_rss
class HeadlineTests(unittest.TestCase):
    def test_only_recent_catalysts_no_predictions(self):
        raw=b'''<rss><channel><item><title>Company announces earnings - News</title><source>News</source><link>https://news.google.com/rss/articles/a</link><pubDate>Wed, 30 Dec 2026 19:00:00 GMT</pubDate></item><item><title>Prediction stock could double after earnings</title><source>Opinions</source><link>https://news.google.com/rss/articles/b</link><pubDate>Wed, 30 Dec 2026 19:00:00 GMT</pubDate></item></channel></rss>'''
        rows=parse_rss(raw,datetime(2026,12,30,21,0,tzinfo=ZoneInfo('America/New_York')))
        self.assertEqual(len(rows),1);self.assertEqual(rows[0]['title'],'Company announces earnings')
