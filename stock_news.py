"""Headline-only selected-symbol news context, fetched off the chart render path."""
from datetime import datetime,timedelta
from email.utils import parsedate_to_datetime
from threading import Lock,Thread
from urllib.parse import urlencode,urlparse
from urllib.request import urlopen,Request
from urllib.error import URLError
from zoneinfo import ZoneInfo
import re,time,xml.etree.ElementTree as ET

ZONE=ZoneInfo('America/New_York')
NAMES={'NVDA':'Nvidia','TSLA':'Tesla','AAPL':'Apple','AMD':'AMD','META':'Meta Platforms','MSFT':'Microsoft','BABA':'Alibaba','RIVN':'Rivian','SOFI':'SoFi','PLTR':'Palantir','SPY':'S&P 500','QQQ':'Nasdaq 100'}
CATALYST=re.compile(r'\b(earnings|guidance|acquisition|acquires?|merger|contract|export controls?|export ban|investigation|antitrust|regulation|layoffs?|outage|recall|dividend|lawsuit|launch(?:es|ed)?|partnership|deal|revenue|sec filing|inflation|fomc|jobs report|rate cut|rate hike|federal reserve)\b',re.I)
SPECULATION=re.compile(r'\b(prediction|price target|stock forecast|could double|buy now|should you buy|stock to buy|reasons? to buy|will be.*stock|top stocks|better buy)\b',re.I)
_LOCK=Lock();_cache={};_next={};_busy=set()

def parse_rss(raw,now=None):
    now=now or datetime.now(ZONE); result=[]; seen=set()
    root=ET.fromstring(raw)
    if root.tag!='rss': raise ValueError('Invalid headline RSS')
    for item in root.findall('./channel/item'):
        title=(item.findtext('title') or '').strip();source=(item.findtext('source') or '').strip();url=(item.findtext('link') or '').strip()
        if not title or not source or urlparse(url).scheme!='https' or urlparse(url).netloc!='news.google.com':continue
        if not CATALYST.search(title) or SPECULATION.search(title):continue
        try:p=parsedate_to_datetime(item.findtext('pubDate')).astimezone(ZONE)
        except (ValueError,TypeError,AttributeError):continue
        if not now-timedelta(hours=30)<=p<=now+timedelta(minutes=5):continue
        clean=title.removesuffix(' - '+source).strip();key=re.sub(r'\W+','',clean.lower())
        if key in seen:continue
        seen.add(key);result.append({'title':clean,'source':source,'url':url,'time':p})
    return sorted(result,key=lambda x:x['time'],reverse=True)[:6]

def _fetch(ticker):
    try:
        query=f'{NAMES[ticker]} stock when:1d' if ticker=='SPY' or ticker=='QQQ' else f'{ticker} {NAMES[ticker]} stock when:1d'
        url='https://news.google.com/rss/search?'+urlencode({'q':query,'hl':'en-US','gl':'US','ceid':'US:en'})
        request=Request(url,headers={'User-Agent':'ApexFlow selected-stock news reader (10-minute cache)'})
        with urlopen(request,timeout=10) as response:items=parse_rss(response.read(2_000_000))
        with _LOCK:_cache[ticker]={'state':'ready','items':items,'fetched_at':datetime.now(ZONE)}
    except (URLError,OSError,ValueError,ET.ParseError) as exc:
        with _LOCK:_cache[ticker]={'state':'unavailable','items':[],'fetched_at':None}
    finally:
        with _LOCK:_busy.discard(ticker)

def headline_snapshot(ticker):
    if ticker not in NAMES:return {'state':'unavailable','items':[]}
    with _LOCK:
        if ticker not in _busy and time.monotonic()>=_next.get(ticker,0):
            _busy.add(ticker);_next[ticker]=time.monotonic()+600;Thread(target=_fetch,args=(ticker,),daemon=True).start()
        snap=_cache.get(ticker,{'state':'loading','items':[]})
        return {**snap,'items':list(snap['items'])}
