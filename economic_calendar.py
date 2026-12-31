"""Forex Factory weekly economic calendar, refreshed off the chart render path."""
from __future__ import annotations
from datetime import datetime,timedelta
from threading import Lock,Thread
from zoneinfo import ZoneInfo
import time
import json
from urllib.request import Request,urlopen
from urllib.error import URLError

ET=ZoneInfo('America/New_York')
SOURCE='https://www.forexfactory.com/calendar'
EXPORT='https://nfs.faireconomy.media/ff_calendar_thisweek.json'
REFRESH_INTERVAL=3600
_lock=Lock()
_snapshot={'state':'loading','events':[],'fetched_at':None,'error':None}
_next_attempt=0.0
_fetching=False

def parse_export(payload,now=None):
    if not isinstance(payload,list) or not payload:
        raise ValueError('Calendar export is empty or invalid')
    now=(now or datetime.now(ET)).astimezone(ET)
    sunday=now.date()-timedelta(days=(now.weekday()+1)%7)
    week_end=sunday+timedelta(days=7)
    dates=[]; events=[]
    for row in payload:
        if not isinstance(row,dict): continue
        try:
            stamp=datetime.fromisoformat(str(row['date']))
            if stamp.tzinfo is None: continue
            stamp=stamp.astimezone(ET); dates.append(stamp.date())
        except (KeyError,TypeError,ValueError): continue
        if not sunday<=stamp.date()<week_end or row.get('country')!='USD' or str(row.get('impact','')).lower()!='high': continue
        title=str(row.get('title','')).strip()
        if not title: continue
        events.append({'title':title,'time':stamp,'forecast':str(row.get('forecast','') or ''),'previous':str(row.get('previous','') or '')})
    if not any(sunday<=d<week_end for d in dates):
        raise ValueError('Calendar export does not cover the current Eastern Time week')
    return sorted(events,key=lambda row:row['time'])

def _fetch():
    global _snapshot,_fetching
    try:
        request=Request(EXPORT,headers={'User-Agent':'ApexFlow economic calendar reader (hourly cache)'})
        with urlopen(request,timeout=10) as response:
            events=parse_export(json.loads(response.read(2_000_000)))
        with _lock: _snapshot={'state':'ready','events':events,'fetched_at':datetime.now(ET),'error':None}
    except (URLError,OSError,ValueError,TypeError) as exc:
        with _lock: _snapshot={**_snapshot,'state':'unavailable','error':str(exc)[:160]}
    finally:
        with _lock: _fetching=False

def snapshot():
    """Nonblocking snapshot. At most one request per hour, shared across sessions."""
    global _next_attempt,_fetching
    with _lock:
        if not _fetching and time.monotonic()>=_next_attempt:
            _fetching=True; _next_attempt=time.monotonic()+REFRESH_INTERVAL
            Thread(target=_fetch,daemon=True,name='economic-calendar').start()
        return {**_snapshot,'events':list(_snapshot['events'])}

def calendar_context(snap,now=None,window_minutes=15):
    now=(now or datetime.now(ET)).astimezone(ET)
    fetched=snap.get('fetched_at')
    valid=snap.get('state')=='ready' and fetched is not None and 0<=(now-fetched).total_seconds()<=7200
    if not valid:
        return {'state':'loading' if snap.get('state')=='loading' else 'unavailable','active':[],'next':None,'today':[]}
    events=snap['events']
    active=[e for e in events if abs((e['time']-now).total_seconds())<=window_minutes*60]
    upcoming=[e for e in events if e['time']>=now]
    return {'state':'ready','active':active,'next':upcoming[0] if upcoming else None,
            'today':[e for e in events if e['time'].date()==now.date()]}
