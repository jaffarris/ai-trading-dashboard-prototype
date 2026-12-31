"""Background company earnings estimates, isolated from chart data fetches."""
from datetime import date, datetime, timedelta
from threading import Lock, Thread
from zoneinfo import ZoneInfo
import json, re, subprocess, sys, time

ET=ZoneInfo("America/New_York")
ETFS={"SPY","QQQ"}
_LOCK=Lock()
_CACHE={}; _NEXT={}; _BUSY=set()
REFRESH=3600
COMPANY_NAMES={"NVDA":"Nvidia","AAPL":"Apple","MSFT":"Microsoft","TSLA":"Tesla","META":"Meta","AMD":"AMD","PLTR":"Palantir","RIVN":"Rivian","SOFI":"SoFi","BABA":"Alibaba"}

def _worker(symbol):
    # The native data transport lives in a short-lived separate process so it
    # cannot stall or destabilize the chart's live price-feed worker.
    import yfinance as yf
    t=yf.Ticker(symbol)
    cal=t.calendar or {}
    dates=[str(d) for d in cal.get("Earnings Date",[]) if d]
    report=None
    try:
        hist=t.earnings_history
        if hist is not None and not hist.empty:
            last=hist.dropna(subset=["epsActual","epsEstimate"]).sort_index().tail(1)
            if not last.empty:
                row=last.iloc[0]
                report={"quarter":str(last.index[0].date()),"eps_actual":float(row["epsActual"]),"eps_estimate":float(row["epsEstimate"])}
    except Exception: pass
    print(json.dumps({"dates":dates,"report":report},allow_nan=False))

def _fetch(symbol):
    try:
        proc=subprocess.run([sys.executable,__file__,symbol],capture_output=True,text=True,timeout=25,check=True)
        payload=json.loads(proc.stdout.strip().splitlines()[-1])
        days=sorted(set(date.fromisoformat(d) for d in payload["dates"]))
        result={"state":"ready" if days else "unavailable","dates":days,"report":payload.get("report"),"fetched_at":datetime.now(ET)}
    except Exception:
        result={"state":"unavailable","dates":[],"report":None,"fetched_at":None}
    with _LOCK:
        _CACHE[symbol]=result; _BUSY.discard(symbol)
        _NEXT[symbol]=time.monotonic()+(REFRESH if result["state"]=="ready" else 600)

def earnings_snapshot(symbol):
    if symbol in ETFS: return {"state":"not_applicable","dates":[]}
    if symbol not in COMPANY_NAMES: return {"state":"unavailable","dates":[]}
    with _LOCK:
        if len(_BUSY)<2 and symbol not in _BUSY and time.monotonic()>=_NEXT.get(symbol,0):
            _BUSY.add(symbol); Thread(target=_fetch,args=(symbol,),daemon=True,name=f"earnings-{symbol}").start()
        return dict(_CACHE.get(symbol,{"state":"loading","dates":[]}))

def earnings_context(symbol,snap,headlines=None,now=None):
    now=(now or datetime.now(ET)).astimezone(ET); today=now.date()
    if symbol in ETFS:return {"state":"not_applicable","hold":False,"reason":"","report":None}
    # Headline-only evidence is not a verified earnings release; it warrants
    # a manual check, not a bullish/bearish assertion.
    names=[symbol,COMPANY_NAMES.get(symbol,symbol)]
    recent=False
    for news in (headlines or {}).get("items",[]):
        title=news.get("title",""); stamp=news.get("time")
        company=any(re.search(r"\b"+re.escape(n)+r"\b",title,re.I) for n in names)
        release=re.search(r"\b(earnings|quarterly results|quarterly revenue)\b",title,re.I) and re.search(r"\b(reports?|reported|posts?|posted|beats?|misses?|results|released)\b",title,re.I)
        if company and release and isinstance(stamp,datetime) and stamp.tzinfo and timedelta(0)<=now-stamp<=timedelta(hours=24):recent=True;break
    fetched=snap.get("fetched_at")
    valid=snap.get("state")=="ready" and isinstance(fetched,datetime) and timedelta(0)<=now-fetched<=timedelta(hours=2)
    days=sorted(snap.get("dates",[])) if valid else []
    near=[d for d in days if -1<=(d-today).days<=1]
    upcoming=[d for d in days if d>=today]
    if near or recent:
        reason=(f"Estimated earnings {near[0]:%b %d}; price and option volatility may be unusually high." if near else "Recent earnings-related headline; verify the actual release and let volatility settle.")
        return {"state":"caution","hold":True,"reason":reason,"report":snap.get("report"),"next":upcoming[0] if upcoming else None}
    if not valid or not upcoming:
        return {"state":"unknown","hold":True,"reason":"Earnings timing not verified. Check the company's investor-relations calendar before reviewing an options setup.","report":snap.get("report")}
    return {"state":"clear","hold":False,"reason":"","next":upcoming[0],"report":snap.get("report")}

def apply_earnings_guard(decision,context):
    out=dict(decision)
    if context["hold"] and out.get("execution_action") in {"CALL","PUT"}:
        out.update(execution_action="WAIT",action="WAIT — EARNINGS CHECK",signal="WAIT",main_risk=context["reason"])
    return out

if __name__=="__main__":
    if len(sys.argv)!=2 or sys.argv[1] not in COMPANY_NAMES:raise SystemExit(2)
    _worker(sys.argv[1])
