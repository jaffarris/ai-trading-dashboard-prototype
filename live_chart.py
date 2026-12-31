"""Persistent TradingView Lightweight Charts component for Streamlit."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from data_provider import to_chart_timestamp
from indicators import pattern_trigger_bounds, chart_swing_points

CHART_HTML = """
<div class="live-chart-shell">
  <div class="chart-head">
    <strong class="chart-symbol"></strong>
    <div class="chart-tools">
      <button class="indicator-chip active" data-indicator="ema9" title="EMA 9: fast exponential average showing short-term momentum"><i style="background:#35c2ff"></i>EMA 9</button>
      <button class="indicator-chip active" data-indicator="ema20" title="EMA 20: slower exponential average showing the intraday trend"><i style="background:#ffb547"></i>EMA 20</button>
      <button class="indicator-chip active" data-indicator="vwap" title="VWAP: volume-weighted average price used as an intraday fair-value benchmark"><i style="background:#a778ff"></i>VWAP</button>
      <button class="indicator-chip active" data-indicator="volume" title="Volume: shares traded during each candle"><i style="background:#7189a6"></i>VOL</button>
      <button class="plan-toggle active" title="Show or hide risk/reward box, setup levels and swing marks">LEVELS</button>
      <span class="level-key" title="Green S is support; red R is resistance"><i class="support-dot"></i>S / <i class="resistance-dot"></i>R</span>
      <button class="auto-fit active" title="Fit prices to your current zoom without moving the time window">AUTO FIT</button>
      <button class="reset-chart" title="Restore the full chart view without changing indicators">↺ RESET VIEW</button>
      <span class="chart-status">● YAHOO LIVE</span>
    </div>
  </div>
  <div class="chart-host"></div>
  <div class="chart-plan-note"></div>
  <button class="plan-preview" title="Show an illustrative risk/reward box, not a live signal">BOX DEMO</button>
  <div class="chart-zoom-tools"><button class="chart-zoom-out" title="Zoom chart out" aria-label="Zoom chart out">−</button><button class="chart-zoom-in" title="Zoom chart in" aria-label="Zoom chart in">+</button></div>
  <div class="chart-error"></div>
</div>
"""

CHART_CSS = """
.live-chart-shell{height:500px;position:relative;box-sizing:border-box;border:1px solid #ccd5e1;border-radius:9px;background:#fff;overflow:hidden;font-family:Inter,Segoe UI,sans-serif}
.chart-head{height:29px;box-sizing:border-box;padding:5px 8px;color:#243247;font-size:10px;letter-spacing:.3px;display:flex;align-items:center;justify-content:space-between;position:absolute;z-index:4;left:0;right:0;top:0;background:linear-gradient(#fff 72%,rgba(255,255,255,.2));pointer-events:none}.chart-tools{display:flex;align-items:center;gap:4px;pointer-events:auto}.indicator-chip,.auto-fit,.reset-chart,.plan-toggle{height:20px;box-sizing:border-box;border:1px solid #ccd5e1;border-radius:4px;background:#fff;color:#53647a;font:700 8px Inter,Segoe UI,sans-serif;padding:2px 5px;cursor:pointer}.indicator-chip{opacity:.45}.indicator-chip.active{opacity:1;background:#f5f8fb}.indicator-chip i,.level-key i{display:inline-block;width:7px;height:2px;margin-right:3px;vertical-align:middle}.indicator-chip:hover,.auto-fit:hover,.reset-chart:hover{border-color:#35aee8;background:#eaf7fd}.auto-fit{color:#607086}.auto-fit.active,.plan-toggle.active{color:#0877b5;border-color:#8dcceb;background:#eaf7fd}.reset-chart{color:#0877b5}.plan-toggle{color:#64748b;white-space:nowrap}.auto-fit,.reset-chart{font-size:10px;min-width:58px;white-space:nowrap}.level-key{font-size:8px;font-weight:800;color:#607086;padding:0 2px}.support-dot{background:#25d695}.resistance-dot{background:#ff5c72}.chart-status{color:#138b62;font-size:8px;font-weight:800;margin-left:2px}.chart-host{position:absolute;inset:0;touch-action:none!important;overscroll-behavior:contain}.chart-host canvas,.chart-host table{touch-action:none!important}.chart-zoom-tools{position:absolute;z-index:5;bottom:30px;left:50%;transform:translateX(-50%);display:flex;gap:4px;pointer-events:auto}.chart-zoom-tools button{background:#fff;color:#315878;border:1px solid #abc5d9;border-radius:4px;width:27px;height:25px;font:800 18px Inter,Segoe UI,sans-serif;line-height:20px;cursor:pointer;touch-action:manipulation}.chart-zoom-tools button:active{background:#dceefb}.chart-plan-note{position:absolute;z-index:3;left:8px;bottom:28px;color:#25364a;background:rgba(255,255,255,.91);border:1px solid #dce5ed;border-radius:4px;padding:3px 6px;font-size:9px;pointer-events:none;max-width:90%}.chart-error{display:none;position:absolute;left:10px;bottom:7px;color:#d93f56;font-size:9px;background:rgba(255,255,255,.9);padding:3px 6px;border-radius:4px}
.session-layer{position:absolute;inset:0;z-index:2;pointer-events:none;overflow:hidden}.session-band{position:absolute;top:29px;bottom:23px;border-left:1px solid;border-right:1px solid;box-sizing:border-box}.session-band.premarket{background:rgba(245,158,11,.11);border-color:rgba(194,113,0,.25)}.session-band.afterhours{background:rgba(37,99,235,.10);border-color:rgba(37,99,235,.22)}.session-tag{position:absolute;top:3px;left:4px;font-size:7px;font-weight:900;letter-spacing:.6px}.premarket .session-tag{color:#9a5a00}.afterhours .session-tag{color:#2456b8}.chart-error{z-index:5}.plan-layer{position:absolute;inset:0;pointer-events:none;overflow:hidden;z-index:3}.plan-zone{position:absolute;box-sizing:border-box;border:1px solid}.plan-zone.reward{background:rgba(16,152,105,.16);border-color:rgba(16,152,105,.55)}.plan-zone.risk{background:rgba(221,65,88,.15);border-color:rgba(221,65,88,.55)}.plan-tag{position:absolute;font-size:10px;line-height:14px;font-weight:800;border-radius:3px;padding:2px 4px;color:#fff;white-space:nowrap;text-align:center;max-width:95%;overflow:hidden;text-overflow:ellipsis}.plan-tag.reward{background:#117b59}.plan-tag.risk{background:#bc364b}.plan-tag.entry{background:#365e82}.plan-preview{position:absolute;bottom:29px;right:65px;z-index:5;font-size:8px;padding:3px 6px;background:#fff;color:#315878;border:1px solid #abc5d9;border-radius:4px;cursor:pointer}.plan-preview.active{color:#fff;background:#315878}.chart-plan-note{max-width:56%;font-size:8px}.plan-tag.demo{outline:1px dashed white}
@media(max-width:600px){.chart-head{height:54px;display:block;padding:4px 5px}.chart-symbol{display:block;height:16px;font-size:9px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}.chart-tools{gap:2px;width:100%;justify-content:space-between}.indicator-chip,.auto-fit,.reset-chart,.plan-toggle{height:22px;font-size:7px;padding:2px 3px}.auto-fit,.reset-chart{height:28px;font-size:8px;min-width:50px}.chart-status,.level-key{display:none}.session-band{top:54px}.chart-error{left:5px;right:5px;font-size:8px}}
"""

CHART_JS = """
export default async function(component) {
  const { data, parentElement } = component;
  const host = parentElement.querySelector('.chart-host');
  const symbolLabel = parentElement.querySelector('.chart-symbol');
  const errorLabel = parentElement.querySelector('.chart-error');
  if (!parentElement.__apexChart) symbolLabel.textContent = `${data.ticker} · ${data.interval.toUpperCase()} · EXTENDED HOURS`;

  symbolLabel.textContent = `${data.ticker} - ${data.interval.toUpperCase()} - ${data.session_label}`;
  let state = parentElement.__apexChart;
  if (!state) {
    const localBridge = ['localhost','127.0.0.1','::1'].includes(window.location.hostname);
    parentElement.querySelector('.chart-status').textContent = localBridge ? '● YAHOO LIVE' : '● CLOUD 15S';
    parentElement.querySelector('.chart-status').textContent = 'YAHOO FEED';
    const LC = await import('https://cdn.jsdelivr.net/npm/lightweight-charts@4.2.3/+esm');
    const chart = LC.createChart(host, {
      width: host.clientWidth, height: 498,
      layout: { background: { color: '#ffffff' }, textColor: '#526176', fontFamily: 'Inter, Segoe UI, sans-serif', fontSize: 10 },
      grid: { vertLines: { color: '#edf1f6' }, horzLines: { color: '#dfe5ed' } },
      crosshair: { mode: LC.CrosshairMode.Normal },
      rightPriceScale: { borderColor: '#ccd5e1', scaleMargins: { top: .10, bottom: .22 } },
      timeScale: { borderColor: '#ccd5e1', timeVisible: true, secondsVisible: false, rightOffset: 3 },
      handleScroll: { mouseWheel: true, pressedMouseMove: true, horzTouchDrag: true, vertTouchDrag: true },
      handleScale: { axisPressedMouseMove: {time:true,price:true}, axisDoubleClickReset:{time:true,price:true}, mouseWheel: true, pinch: true },
    });
    const candles = chart.addCandlestickSeries({
      upColor:'#25d695',downColor:'#ff5c72',borderVisible:false,wickUpColor:'#25d695',wickDownColor:'#ff5c72',
      autoscaleInfoProvider: (baseImplementation) => {
        if (!state?.autoFit || !state.currentCandles?.length) return baseImplementation();
        const visible = state.chart.timeScale().getVisibleLogicalRange();
        const last = state.currentCandles.length - 1;
        const firstIndex = visible ? Math.max(0, Math.floor(visible.from)) : 0;
        const lastIndex = visible ? Math.min(last, Math.ceil(visible.to)) : last;
        if (lastIndex < firstIndex) return baseImplementation();
        const shown = state.currentCandles.slice(firstIndex, lastIndex + 1);
        const minValue = Math.min(...shown.map(item => Number(item.low)).filter(Number.isFinite));
        const maxValue = Math.max(...shown.map(item => Number(item.high)).filter(Number.isFinite));
        if (!Number.isFinite(minValue) || !Number.isFinite(maxValue) || minValue === maxValue) return baseImplementation();
        return { priceRange: { minValue, maxValue } };
      }
    });
    const ema9 = chart.addLineSeries({ color:'#35c2ff',lineWidth:2,priceLineVisible:false,lastValueVisible:false,autoscaleInfoProvider: base => state?.autoFit ? null : base() });
    const ema20 = chart.addLineSeries({ color:'#ffb547',lineWidth:2,priceLineVisible:false,lastValueVisible:false,autoscaleInfoProvider: base => state?.autoFit ? null : base() });
    const vwap = chart.addLineSeries({ color:'#a778ff',lineWidth:2,priceLineVisible:false,lastValueVisible:false,autoscaleInfoProvider: base => state?.autoFit ? null : base() });
    const volume = chart.addHistogramSeries({ priceFormat:{type:'volume'},priceScaleId:'',lastValueVisible:false,priceLineVisible:false });
    chart.priceScale('').applyOptions({ scaleMargins:{top:.72,bottom:0} });
    const resistanceLine = candles.createPriceLine({price:data.resistance,color:'#ff5c72',lineWidth:1,lineStyle:LC.LineStyle.Dotted,axisLabelVisible:true,title:'R'});
    const supportLine = candles.createPriceLine({price:data.support,color:'#25d695',lineWidth:1,lineStyle:LC.LineStyle.Dotted,axisLabelVisible:true,title:'S'});
    const sessionLayer = document.createElement('div'); sessionLayer.className = 'session-layer'; host.appendChild(sessionLayer);
    const planLayer = document.createElement('div'); planLayer.className='plan-layer'; host.appendChild(planLayer);
    // touch-action:none keeps the browser from scaling the page. Let the chart's
    // native touch handlers manage BOTH price-axis drag and two-finger time zoom.
    state = { chart,candles,ema9,ema20,vwap,volume,resistanceLine,supportLine,sessionLayer,sessionRanges:[],currentCandles:[],ticker:null,interval:null,dashboardInterval:null,lastTime:null,lastFocus:null,timer:null,localBridge,autoFit:true,showPlan:true,planLines:[],planData:[],patternData:[],dataDelayed:true,planLayer,showDemo:false,patternMarkers:[],swingMarkers:[],touching:false };
    parentElement.__apexChart = state;
    // Defer full refresh while fingers are manipulating the chart, preserving the
    // gesture rather than applying a new series dataset mid-drag.
    host.addEventListener('touchstart',()=>{state.touching=true;},{passive:true});
    host.addEventListener('touchend',event=>{state.touching=event.touches.length>0;},{passive:true});
    host.addEventListener('touchcancel',()=>{state.touching=false;},{passive:true});
    host.addEventListener('touchmove',()=>{if(state.drawRiskBox)requestAnimationFrame(state.drawRiskBox);},{passive:true});
    host.addEventListener('pointermove',event=>{if(event.buttons&&state.drawRiskBox)requestAnimationFrame(state.drawRiskBox);},{passive:true});

    const drawSessionBands = () => {
      state.sessionLayer.innerHTML = '';
      for (const range of state.sessionRanges) {
        const left = state.chart.timeScale().timeToCoordinate(range.start);
        const right = state.chart.timeScale().timeToCoordinate(range.end);
        if (left == null || right == null || right < 0 || left > host.clientWidth) continue;
        const visibleLeft = Math.max(0,left), visibleRight = Math.min(host.clientWidth,right);
        const band = document.createElement('div'); band.className = `session-band ${range.kind}`;
        band.style.left = `${visibleLeft}px`; band.style.width = `${Math.max(1,visibleRight-visibleLeft)}px`;
        band.innerHTML = `<span class="session-tag">${range.kind === 'premarket' ? 'PREMARKET' : 'AFTER HOURS'}</span>`;
        state.sessionLayer.appendChild(band);
      }
    };
    state.drawSessionBands = drawSessionBands;
    state.drawRiskBox = () => {
      state.planLayer.innerHTML='';
      if (!state.showPlan || !state.currentCandles.length) return;
      let levels=state.planData || [], demo=state.showDemo && !levels.length;
      if (demo) {
        const sample=state.currentCandles.slice(-12), entry=Number(sample.at(-1).close);
        const span=Math.max(entry*.001,(Math.max(...sample.map(x=>x.high))-Math.min(...sample.map(x=>x.low)))*.6);
        levels=[{kind:'entry',price:entry},{kind:'stop',price:Math.max(.01,entry-span)},{kind:'target',price:entry+span*2}];
      }
      if (levels.length!==3) return;
      const byKind=Object.fromEntries(levels.map(l=>[l.kind,l.price]));
      const entry=byKind.entry, stop=byKind.stop, target=byKind.target;
      const x=state.chart.timeScale().timeToCoordinate(state.currentCandles.at(-1).time);
      const ey=state.candles.priceToCoordinate(entry), sy=state.candles.priceToCoordinate(stop), ty=state.candles.priceToCoordinate(target);
      if ([x,ey,sy,ty].some(v=>v===null || !Number.isFinite(v))) return;
      const width=Math.min(185,Math.max(100,host.clientWidth*.34));
      const paneWidth=state.chart.timeScale().width(), topBound=host.clientWidth<=600?54:29, bottomBound=host.clientHeight-28;
      if (x<0 || x>paneWidth) return; // don't place current setups on unrelated historical windows
      const left=Math.max(0,Math.min(x-width*.30,paneWidth-width)), right=Math.min(paneWidth,left+width);
      const zone=(a,b,kind)=>{
        const top=Math.max(topBound,Math.min(a,b)),bottom=Math.min(bottomBound,Math.max(a,b));
        if(bottom<=top)return;
        const el=document.createElement('div');el.className=`plan-zone ${kind}`;Object.assign(el.style,{left:`${left}px`,width:`${right-left}px`,top:`${top}px`,height:`${bottom-top}px`});state.planLayer.appendChild(el);
      };
      const tag=(y,kind,text)=>{
        if(y<topBound || y>bottomBound)return;
        const el=document.createElement('div');el.className=`plan-tag ${kind}${demo?' demo':''}`;el.textContent=text;Object.assign(el.style,{left:`${left}px`,width:`${right-left}px`,top:`${Math.min(bottomBound-18,Math.max(topBound,y-9))}px`});state.planLayer.appendChild(el);
      };
      zone(ey,ty,'reward'); zone(ey,sy,'risk');
      const reward=Math.abs(target-entry), risk=Math.abs(entry-stop), rr=risk?reward/risk:0;
      tag(ty,'reward',`TARGET $${target.toFixed(2)} (${(reward/entry*100).toFixed(2)}%)`);
      tag(ey,'entry',`${demo?'DEMO':'PLAN'} $${entry.toFixed(2)} · R/R ${rr.toFixed(2)}:1`);
      tag(sy,'risk',`STOP $${stop.toFixed(2)} (${(risk/entry*100).toFixed(2)}%)`);
    };
    state.refreshMarkers=()=>state.candles.setMarkers([...state.patternMarkers,...(state.showPlan?state.swingMarkers:[])].sort((a,b)=>a.time-b.time));
    const previewBtn=parentElement.querySelector('.plan-preview');
    previewBtn.onclick=()=>{state.showDemo=!state.showDemo; if(state.showDemo){state.showPlan=true;parentElement.querySelector('.plan-toggle').classList.add('active');} previewBtn.classList.toggle('active',state.showDemo);state.renderPlanLines();};
    state.renderPlanLines = () => {
      for (const line of state.planLines) state.candles.removePriceLine(line);
      state.planLines = [];
      const note = parentElement.querySelector('.chart-plan-note');
      if (!state.showPlan) { note.style.display='none'; state.drawRiskBox(); state.refreshMarkers(); return; }
      const plan = state.planData || [], pattern = state.patternData || [];
      const used = new Set();
      for (const level of [...plan,...pattern]) {
        if (!Number.isFinite(level.price) || level.price <= 0 || used.has(level.price.toFixed(2))) continue;
        used.add(level.price.toFixed(2));
        const line = state.candles.createPriceLine({price:level.price, color:level.color,
          lineWidth:level.kind==='entry'?2:1, lineStyle:level.kind==='entry'?LC.LineStyle.Solid:LC.LineStyle.Dashed,
          axisLabelVisible:true,title:level.title});
        state.planLines.push(line);
      }
      if (plan.length) note.textContent='Conditional stock plan • review option spread/quote separately';
      else if(state.showDemo) note.textContent='DEMO • illustrative example, not a trade signal';
      else if (state.dataDelayed) note.textContent='Historical/stale feed • no qualifying live setup';
      else note.textContent='No qualifying setup • pattern boundaries only';
      note.style.display='block';
      previewBtn.style.display=plan.length?'none':'block';
      state.refreshMarkers(); requestAnimationFrame(state.drawRiskBox);
    };
    parentElement.querySelector('.plan-toggle').onclick = () => {
      state.showPlan = !state.showPlan;
      parentElement.querySelector('.plan-toggle').classList.toggle('active',state.showPlan);
      state.renderPlanLines();
    };
    state.applyDataset = (dataset, fitView=true) => {
      state.interval = dataset.interval;
      state.currentCandles = dataset.candles;
      state.candles.setData(dataset.candles); state.patternMarkers=dataset.markers || []; state.swingMarkers=dataset.swing_markers || []; state.refreshMarkers(); state.ema9.setData(dataset.ema9); state.ema20.setData(dataset.ema20);
      state.vwap.setData(dataset.vwap); state.volume.setData(dataset.volume);
      state.resistanceLine.applyOptions({price:dataset.resistance}); state.supportLine.applyOptions({price:dataset.support});
      state.planData=dataset.plan_levels || []; state.patternData=dataset.pattern_levels || []; state.dataDelayed=dataset.data_delayed ?? true; state.renderPlanLines();
      state.sessionRanges = dataset.sessions || []; state.lastTime = Number(dataset.candles.at(-1)?.time);
      symbolLabel.textContent = `${state.ticker} · ${state.interval.toUpperCase()} · EXTENDED HOURS`;
      symbolLabel.textContent = `${state.ticker} - ${state.interval.toUpperCase()} - ${dataset.session_label}`;
      if (fitView) state.resetView();
      requestAnimationFrame(state.drawSessionBands);
    };
    // Refit the price axis only when explicitly requested. Native pan and zoom
    // remain interactive; periodic data refresh must not override the viewport.
    state.forceAutoFit = () => {
      state.autoFit = true;
      state.chart.priceScale('right').applyOptions({autoScale:true});
      parentElement.querySelector('.auto-fit').classList.add('active');
    };
    state.resetView = () => {
      state.chart.timeScale().resetTimeScale();
      state.chart.timeScale().fitContent();
      state.forceAutoFit();
      requestAnimationFrame(state.drawSessionBands);
    };
    chart.timeScale().subscribeVisibleLogicalRangeChange(() => {
      requestAnimationFrame(drawSessionBands); requestAnimationFrame(state.drawRiskBox);
    });
    new ResizeObserver(() => { chart.applyOptions({width:host.clientWidth}); requestAnimationFrame(drawSessionBands); requestAnimationFrame(state.drawRiskBox); }).observe(host);
    const seriesMap = {ema9,ema20,vwap,volume};
    parentElement.querySelectorAll('.indicator-chip').forEach((chip) => {
      chip.onclick = () => {
        chip.classList.toggle('active');
        seriesMap[chip.dataset.indicator].applyOptions({visible:chip.classList.contains('active')});
      };
    });
    state.zoomBy = factor => {
      const scale=state.chart.timeScale(), range=scale.getVisibleLogicalRange();
      if(!range || !state.currentCandles.length) return;
      const span=Math.max(5,Math.min(state.currentCandles.length+10,(range.to-range.from)*factor));
      const mid=(range.from+range.to)/2;
      scale.setVisibleLogicalRange({from:mid-span/2,to:mid+span/2});
    };
    parentElement.querySelector('.chart-zoom-in').onclick=()=>state.zoomBy(.72);
    parentElement.querySelector('.chart-zoom-out').onclick=()=>state.zoomBy(1/.72);
    parentElement.querySelector('.reset-chart').onclick = state.resetView;
    parentElement.querySelector('.auto-fit').onclick = state.forceAutoFit;
  }

  if (state.touching && state.ticker===data.ticker && state.dashboardInterval===data.interval) return;

  if (state.ticker !== data.ticker || state.dashboardInterval !== data.interval) {
    state.ticker = data.ticker;
    state.dashboardInterval = data.interval;
    state.applyDataset(data,true);
  } else if (state.interval === data.interval) {
    const scale = state.chart.timeScale();
    const previous = state.currentCandles;
    const range = scale.getVisibleLogicalRange();
    const anchor = previous[0]?.time;
    const wasAtLatest = range && range.to >= previous.length - 2;
    state.applyDataset(data,false);
    if (range && previous.length && data.candles.length) {
      // Preserve fractional logical ranges, including candle width and padding.
      // Follow new candles only if the user was already viewing the latest bars.
      let shift = data.candles.findIndex(item => item.time === anchor);
      if (wasAtLatest) shift = data.candles.length - previous.length;
      else if (shift < 0) {
        const newAnchor = data.candles[0].time;
        const oldIndex = previous.findIndex(item => item.time === newAnchor);
        shift = oldIndex >= 0 ? -oldIndex : 0;
      }
      const from = range.from + shift, to = range.to + shift;
      if (to >= 0 && from < data.candles.length) scale.setVisibleLogicalRange({from,to});
      else state.resetView();
    }
  }

  const focusKey = data.focus_time ? `${data.ticker}-${data.interval}-${data.focus_time}` : null;
  if (focusKey && state.lastFocus !== focusKey) {
    if (state.interval !== data.interval) state.applyDataset(data,false);
    const context = data.interval_seconds * 7;
    state.chart.timeScale().setVisibleRange({from:data.focus_time-context,to:data.focus_time+context});
    state.lastFocus = focusKey;
  }

  if (state.localBridge && !state.timer) {
    const poll = async () => {
      if (!parentElement.isConnected) { clearInterval(state.timer); return; }
      try {
        const response = await fetch(`http://localhost:8502/latest?ticker=${encodeURIComponent(state.ticker)}&interval=${encodeURIComponent(state.interval)}`, {cache:'no-store'});
        if (!response.ok) throw new Error(`Feed ${response.status}`);
        const point = await response.json();
        const incomingTime = Number(point.candle.time);
        if (Number.isFinite(state.lastTime) && incomingTime < state.lastTime) {
          errorLabel.style.display='none'; return;
        }
        state.candles.update(point.candle);
        if (incomingTime === state.lastTime && state.currentCandles.length) state.currentCandles[state.currentCandles.length - 1] = point.candle;
        else state.currentCandles.push(point.candle);
        if (point.ema9?.value != null && Number.isFinite(Number(point.ema9.value))) state.ema9.update(point.ema9);
        if (point.ema20?.value != null && Number.isFinite(Number(point.ema20.value))) state.ema20.update(point.ema20);
        if (point.vwap?.value != null && Number.isFinite(Number(point.vwap.value))) state.vwap.update(point.vwap);
        if (point.volume?.value != null && Number.isFinite(Number(point.volume.value))) state.volume.update(point.volume);
        state.resistanceLine.applyOptions({price:point.resistance}); state.supportLine.applyOptions({price:point.support});
        state.lastTime = incomingTime; errorLabel.style.display='none';
      } catch (error) {
        errorLabel.textContent = `Live update delayed: ${error.message}`; errorLabel.style.display='block';
      }
    };
    state.timer = setInterval(poll, 5000);
  }
}
"""

_live_chart = st.components.v2.component("apex_live_chart_v2", html=CHART_HTML, css=CHART_CSS, js=CHART_JS)


def _series(data: pd.DataFrame, column: str, interval_seconds: int) -> list[dict]:
    points = {}
    for index, value in data[column].dropna().items():
        timestamp = to_chart_timestamp(index, interval_seconds)
        points[timestamp] = {"time": timestamp, "value": float(value)}
    return list(points.values())


def render_live_chart(data: pd.DataFrame, ticker: str, support: float, resistance: float,
                      interval: str = "5m", focus_time: int | None = None, patterns: list[dict] | None = None, plan_levels: list[dict] | None = None, data_delayed: bool = True) -> None:
    interval_seconds = {"1m": 60, "3m": 180, "5m": 300, "15m": 900, "30m": 1800}[interval]
    volume_cap = max(1.0, float(data["Volume"].quantile(.95))) if not data.empty else 1.0
    candles, volumes = {}, {}
    for index, row in data.iterrows():
        timestamp = to_chart_timestamp(index, interval_seconds)
        candles[timestamp] = {"time": timestamp, "open": float(row["Open"]), "high": float(row["High"]),
                              "low": float(row["Low"]), "close": float(row["Close"])}
        volumes[timestamp] = {"time": timestamp, "value": min(float(row["Volume"]), volume_cap),
                              "actual": float(row["Volume"]),
                              "color": "rgba(37,214,149,.42)" if row["Close"] >= row["Open"] else "rgba(255,92,114,.42)"}
    sessions = []
    if not data.empty:
        local_index = data.index
        for session_date in sorted(set(local_index.date)):
            day_rows = data[local_index.date == session_date]
            premarket = day_rows[(day_rows.index.hour >= 4) & ((day_rows.index.hour < 9) | ((day_rows.index.hour == 9) & (day_rows.index.minute < 30)))]
            afterhours = day_rows[(day_rows.index.hour >= 16) & (day_rows.index.hour < 20)]
            for kind, frame in (("premarket", premarket), ("afterhours", afterhours)):
                if len(frame) >= 2:
                    sessions.append({"kind": kind,
                        "start": to_chart_timestamp(frame.index[0], interval_seconds),
                        "end": to_chart_timestamp(frame.index[-1], interval_seconds)})
    latest_minute = data.index[-1].hour * 60 + data.index[-1].minute if not data.empty else 0
    session_label = "EXTENDED HOURS" if latest_minute < 570 or latest_minute >= 960 else "REGULAR HOURS"
    # One readable label per candle, preferring confirmed patterns over forming ones.
    marker_by_time = {}
    rank = {"CONFIRMED": 3, "COMPLETE": 2, "WATCH": 1, "FORMING": 0}
    for pattern in sorted(patterns or [], key=lambda row: (rank.get(row.get("status"), 0), row.get("confidence", 0)), reverse=True):
        if not pattern.get("detected") or pattern.get("detected_at") is None:
            continue
        time = to_chart_timestamp(pattern["detected_at"], interval_seconds)
        if time not in candles or time in marker_by_time: continue
        bias = pattern.get("bias", "Neutral")
        marker_by_time[time] = {"time": time, "position": "belowBar" if bias == "Bullish" else "aboveBar",
            "shape": "circle", "color": "#087d57" if bias == "Bullish" else "#bf3348" if bias == "Bearish" else "#9a6500",
            "text": f'{pattern["name"]} · {pattern.get("status", "WATCH")}'}
    markers = sorted(marker_by_time.values(), key=lambda row: row["time"])
    swing_markers=[]
    for swing in chart_swing_points(data):
        timestamp=to_chart_timestamp(swing["time"], interval_seconds)
        if timestamp not in candles: continue
        swing_markers.append({"time":timestamp,"position":"aboveBar" if swing["kind"]=="high" else "belowBar",
          "shape":"arrowDown" if swing["kind"]=="high" else "arrowUp", "color":"#345d88", "text":swing["label"]})
    pattern_levels = []
    detected = [p for p in (patterns or []) if p.get("detected") and p.get("detected_at") is not None]
    if detected:
        best=max(detected,key=lambda r:(rank.get(r.get("status"),0),r.get("confidence",0)))
        high,low=pattern_trigger_bounds(data,best["name"],best["detected_at"])
        if high>low:
            pattern_levels=[{"kind":"pattern","price":high,"color":"#a36d11","title":"P HIGH"},
                            {"kind":"pattern","price":low,"color":"#a36d11","title":"P LOW"}]
    _live_chart(key="persistent-price-chart-v2", height=500, data={"ticker": ticker, "candles": list(candles.values()),
        "interval": interval, "interval_seconds": interval_seconds, "focus_time": focus_time,
        "session_label": session_label,
        "ema9": _series(data, "EMA9", interval_seconds), "ema20": _series(data, "EMA20", interval_seconds),
        "vwap": _series(data, "VWAP", interval_seconds), "volume": list(volumes.values()),
        "support": support, "resistance": resistance, "sessions": sessions, "markers": markers, "swing_markers": swing_markers, "plan_levels": plan_levels or [], "pattern_levels": pattern_levels, "data_delayed": data_delayed})
