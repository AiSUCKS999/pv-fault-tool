/* Presentation only: no fault generation, interpolation models, or annotations baked into pixels. */
let payload = INITIAL;
let state = {distance:'FAR', mode:'rgb', index:0, fit:'fit', boxes:false, split:50, zoom:1, clean:false, calibration:'off', fixed:null};
let popup = null;
const channel = typeof BroadcastChannel !== 'undefined' ? new BroadcastChannel(CHANNEL) : null;
const $ = id => document.getElementById(id);
const screen = $('screen'), plane = $('plane');
if (!CONTROLLER) document.body.classList.add('presentation');
function fault() { return (payload.faults || [])[state.index]; }
function liveFrame() { return state.distance === 'CLOSE' && fault() ? payload.close[fault().id] : payload.far; }
// Normal acquisitions never depend on a calibration pattern.
function frame() { return liveFrame(); }
function calibrationActive() { return !!state.calibration && state.calibration!=='off'; }
function displayFrame() {
  if(state.calibration==='fault' && state.fixed) return state.fixed.frame;
  if(state.calibration==='detail') return fault() ? payload.close[fault().id] : payload.far;
  return frame();
}
function exitCalibration() {
  if(calibrationActive()) {
    state.zoom=1;state.fit='fit';state.clean=false;
  }
  state.calibration='off';state.fixed=null;
}
function normalView(action) { exitCalibration();notice('');action();changed(); }
function toggleBoxes() {
  const show=!(state.boxes && !state.clean && !calibrationActive());
  normalView(()=>{state.boxes=show;if(show)state.clean=false;});
}
function geometry() {
  const f = displayFrame(); if (!f) return;
  const w = screen.clientWidth, h = screen.clientHeight;
  const scale = Math[state.fit === 'fill' ? 'max' : 'min'](w/f.width, h/f.height) * (state.zoom || 1);
  Object.assign(plane.style, {width:f.width*scale+'px',height:f.height*scale+'px',left:(w-f.width*scale)/2+'px',top:(h-f.height*scale)/2+'px'});
}
function notice(message) {$('notice').textContent=message;$('notice').hidden=!message;}
function drawBoxes(svg,f) {
  // Geometry comes only from the acquisition's metadata, in native pixels.
  // Each box gets a small numbered badge on its own corner; full names go in
  // one legend, so labels never pile up over the arrays or cross each other.
  const scale=Math[state.fit==='fill'?'max':'min'](screen.clientWidth/f.width,screen.clientHeight/f.height)*(state.zoom||1);
  const font=13/scale, pad=5/scale, badge=18/scale, row=20/scale;
  const palette=['#39e6cb','#ffb020','#ff5c8a','#7aa7ff','#b6f36b','#ff7a3d','#c58cff','#4fd1ff','#ffe066','#ff9ad5','#9be7a6','#f0f0f0','#ff6b6b'];
  const measure=document.createElement('canvas').getContext('2d');measure.font=`600 ${font}px system-ui`;
  const clamp=(v,low,high)=>Math.max(low,Math.min(v,high));
  const overlap=(a,b)=>Math.max(0,Math.min(a[2],b[2])-Math.max(a[0],b[0]))*Math.max(0,Math.min(a[3],b[3])-Math.max(a[1],b[1]));
  const element=(name,attributes)=>{const e=document.createElementNS(svg.namespaceURI,name);Object.entries(attributes).forEach(([k,v])=>e.setAttribute(k,v));return e;};
  const boxes=[...(f.boxes||[])].sort((a,b)=>a.bbox[1]-b.bbox[1]||a.bbox[0]-b.bbox[0]).map(box=>{
    const [a,b,c,d]=box.bbox;
    return {...box,x1:clamp(a,0,f.width),y1:clamp(b,0,f.height),x2:clamp(c,0,f.width),y2:clamp(d,0,f.height),name:box.name||box.class||'Fault'};
  }).filter(b=>b.x2>b.x1&&b.y2>b.y1);
  const classes=[...new Set(boxes.map(b=>b.name))];
  const colour=name=>palette[classes.indexOf(name)%palette.length];
  const occupied=boxes.map(b=>[b.x1,b.y1,b.x2,b.y2]), badges=[];
  boxes.forEach((box,i)=>{
    const n=String(i+1), w=Math.max(badge,measure.measureText(n).width+2*pad), col=colour(box.name);
    const {x1,y1,x2,y2}=box;
    const candidates=[[x1-w/2,y1-badge/2],[x2-w/2,y1-badge/2],[x1-w/2,y2-badge/2],[x2-w/2,y2-badge/2],
                      [x1,y1-badge-1/scale],[x2-w,y1-badge-1/scale],[x1,y2+1/scale],[x2-w,y2+1/scale]];
    let best=null,bestScore=Infinity;
    for(const [cx,cy] of candidates){
      const x=clamp(cx,0,f.width-w),y=clamp(cy,0,f.height-badge),r=[x,y,x+w,y+badge];
      const score=badges.reduce((s,p)=>s+overlap(r,p),0)*1e6+occupied.reduce((s,p,j)=>s+(j===i?0:overlap(r,p)),0)*10;
      if(score<bestScore){best=r;bestScore=score;}
    }
    badges.push(best);
    const group=element('g',{'data-fault':box.id,'aria-label':`${n}. ${box.name}`,style:'cursor:pointer'});
    const title=element('title',{});title.textContent=`${n}. ${box.name} · ${box.id}`;
    const rect=element('rect',{'data-bbox':box.id,x:x1,y:y1,width:x2-x1,height:y2-y1,fill:'none',stroke:col,'stroke-width':2,'vector-effect':'non-scaling-stroke'});
    const [bx,by,bx2,by2]=best;
    const chip=element('rect',{x:bx,y:by,width:bx2-bx,height:by2-by,rx:badge/2,fill:col,stroke:'#07141f','stroke-width':1,'vector-effect':'non-scaling-stroke'});
    const text=element('text',{x:(bx+bx2)/2,y:by+badge*.72,'font-size':font,'font-weight':700,'text-anchor':'middle',style:'fill:#07141f'});text.textContent=n;
    group.append(title,rect,chip,text);
    group.onclick=()=>normalView(()=>{state.index=payload.faults.findIndex(x=>x.id===box.id);state.distance='CLOSE';});svg.append(group);
  });
  if(!boxes.length)return;
  // Legend: one line per numbered box, in the image corner with the least overlap.
  const lines=boxes.map((b,i)=>({n:i+1,name:b.name,col:colour(b.name)}));
  const lw=Math.max(...lines.map(l=>measure.measureText(`${l.n}  ${l.name}`).width))+badge+3*pad, lh=lines.length*row+2*pad;
  const margin=8/scale, corners=[[margin,margin],[f.width-lw-margin,margin],[margin,f.height-lh-margin],[f.width-lw-margin,f.height-lh-margin]];
  let spot=corners[0],least=Infinity;
  for(const [x,y] of corners){const r=[x,y,x+lw,y+lh];const s=occupied.reduce((t,p)=>t+overlap(r,p),0)+badges.reduce((t,p)=>t+overlap(r,p),0);if(s<least){least=s;spot=[x,y];}}
  const legend=element('g',{'data-legend':'faults'});
  legend.append(element('rect',{x:spot[0],y:spot[1],width:lw,height:lh,rx:4/scale,fill:'#07141f','fill-opacity':.88,stroke:'#39e6cb','stroke-width':1,'vector-effect':'non-scaling-stroke'}));
  lines.forEach((l,i)=>{
    const y=spot[1]+pad+i*row;
    legend.append(element('rect',{x:spot[0]+pad,y:y+(row-badge)/2,width:badge,height:badge,rx:badge/2,fill:l.col}));
    const num=element('text',{x:spot[0]+pad+badge/2,y:y+(row-badge)/2+badge*.72,'font-size':font,'font-weight':700,'text-anchor':'middle',style:'fill:#07141f'});num.textContent=l.n;
    const label=element('text',{x:spot[0]+2*pad+badge,y:y+row*.68,'font-size':font,style:'fill:#e8f4f8;font-weight:600'});label.textContent=l.name;
    legend.append(num,label);
  });
  svg.append(legend);
}
function render() {
  if (state.index >= (payload.faults || []).length) state.index = 0;
  const f=displayFrame(); if (!f) return;
  const calibrating=calibrationActive();
  $('gray').style.display=state.calibration==='gray'?'block':'none';
  plane.style.visibility=state.calibration==='gray'?'hidden':'visible';
  screen.style.cursor=(calibrating || state.clean)?'none':'';
  const mode=state.calibration==='detail'?'original':state.calibration==='fault'?state.fixed.mode:state.mode;
  const base = mode === 'compare' ? f.thermal : f[mode];
  if (!base) { notice('Requested acquisition is unavailable'); return; }
  $('base').src=base;
  $('compare').style.display=mode==='compare' && !calibrating?'block':'none';
  $('compare').src=f.rgb;
  $('compare').style.clipPath=`inset(0 ${100-state.split}% 0 0)`;
  const svg=$('labels'); svg.replaceChildren(); svg.setAttribute('viewBox',`0 0 ${f.width} ${f.height}`);
  if(state.boxes && !state.clean && !calibrating) drawBoxes(svg,f);
  document.querySelectorAll('[data-mode]').forEach(e=>e.setAttribute('aria-pressed',!calibrating && e.dataset.mode===state.mode));
  document.querySelectorAll('[data-distance]').forEach(e=>e.setAttribute('aria-pressed',!calibrating && e.dataset.distance===state.distance));
  $('boxes').setAttribute('aria-pressed',state.boxes && !state.clean && !calibrating);$('boxes').disabled=false;$('fit').value=state.fit;
  $('zoom').value=state.zoom || 1;$('calibration').value=state.calibration || 'off';$('clean')?.setAttribute('aria-pressed',!!state.clean);
  $('calibration-status').hidden=!calibrating;
  $('calibration-status').textContent=calibrating?'LED calibration · '+({gray:'Gray',detail:'PV Detail',fault:'Fixed Fault'}[state.calibration] || state.calibration):'';
  if($('status'))$('status').textContent=`${payload.identity} · ${calibrating?'CALIBRATION':state.distance} · ${f.width} × ${f.height} source pixels · ${fault()?.id || 'Healthy'} · ${state.fit==='fit'?'FIT: whole image, letterboxing':'FILL: edges cropped'}${payload.limitation?' · '+payload.limitation:''}`;
  geometry();
}
function send() { channel?.postMessage({type:'view',state}); if(popup && !popup.closed) popup.postMessage({type:'pv-view',state},'*'); }
let lastOperator='';
function operatorState() {
  const next=JSON.stringify([state.distance,state.mode,state.index,state.boxes,state.fit,state.zoom,state.clean,state.calibration,state.fixed?.id]);
  if(CONTROLLER && next!==lastOperator){lastOperator=next;parent.postMessage({type:'pv-operator-state',state:{...state,fixed:undefined,calibration_settings:state.calibration!=='off'?{pattern:state.calibration,gray_code:state.calibration==='gray'?128:null,fault_id:state.fixed?.id || null,modality:state.calibration==='detail'?'original':state.fixed?.mode || state.mode,zoom:state.zoom || 1,fit:state.fit,viewport:[screen.clientWidth,screen.clientHeight],source_size:[displayFrame().width,displayFrame().height]}:null},signature:payload.revision},'*');}
}
function changed() {render();send();operatorState();}
function step(direction) {normalView(()=>{const n=(payload.faults||[]).length;if(n)state.index=(state.index+direction+n)%n;});}
async function fullscreen() {
  try {if(document.fullscreenElement) await document.exitFullscreen();else await screen.requestFullscreen();}
  catch(error){notice('Fullscreen unavailable. Use the browser fullscreen command.');}
}
document.querySelectorAll('[data-mode]').forEach(e=>e.onclick=()=>normalView(()=>{state.mode=e.dataset.mode;}));
document.querySelectorAll('[data-distance]').forEach(e=>e.onclick=()=>normalView(()=>{state.distance=e.dataset.distance;}));
$('fullscreen').onclick=fullscreen;$('previous').onclick=()=>step(-1);$('next').onclick=()=>step(1);
$('fit').onchange=e=>{state.fit=e.target.value;changed();};$('boxes').onclick=toggleBoxes;
$('zoom').oninput=e=>{state.zoom=Number(e.target.value);changed();};
if($('clean'))$('clean').onclick=()=>normalView(()=>{state.clean=!state.clean;});
$('calibration').onchange=e=>{
  if(e.target.value==='fault') {
    if(!fault()){e.target.value=state.calibration || 'off';notice('Generate a fault before using this pattern');return;}
    state.fixed={id:fault().id,frame:payload.close[fault().id],mode:state.mode==='compare'?'thermal':state.mode==='original'?'rgb':state.mode};
  }
  if(e.target.value==='off') exitCalibration();else state.calibration=e.target.value;
  notice('');changed();
};
if($('open'))$('open').onclick=()=>{
  popup=window.open('',CHANNEL,'popup,width=1280,height=720');
  if(!popup){notice('Allow popups for the separate display');return;}
  const copy=document.documentElement.outerHTML.replace('const CONTROLLER=true','const CONTROLLER=false');
  popup.document.open();popup.document.write('<!doctype html>'+copy);popup.document.close();
  popup.addEventListener('load',()=>popup.postMessage({type:'pv-view',state},'*'),{once:true});
};
window.addEventListener('message',event=>{if(event.data?.type==='pv-view' && event.source===window.opener){state=event.data.state;render();}});
if(channel)channel.onmessage=event=>{if(event.data.type==='view'){state=event.data.state;render();operatorState();}if(event.data.type==='payload'){payload=event.data.payload;render();}};
if(CONTROLLER)channel?.postMessage({type:'payload',payload});
document.addEventListener('keydown',event=>{
  if(['SELECT','INPUT'].includes(event.target.tagName))return;
  const key=event.key.toLowerCase();
  if(key==='enter'){fullscreen();return;}
  if(key==='escape'){if(document.fullscreenElement)document.exitFullscreen();return;}
  if(key==='arrowright'){event.preventDefault();step(1);return;}if(key==='arrowleft'){event.preventDefault();step(-1);return;}
  if(key==='b'){toggleBoxes();return;}
  if(!['f','c','r','t','o','v','x'].includes(key))return;
  if(key!=='x')exitCalibration();
  notice('');
  if(key==='f')state.distance='FAR';else if(key==='c')state.distance='CLOSE';
  else if(key==='r')state.mode='rgb';else if(key==='t')state.mode='thermal';else if(key==='o')state.mode='original';else if(key==='v')state.mode='compare';
  else if(key==='x')state.fit=state.fit==='fit'?'fill':'fit';else return;changed();
});
screen.addEventListener('pointermove',event=>{if(state.mode==='compare' && (!state.calibration || state.calibration==='off')){state.split=Math.max(0,Math.min(100,(event.clientX-plane.getBoundingClientRect().left)/plane.clientWidth*100));changed();}});
screen.ondblclick=fullscreen;new ResizeObserver(render).observe(screen);document.addEventListener('fullscreenchange',render);
// Decode once; view changes reuse the already acquired images and identities.
for(const f of [payload.far,...Object.values(payload.close||{})]) for(const k of ['rgb','thermal','original']) if(f?.[k]){const img=new Image();img.src=f[k];}
render();
