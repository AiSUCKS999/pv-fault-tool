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
function geometry(f) {
  const width = screen.clientWidth, height = screen.clientHeight;
  const scale = Math[state.fit === 'fill' ? 'max' : 'min'](width/f.width, height/f.height) * (state.zoom || 1);
  const left = (width - f.width*scale)/2, top = (height - f.height*scale)/2;
  Object.assign(plane.style, {width:f.width*scale+'px',height:f.height*scale+'px',left:left+'px',top:top+'px'});
  return {width, height, scale, left, top};
}
function notice(message) {$('notice').textContent=message;$('notice').hidden=!message;}
const clamp = (value, low, high) => Math.max(low, Math.min(value, high));
const LABEL_HEIGHT = 24, LABEL_PAD = 6, LABEL_GAP = 4;
const labelMeasure = document.createElement('canvas').getContext('2d');
labelMeasure.font = '600 14px system-ui';

function labelPosition(target, width, viewport, obstacles) {
  const [x1,y1,x2,y2] = target;
  const maxX = viewport.width - width - LABEL_GAP;
  const maxY = viewport.height - LABEL_HEIGHT - LABEL_GAP;
  if (maxX < LABEL_GAP || maxY < LABEL_GAP) return null;
  const columns = [x1, x2-width, x1-width-LABEL_GAP, x2+LABEL_GAP, LABEL_GAP, maxX];
  const rows = [y1-LABEL_HEIGHT-LABEL_GAP, y2+LABEL_GAP, y1, maxY];
  for (let y=LABEL_GAP; y<maxY; y+=LABEL_HEIGHT+LABEL_GAP) rows.push(y);
  let best = null, nearest = Infinity;
  for (const column of columns) {
    const x = clamp(column, LABEL_GAP, maxX);
    for (const row of rows) {
      const y = clamp(row, LABEL_GAP, maxY);
      const distance = Math.hypot(x+width/2-(x1+x2)/2, y+LABEL_HEIGHT/2-(y1+y2)/2);
      if (distance >= nearest) continue;
      const right = x+width, bottom = y+LABEL_HEIGHT;
      if (obstacles.some(([a,b,c,d]) =>
        x < c+LABEL_GAP && right > a-LABEL_GAP && y < d+LABEL_GAP && bottom > b-LABEL_GAP)) continue;
      best = [x,y,right,bottom];
      nearest = distance;
    }
  }
  return best;
}

function drawBoxes(svg, frame, viewport) {
  // Project native boxes into the visible screen. Labels may use letterbox space.
  const {width,height,left,top,scale} = viewport;
  if (!width || !height) return;
  svg.setAttribute('viewBox', `0 0 ${width} ${height}`);
  const targets = [...(frame.boxes || [])].sort((a,b)=>a.bbox[1]-b.bbox[1]||a.bbox[0]-b.bbox[0])
    .map(box => {
      const [x1,y1,x2,y2] = box.bbox;
      return {box, rect:[clamp(left+x1*scale,0,width),clamp(top+y1*scale,0,height),
                        clamp(left+x2*scale,0,width),clamp(top+y2*scale,0,height)]};
    }).filter(({rect:[x1,y1,x2,y2]}) => x2>x1 && y2>y1);
  const obstacles = targets.map(({rect}) => rect);
  const element = (name, attributes={}) => {
    const node = document.createElementNS(svg.namespaceURI, name);
    for (const [key,value] of Object.entries(attributes)) node.setAttribute(key, value);
    return node;
  };
  for (const {box,rect} of targets) {
    const [x1,y1,x2,y2] = rect;
    const name = box.name || box.class || 'Fault';
    const description = `${name} · ${box.id}`;
    const group = element('g', {'data-fault':box.id, 'aria-label':description});
    const title = element('title'); title.textContent = description;
    group.append(title, element('rect', {'data-bbox':box.id, x:x1, y:y1, width:x2-x1, height:y2-y1,
      fill:'none', stroke:'#39e6cb', 'stroke-width':2}));

    // Keep every hit target clear. Use the short ID when the full name cannot fit.
    const fullWidth = Math.ceil(labelMeasure.measureText(name).width) + 2*LABEL_PAD;
    const shortName = box.id.length > 18 ? box.id.slice(-18) : box.id;
    let labelText = name;
    let position = labelPosition(rect, fullWidth, viewport, obstacles);
    if (!position) {
      labelText = shortName;
      const shortWidth = Math.ceil(labelMeasure.measureText(shortName).width) + 2*LABEL_PAD;
      position = labelPosition(rect, shortWidth, viewport, obstacles);
    }
    if (position) {
      obstacles.push(position);
      const [x,y,right,bottom] = position;
      const cx = (x+right)/2, cy = (y+bottom)/2;
      const label = element('g', {'data-label':box.id});
      const text = element('text', {x:x+LABEL_PAD, y:y+17}); text.textContent = labelText;
      label.append(element('rect', {x,y,width:right-x,height:LABEL_HEIGHT,rx:4,
        fill:'#07141f','fill-opacity':.94,stroke:'#39e6cb'}), text);
      group.append(element('line', {x1:clamp(cx,x1,x2), y1:clamp(cy,y1,y2), x2:cx, y2:cy,
        stroke:'#39e6cb'}), label);
    }
    group.onclick = () => {
      const index = payload.faults.findIndex(fault => fault.id === box.id);
      if (index >= 0 && payload.close[box.id]) normalView(()=>{state.index=index;state.distance='CLOSE';});
    };
    group.ondblclick = event => event.stopPropagation();
    svg.append(group);
  }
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
  const viewport = geometry(f);
  const svg=$('labels'); svg.replaceChildren();
  if(state.boxes && !state.clean && !calibrating) drawBoxes(svg,f,viewport);
  document.querySelectorAll('[data-mode]').forEach(e=>e.setAttribute('aria-pressed',!calibrating && e.dataset.mode===state.mode));
  document.querySelectorAll('[data-distance]').forEach(e=>e.setAttribute('aria-pressed',!calibrating && e.dataset.distance===state.distance));
  $('boxes').setAttribute('aria-pressed',state.boxes && !state.clean && !calibrating);$('boxes').disabled=false;$('fit').value=state.fit;
  $('zoom').value=state.zoom || 1;$('calibration').value=state.calibration || 'off';$('clean')?.setAttribute('aria-pressed',!!state.clean);
  $('calibration-status').hidden=!calibrating;
  $('calibration-status').textContent=calibrating?'LED calibration · '+({gray:'Gray',detail:'PV Detail',fault:'Fixed Fault'}[state.calibration] || state.calibration):'';
  if(document.body.classList.contains('public-view')){
    const count=(payload.faults || []).length;
    document.querySelector('[data-distance="CLOSE"]').disabled=count===0;
    $('previous').disabled=$('next').disabled=count<2;
    const view=calibrating?'LED calibration':state.distance==='CLOSE' && fault()?'Close-up':'Whole scene';
    const target=state.distance==='CLOSE' && fault()?fault().id:`${count} simulated fault${count===1?'':'s'}`;
    $('status').textContent=`${view} · ${target} · ${f.width} × ${f.height} source pixels`;
  }else if($('status'))$('status').textContent=`${payload.identity} · ${calibrating?'CALIBRATION':state.distance} · ${f.width} × ${f.height} source pixels · ${fault()?.id || 'Healthy'} · ${state.fit==='fit'?'FIT: whole image, letterboxing':'FILL: edges cropped'}${payload.limitation?' · '+payload.limitation:''}`;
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
