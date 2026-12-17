'use strict';
const $ = id => document.getElementById(id);
const all = selector => Array.from(document.querySelectorAll(selector));
const icons = {
  phones:'M3 14v-2a9 9 0 0 1 18 0v2M3 14h4v7H5a2 2 0 0 1-2-2zM21 14h-4v7h2a2 2 0 0 0 2-2z',
  sliders:'M3 6h3m4 0h11M3 12h11m4 0h3M3 18h5m4 0h9M6 4h4v4H6zM14 10h4v4h-4zM8 16h4v4H8z',
  chart:'M3 3v18h18M6 15l5-6 4 3 6-8', refresh:'M21 4v6h-6M3 20v-6h6M4 9a8.5 8.5 0 0 1 15-3l2 4M3 14l2 4a8.5 8.5 0 0 0 15-3',
  search:'M17 17l5 5M19 11a8 8 0 1 0-16 0 8 8 0 1 0 16 0',
  plus:'M12 5v14M5 12h14',left:'M15 5l-7 7 7 7',right:'M9 5l7 7-7 7',
  eye:'M2 12q10-15 20 0-10 15-20 0zM15 12a3 3 0 1 0-6 0 3 3 0 1 0 6 0',
  download:'M12 3v12m-5-5 5 5 5-5M4 16v5h16v-5',restart:'M5 5v14m14-14L8 12l11 7z',
  play:'M7 4v16l13-8z',pause:'M6 5h4v14H6zM14 5h4v14h-4z',
  wave:'M2 10v4m4-8v12m4-16v20m4-16v12m4-10v8m4-6v4'
};
function icon(name,size=17) {
  const node=document.createElementNS('http://www.w3.org/2000/svg','svg');
  node.setAttribute('viewBox','0 0 24 24');
  node.setAttribute('width',size); node.setAttribute('height',size);
  node.setAttribute('aria-hidden','true');
  const path=document.createElementNS(node.namespaceURI,'path');
  path.setAttribute('d',icons[name]); path.setAttribute('stroke','currentColor');
  path.setAttribute('stroke-width','1.8'); path.setAttribute('stroke-linecap','round');
  path.setAttribute('stroke-linejoin','round');
  path.setAttribute('fill',['play','pause'].includes(name)?'currentColor':'none');
  node.append(path);
  return node;
}
all('[data-i]').forEach(el=>el.append(icon(el.dataset.i)));
function el(tag,text,cls) {
  const node=document.createElement(tag);
  if (cls) node.className=cls;
  if (text!=null) node.textContent=text;
  return node;
}
function message(text) {
  $('alert').hidden=false; $('alert').textContent=text;
  clearTimeout(message.timer); message.timer=setTimeout(()=>$('alert').hidden=true,5200);
}
async function api(path,body,raw=false) {
  const options={headers:{'X-Studio':document.querySelector('meta[name=session]').content}};
  if (body) {
    options.method='POST'; options.body=JSON.stringify(body);
    options.headers['Content-Type']='application/json';
  }
  const response=await fetch('/api/'+path,options);
  if(!response.ok){
    const data=await response.json().catch(()=>({}));
    throw Error(data.detail || (response.status===403?'工作台已重启，请刷新页面。':'文件不可用或校验失败，请刷新实验记录。'));
  }
  return raw?response.arrayBuffer():response.json();
}
function safe(job){return (...args)=>Promise.resolve().then(()=>job(...args)).catch(e=>message(e.message))}
function pressed(button,flag){button.setAttribute('aria-pressed',String(flag))}
function fill(select,pairs) {
  const before=select.value;
  select.replaceChildren(...pairs.map(([v,t])=>new Option(t,v)));
  if(pairs.some(p=>String(p[0])===before)) select.value=before;
}
const fixed=(v,n=3)=>Number.isFinite(v)?v.toFixed(n):'—';
const num=v=>String(v).padStart(2,'0');
const dateLabel=id=>id.slice(4,6)+'/'+id.slice(6,8)+'  '+id.slice(9,11)+':'+id.slice(11,13);
function title(id){
  if(id.includes('~'))return 'LoRA 对照 '+id.split('~')[1].slice(-2);
  return {synth:'单条合成',compare:'参数对照',tune:'参数搜索',benchmark:'流式基准'}[id.split('-')[2]] || '合成实验';
}
const modes={continuation:'续写',reference:'音色参考',ref_continuation:'参考与续写'};
const ratingsKey='voxlab.local-listening.1';
let library,run,groups,group,slots=[],blind=false,active=0,round=0,loading=0;
let currentPage='listen',scores={},decoding,playing=false,position=0,startTime=0,source,anim;
try{scores=JSON.parse(localStorage.getItem(ratingsKey))||{}}catch{}
const clips=new Map();
const context=()=>decoding ||= new AudioContext({sampleRate:48000});
const itemKey=row=>[run.id,row.index,row.sha].join('/');
const voteKey=row=>[run.id,row.sha,row.variant,row.prompt,row.repeat].join(':');
function page(name){
  pause();currentPage=name;
  all('.page').forEach(node=>node.hidden=node.id!==name);
  all('nav button').forEach(btn=>btn.classList.toggle('selected',btn.dataset.page===name));
  if(name==='monitor')drawLoss();
  if(name==='listen')draw();
}
all('nav button').forEach(btn=>btn.onclick=()=>page(btn.dataset.page));
$('create').onclick=()=>page('new');
$('watch').onclick=()=>page('monitor');
function records(){
  const list=$('list'), filter=$('filter').value.trim().toLowerCase();
  list.replaceChildren();
  for(const row of library.runs){
    const name=title(row.id);
    if(!(row.id+name+dateLabel(row.id)).toLowerCase().includes(filter))continue;
    const button=el('button',null,'record'+(row.id===run?.id?' active':''));
    button.title=row.id;button.dataset.id=row.id;
    const sym=el('span',null,'symbol');sym.append(icon(row.id.includes('benchmark')?'chart':'wave',19));
    const info=el('span'); info.append(el('strong',name+' · '+row.size+' 条'),el('small',dateLabel(row.id)+'  ·  '+row.id.split('~')[0].slice(-4)));
    button.append(sym,info);button.onclick=safe(()=>openRun(row.id));list.append(button);
  }
  if(!list.childElementCount)list.append(el('p','暂无匹配记录'));
  const current=list.querySelector('.active');
  if(current&&list.scrollWidth>list.clientWidth)list.scrollLeft=current.offsetLeft-list.offsetLeft-10;
}
$('filter').oninput=records;
async function openRun(key) {
  const ticket=++loading;pause();clips.clear();
  const data=await api('run/'+encodeURIComponent(key));
  if(ticket!==loading)return;
  run=data;blind=false;
  groups=Array.from(new Set(run.items.map(r=>r.prompt+'-'+r.repeat)));
  fill($('sentence'),groups.map((g,i)=>{
    const [p,n]=g.split('-');return [i,'文本 '+num(p)+' · 第 '+n+' 轮'];
  }));
  $('runTitle').textContent=title(key)+' · '+run.items.length+' 条样音';
  $('runID').textContent=key.replaceAll('~',' / ');
  $('empty').hidden=true;$('session').hidden=false;
  records();selectGroup(0);
}
function selectGroup(i){
  pause();position=0;active=0;round=i;
  $('sentence').selectedIndex=i;
  $('prev').disabled=i===0;$('next').disabled=i===groups.length-1;
  group=run.items.filter(r=>r.prompt+'-'+r.repeat===groups[i]);
  const rank=r=>run.ranking.findIndex(k=>k.variant===r.variant);
  group.sort((a,b)=>run.ranking.length?rank(a)-rank(b):a.variant.localeCompare(b.variant));
  if(blind)for(let k=group.length-1;k>0;k--){
    const j=crypto.getRandomValues(new Uint32Array(1))[0]%(k+1);
    [group[k],group[j]]=[group[j],group[k]];
  }
  slots=group.slice(0,2);
  $('results').hidden=blind;$('instructions').hidden=!blind;$('rate').hidden=!blind;
  $('export').disabled=blind;pressed($('blind'),blind);
  if(blind)$('results').querySelector('tbody').replaceChildren();
  renderLanes();
}
$('sentence').onchange=e=>selectGroup(e.target.selectedIndex);
$('prev').onclick=()=>selectGroup(round-1);
$('next').onclick=()=>selectGroup(round+1);
$('blind').onclick=()=>{blind=!blind;selectGroup(round)};
function label(r) {
  if(blind)return '匿名样音 '+num(group.indexOf(r)+1);
  if(!r.cfg)return (r.variant==='post'?'逐段 HTTP':'自动选择')+' · '+r.transport;
  return r.variant+'　CFG '+r.cfg+' · '+r.steps+' 步 · '+modes[r.mode];
}
async function loadClip(row) {
  const key=itemKey(row);
  if(!clips.has(key)) {
    const bytes=await api('audio/'+key,null,true);
    const buffer=await context().decodeAudioData(bytes);
    if(!run||itemKey(row)!==key)return;
    clips.set(key,buffer);
    while(clips.size>8){
      const remove=[...clips.keys()].find(k=>!slots.some(s=>itemKey(s)===k));
      if(remove)clips.delete(remove);else break;
    }
  }
}
function renderLanes(){
  const ticket=++loading;
  $('lanes').replaceChildren();
  slots.forEach((r,i)=>{
    const letter='AB'[i], lane=el('div',null,'lane'),head=el('div',null,'laneHead');
    const btn=el('button',letter,'letter');btn.onclick=()=>activate(i);
    const select=el('select');select.setAttribute('aria-label','样音 '+letter);
    fill(select,group.map(s=>[s.index,label(s)]));select.value=r.index;
    select.onchange=()=>assign(i,group.find(s=>s.index===Number(select.value)));
    head.append(btn,select,el('span',fixed(r.seconds,2)+' s','duration'));
    const canvas=el('canvas',null,'wave');canvas.setAttribute('aria-label',letter+' 波形，点击定位');
    canvas.onpointerdown=e=>{
      const rect=canvas.getBoundingClientRect();
      const t=(e.clientX-rect.left)/rect.width*Math.max(...slots.map(duration));
      seek(i,t);
    };
    lane.append(head,canvas);$('lanes').append(lane);
  });
  $('b').disabled=slots.length===1;
  $('play').disabled=true;
  Promise.all(slots.map(loadClip)).then(()=>{
    if(ticket===loading){$('play').disabled=false;draw()}
  }).catch(e=>{if(ticket===loading)message(e.message)});
  updatePlayer();if(!blind)results();
}
function assign(i,row){
  if(slots[i]===row){activate(i);return}
  pause();
  const other=slots.indexOf(row);
  if(other>=0)slots[other]=slots[i];
  slots[i]=row;active=i;
  position=Math.min(position,row.seconds);renderLanes();
}
function duration(row){return clips.get(itemKey(row))?.duration||row.seconds}
function clock(){return playing?context().currentTime-startTime:position}
function pause(){
  if(!playing)return;
  position=clock();playing=false;cancelAnimationFrame(anim);
  if(source){source.onended=null;source.stop();source.disconnect();source=null}
  updatePlayer();
}
function seek(i,t){
  const resume=playing;pause();active=i;
  position=Math.min(Math.max(0,t),duration(slots[i]));
  if(position>=duration(slots[i]))position=0;
  updatePlayer();if(resume)play();
}
function activate(i){if(slots[i]&&active!==i)seek(i,clock())}
function play(){
  if(!slots.length||$('play').disabled||playing)return;
  const ac=context(),buffer=clips.get(itemKey(slots[active]));
  if(!buffer)return;
  ac.resume().catch(()=>message('浏览器未允许播放音频。'));
  if(position>=buffer.duration-.01)position=0;
  const next=ac.createBufferSource();next.buffer=buffer;next.connect(ac.destination);
  next.onended=()=>{if(source===next){source=null;playing=false;position=0;updatePlayer()}};
  source=next;startTime=ac.currentTime-position;next.start(0,position);playing=true;
  updatePlayer();
  const frame=()=>{if(playing){draw();anim=requestAnimationFrame(frame)}};
  anim=requestAnimationFrame(frame);
}
$('a').onclick=()=>activate(0);$('b').onclick=()=>activate(1);
$('play').onclick=()=>playing?pause():play();
$('restart').onclick=()=>seek(active,0);
document.addEventListener('keydown',e=>{
  if(e.ctrlKey||e.metaKey||e.altKey||e.repeat||currentPage!=='listen'||!slots.length||
     ['INPUT','SELECT','TEXTAREA'].includes(e.target.tagName))return;
  if(e.code==='Space'){e.preventDefault();$('play').click()}
  if(e.code==='KeyA')activate(0);if(e.code==='KeyB')activate(1);
});
function updatePlayer(){
  $('play').replaceChildren(icon(playing?'pause':'play',21));
  $('play').setAttribute('aria-label',playing?'暂停':'播放');
  pressed($('a'),active===0);pressed($('b'),active===1);
  all('.lane').forEach((lane,i)=>lane.classList.toggle('active',active===i));
  if(blind)updateScores();
  draw();
}
function canvas2D(canvas){
  const {width:w,height:h}=canvas.getBoundingClientRect(),d=devicePixelRatio||1;
  if(canvas.width!==Math.round(w*d)||canvas.height!==Math.round(h*d)){
    canvas.width=Math.round(w*d);canvas.height=Math.round(h*d);
  }
  const ctx=canvas.getContext('2d');ctx.setTransform(d,0,0,d,0,0);ctx.clearRect(0,0,w,h);
  return {ctx,w,h};
}
const peaks=new WeakMap();
function bars(buffer,n){
  const previous=peaks.get(buffer);
  if(previous?.length===n)return previous;
  const data=buffer.getChannelData(0),step=data.length/n,values=new Float32Array(n);
  let max=.0001;
  for(let x=0;x<n;x++){
    let v=0;
    for(let j=Math.floor(x*step);j<(x+1)*step;j++)v=Math.max(v,Math.abs(data[j]||0));
    values[x]=Math.sqrt(v);max=Math.max(v,max);
  }
  for(let x=0;x<n;x++)values[x]/=max;
  peaks.set(buffer,values);return values;
}
function draw(){
  if(!slots.length||currentPage!=='listen')return;
  const t=clock();
  const scale=Math.max(...slots.map(duration));
  $('time').textContent=fixed(t,2)+' / '+fixed(duration(slots[active]),2)+' s';
  all('canvas.wave').forEach((canvas,i)=>{
    const {ctx,w,h}=canvas2D(canvas);
    if(!w)return;
    const row=slots[i],buffer=clips.get(itemKey(row)),total=duration(row),mid=(h-20)/2;
    const xTime=Math.min(1,t/scale)*w;
    if(!buffer){ctx.fillStyle='#687695';ctx.fillText('正在载入波形…',8,mid);return}
    ctx.font='11px Consolas, monospace';ctx.fillStyle='#76849a';
    const unit=[.25,.5,1,2,5,10,20,30,60].find(u=>u*w/scale>65)||120;
    for(let s=0;s<scale;s+=unit){
      const x=s/scale*w;
      ctx.fillStyle='#dbe3ee';ctx.fillRect(x,3,1,h-19);
      ctx.fillStyle='#657792';if(x<w-29)ctx.fillText(s+'s',x+1,h-4);
    }
    const span=w*total/scale;
    const values=bars(buffer,Math.max(1,Math.floor(span/3.1)));
    const colors=i?['#04776c','#28a698']:['#224ccf','#5276e9'];
    values.forEach((v,j)=>{
      const x=j*span/values.length,amp=Math.max(1,v*(mid-3));
      ctx.fillStyle=colors[Number(x>xTime)];ctx.fillRect(x,mid-amp,2.05,amp*2);
    });
    if(t>0){
      ctx.fillStyle='#142544';ctx.fillRect(xTime-1,0,1.5,h-15);
      ctx.beginPath();ctx.moveTo(xTime-4,0);ctx.lineTo(xTime,6);ctx.lineTo(xTime+4,0);ctx.fill();
    }
  });
}
function results(){
  const ranked=run.ranking.length>0;
  $('tableTitle').textContent=ranked?'候选排名':'样音明细';
  $('order').textContent=ranked?'异常数 → 字错率 → 音色相似度 → RTF':'当前文本与轮次';
  const head=el('tr');
  ['#','候选','CFG','步数','RTF ↓','字错率 ↓','音色相似度 ↑','自然度','试听'].forEach(t=>head.append(el('th',t)));
  document.querySelector('thead').replaceChildren(head);
  const body=document.querySelector('tbody');body.replaceChildren();
  group.forEach((r,i)=>{
    const tr=el('tr'),stats=run.ranking.find(k=>k.variant===r.variant)||r;
    const fields=[num(i+1),r.variant,r.cfg||'—',r.steps||'—',fixed(stats.rtf),
      stats.cer==null?'—':fixed(stats.cer*100,2)+'%',fixed(stats.similarity),scores[voteKey(r)]?.score||'—'];
    fields.forEach(value=>tr.append(el('td',value)));
    if(stats.flagged||r.limit_reached||r.clipped_fraction){
      const cell=tr.children[1];cell.className='warn';cell.append(' ⚠');cell.title='存在削波或触及长度上限';
    }
    const actions=el('td');
    'AB'.split('').slice(0,slots.length).forEach((letter,j)=>{
      const set=el('button',letter); set.setAttribute('aria-label','将 '+r.variant+' 设为 '+letter);
      set.onclick=()=>assign(j,r);pressed(set,slots[j]===r);actions.append(set);
    });
    tr.append(actions);body.append(tr);
  });
  $('tableNote').textContent=(ranked?'自动指标汇总本次实验全部文本。自然度来自当前样音的盲听评分。':'未评估的指标显示为横线。')+
    ' RTF 为生成耗时与音频时长之比，越低越快。';
}
function updateScores(){
  const key=voteKey(slots[active]);
  $('scores').replaceChildren();
  for(let i=1;i<=5;i++){
    const btn=el('button',i);
    pressed(btn,scores[key]?.score===i);
    btn.onclick=()=>{
      scores[key]={score:i,time:new Date().toISOString()};
      try{localStorage.setItem(ratingsKey,JSON.stringify(scores))}
      catch{message('本机存储不可用，请在关闭页面前导出评分。')}
      updateScores();
    };
    $('scores').append(btn);
  }
}
$('export').onclick=()=>{
  const items=run.items.filter(r=>scores[voteKey(r)]).map(r=>({...r,...scores[voteKey(r)]}));
  if(!items.length)return message('请先打开盲听模式，为样音评分。');
  const payload=JSON.stringify({run:run.id,metric:'naturalness 1-5',items},null,2);
  const link=el('a');link.href=URL.createObjectURL(new Blob([payload],{type:'application/json'}));
  link.download=run.id+'-naturalness.json';link.click();setTimeout(()=>URL.revokeObjectURL(link.href),1000);
};
function form(train){
  pressed($('tuneTab'),!train);pressed($('trainTab'),train);
  $('trainForm').hidden=!train;$('tuneForm').hidden=train;
  $('explain').textContent=train?'基座参数冻结，仅训练 LoRA。第一步和每 25 步保存一次检查点。':
    '使用内置合成参考和原生模型。选择适配器后，同一组参数会分别生成基座和 LoRA 样音，流式服务保持原配置。';
}
$('trainTab').onclick=()=>form(true);$('tuneTab').onclick=()=>form(false);
form(false);
const numbers=id=>$(id).value.split(/[,，]/).map(s=>Number(s.trim()));
function grid(){
  const mode=$('mode').value;
  return {prompts:$('prompts').value.split(/\n/).map(s=>s.trim()).filter(Boolean),
    steps:numbers('steps'),cfg:numbers('cfg'),seed:Number($('seed').value),
    modes:mode==='all'?Object.keys(modes):[mode]};
}
function count(){
  const plan=grid(),n=plan.steps.length*plan.cfg.length*plan.modes.length;
  $('count').textContent=n+' 组参数 · '+n*plan.prompts.length*($('adapter').value?2:1)+' 条样音';
  $('authBox').hidden=!$('adapter').value;
  $('authorised').required=!!$('adapter').value;
}
$('tuneForm').oninput=count;
$('adapter').onchange=()=>{$('authorised').checked=false;count()};
async function submit(body){
  const data=await api('jobs',body);
  library.job=data;$('consent').checked=false;$('authorised').checked=false;
  jobStatus();page('monitor');schedule();
}
$('tuneForm').onsubmit=e=>{
  e.preventDefault();
  safe(()=>submit({kind:'tune',grid:grid(),evaluate:$('evaluate').checked,
    adapter:$('adapter').value||null,consent:$('authorised').checked}))();
};
$('trainForm').onsubmit=e=>{
  e.preventDefault();
  safe(()=>submit({kind:'train',manifest:$('manifest').value,steps:+$('trainSteps').value,
    lr:+$('lr').value,rank:+$('rank').value,seed:+$('trainSeed').value,consent:$('consent').checked}))();
};
function jobStatus(){
  const job=library.job;
  const pending=library.pending.find(p=>p.id===job.run);
  const train=library.training.find(p=>p.id===job.run);
  const done=pending?.done||train?.loss.at(-1)?.[0]||0,total=pending?.total||train?.steps;
  const status=(job.phase||'当前没有工作台任务')+
    (total&&job.active?' · '+done+' / '+total:'')+(job.run?'　'+job.run:'');
  all('.job').forEach(node=>node.textContent=status);
  $('progress').hidden=!job.active;
  if(total){$('progress').max=total;$('progress').value=done}else $('progress').removeAttribute('value');
  $('toResults').hidden=!library.runs.some(r=>r.id===job.run);
  all('.submit button').forEach(btn=>btn.disabled=!!job.active);
}
$('toResults').onclick=safe(async()=>{await openRun(library.job.run);page('listen')});
function drawLoss(){
  if(!library||currentPage!=='monitor')return;
  const t=library.training.find(r=>r.id===$('training').value);
  $('choose').hidden=!t?.ready;
  $('dataset').textContent=t?(t.ready?'已核验适配器':'训练尚未完成')+(t.dataset_sha256?' · 数据集 '+t.dataset_sha256.slice(0,12):''):'暂无训练记录';
  const {ctx,w,h}=canvas2D($('loss'));$('stats').replaceChildren();
  if(!t)return;
  const last=t.loss.at(-1);
  for(const [name,value] of [['已完成步数',(last?.[0]||0)+' / '+t.steps],['最新损失',fixed(last?.[1],5)],['Rank',t.rank],['学习率',t.lr]]){
    const card=el('div');card.append(el('small',name),el('strong',value));$('stats').append(card);
  }
  if(!last)return;
  const values=t.loss.map(r=>r[1]),max=Math.max(...values)*1.1 || 1,min=Math.min(...values)*.92;
  const x=step=>50+(w-76)*(step-1)/Math.max(1,last[0]-1);
  const y=v=>12+(h-45)*(max-v)/(max-min);
  ctx.font='12px Consolas,monospace';
  for(let k=0;k<=4;k++){
    const v=min+(max-min)*k/4;
    ctx.fillStyle='#e4e9f3';ctx.fillRect(47,y(v),w-61,1);
    ctx.fillStyle='#62718c';ctx.fillText(fixed(v),2,y(v)+4);
  }
  ctx.beginPath();ctx.strokeStyle='#355bdb';ctx.lineWidth=2;
  t.loss.forEach(([step,v])=>ctx.lineTo(x(step),y(v)));ctx.stroke();
  ctx.fillStyle='#355bdb';
  t.loss.forEach(([step,v],i)=>{
    if(i%Math.ceil(t.loss.length/Math.max(2,w/85))===0||step===last[0]){
      ctx.beginPath();ctx.arc(x(step),y(v),4,0,Math.PI*2);ctx.fill();
      ctx.fillText(String(step),x(step)-5,h-7);
    }
  });
}
$('training').onchange=drawLoss;
$('choose').onclick=()=>{
  $('adapter').value=$('training').value;$('adapter').onchange();
  form(false);page('new');
};
function schedule(){
  clearTimeout(schedule.timer);
  schedule.timer=setTimeout(safe(refresh),library.job.active?2200:15000);
}
async function refresh(){
  const previous=library?.job?.active;
  try {
    const data=await api('library');
    library=data;
    $('empty').hidden=!!data.runs.length;
    records();
    const recommended=data.runs.find(r=>r.id.includes('-tune-')&&r.quality&&r.size>=2)||data.runs.find(r=>r.size>=2);
    if(!run&&data.runs.length)await openRun((recommended||data.runs[0]).id);
    fill($('adapter'),[['','VoxCPM2 · 基座模型'],...data.training.filter(t=>t.ready).map(t=>[t.id,'Rank '+t.rank+' · '+t.id])]);
    fill($('manifest'),[['',data.manifests.length?'请选择训练清单':'请先在 data 中添加 .jsonl 文件'],...data.manifests.map(m=>[m,m])]);
    const previousRun=$('training').value;
    fill($('training'),data.training.map(t=>[t.id,t.id]));
    if(data.job.active&&data.training.some(t=>t.id===data.job.run)&&previousRun!==data.job.run)$('training').value=data.job.run;
    jobStatus();drawLoss();count();
    if(previous&&!data.job.active)message(data.job.phase);
  }finally{if(library)schedule()}
}
$('refresh').onclick=safe(refresh);
window.addEventListener('resize',()=>{draw();drawLoss()});
safe(refresh)();
