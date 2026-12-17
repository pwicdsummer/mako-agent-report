'use strict';
const $ = s => document.querySelector(s);
const all = s => Array.from(document.querySelectorAll(s));
const {sample,dist,summary} = window.results;
const menu = $('.menu');
function expand(on) {
  menu.setAttribute('aria-expanded', on);
  menu.setAttribute('aria-label', on ? '收起目录' : '展开目录');
  $('#nav').classList.toggle('open', on);
}
menu.onclick = () => expand(menu.getAttribute('aria-expanded') !== 'true');
document.addEventListener('click', e => { if(!menu.contains(e.target)) expand(false) });
document.addEventListener('keydown', e => {
  if(e.key === 'Escape' && $('#nav').classList.contains('open')) { expand(false); menu.focus() }
});
const links=all('nav a');
function updatePage(){
  const current=links.filter(a=>$(a.hash).getBoundingClientRect().top<155).at(-1);
  for(const a of links) {
    if(a===current) a.setAttribute('aria-current','location');
    else a.removeAttribute('aria-current');
  }
  const fraction=scrollY/Math.max(document.documentElement.scrollHeight-innerHeight,1);
  $('.mast').style.setProperty('--progress', (fraction*100)+'%');
}
addEventListener('scroll',updatePage,{passive:true});
updatePage();
$('#print').onclick=()=>window.print();
let folded=[];
addEventListener('beforeprint',()=>{folded=all('details:not([open])');folded.forEach(d=>d.open=true)});
addEventListener('afterprint',()=>folded.forEach(d=>d.open=false));

for(const plot of all('.timeplot')){
  const offsets=plot.dataset.offsets.split(',').map(Number);
  for(let x=0;x<=24;x+=6){
    plot.insertAdjacentHTML('beforeend','<i style="left:'+x/24*100+'%"></i><span style="left:'+x/24*100+'%">'+x+' s</span>');
  }
  offsets.forEach(t=>plot.insertAdjacentHTML('beforeend','<b title="第 '+t+' 秒" style="left:'+t/24*100+'%" class="'+(t===0?'target':'')+'"></b>'));
}
const addShape=(id,name,props)=>{
  const shape=document.createElementNS('http://www.w3.org/2000/svg',name);
  Object.entries(props).forEach(([key,value])=>shape.setAttribute(key,value));
  $(id).append(shape);
  return shape;
};
for(let n=0;n<28;n++){
  const h=Math.max(2,Math.min(21,2+sample.wave[n*5]*23));
  addShape('#wave','line',{x1:n*3+7,x2:n*3+7,y1:24-h,y2:24+h,stroke:'currentColor','stroke-width':1.9,'stroke-linecap':'round'});
}
for(let i=0;i<192;i++){
  addShape('#vector','rect',{x:2+i%24*3.91,y:3+Math.floor(i/24)*5.4,width:2.8,height:4.3,rx:.6,fill:'#b24f2c',opacity:.13+.87*Math.pow(Math.cos(i*31.18+i*i),2)});
}

const cut=$('#cut'), rows=[['clean','本人独说'],['equal','两人等强'],['absent','只有旁人']];
for(const [key,label] of rows){
  $('#scores').insertAdjacentHTML('beforeend','<div>'+label+'</div><canvas aria-hidden="true" id="chart-'+key+'"></canvas><div class="score-count" id="count-'+key+'"></div>');
}
function threshold(){
  const value=+cut.value;
  $('#cut-value').value=value.toFixed(2);
  cut.setAttribute('aria-valuetext','相似度 '+value.toFixed(2));
  for(const [key] of rows){
    const pts=dist[key],canvas=$('#chart-'+key),ctx=canvas.getContext('2d');
    const w=canvas.clientWidth,h=canvas.clientHeight,dpr=devicePixelRatio||1;
    canvas.width=Math.round(w*dpr);canvas.height=Math.round(h*dpr);
    ctx.scale(dpr,dpr);
    const x=v=>Math.max(0,(v+.20)/1.2)*w;
    ctx.fillStyle='#326b630a';ctx.fillRect(x(value),0,w-x(value),h);
    ctx.strokeStyle='#b45232';ctx.lineWidth=1.4;ctx.setLineDash([4,3]);
    ctx.beginPath();ctx.moveTo(x(value),0);ctx.lineTo(x(value),h);ctx.stroke();
    pts.forEach(([v],i)=>{
      ctx.fillStyle=v>=value?'#28645dbd':'#817a6a94';
      ctx.beginPath();ctx.arc(Math.min(w-2,Math.max(2,x(v))),5+((i*89)%199)/198*(h-10),w<300?1.4:2,0,Math.PI*2);ctx.fill();
    });
    $('#count-'+key).innerHTML='<b>'+pts.filter(([v])=>v>=value).length+'</b> / 200';
  }
  const equal=dist.equal, errors=equal.reduce((sum,[score,edits,length])=>sum+(score>=value?edits:length),0);
  const total=summary.equal.gate_sense.chars;
  const missed=rows.map(([key])=>dist[key].filter(([v])=>v<value).length);
  $('#reading').textContent='本人独说时被挡下 '+missed[0]+' 句，只有旁人时却放行 '+(200-missed[2])+' 句。两人等强时，整句被挡下 '+missed[1]+' 次。按这一门槛重算，现用方案的目标字错率为 '+(errors*100/total).toFixed(1)+'%。';
}
cut.oninput=threshold;
$('#reset').onclick=()=>{cut.value=.3;threshold()};
threshold();
new ResizeObserver(threshold).observe($('#scores'));

const audio = new Audio();
let source='mix',target=0;
audio.preload='none';
audio.src='assets/mix.wav';
const progress=sample.wave.map((v,i)=>{
  const h=2+52*v;
  return addShape('#sound','rect',{x:i*600/sample.wave.length,y:(58-h)/2,width:2.3,height:h,rx:1.1,fill:'#878174'});
});
const scrub=$('#scrub');
scrub.max=sample.duration;
function playback(){
  const mix=source==='mix',at=mix?audio.currentTime:0;
  const name=target?'乙':'甲';
  for(const b of all('.play')){
    const active=source===b.dataset.audio&&!audio.paused;
    b.classList.toggle('active',active);
    const isMix=b.dataset.audio==='mix';
    const track=b.dataset.audio.startsWith('track-');
    const subject=track?'分离后的'+(b.dataset.audio==='track-a'?'甲':'乙'):isMix?'双人混音':name+'的原音';
    const label=(active?'暂停':isMix||track?'试听':'单听')+subject;
    b.setAttribute('aria-label',label);
    if(b.querySelector('.play-name')) b.querySelector('.play-name').textContent=label;
  }
  progress.forEach((rect,i)=>rect.setAttribute('fill',at/sample.duration>i/progress.length?'#b44e2c':'#878174'));
  scrub.value=at;
  $('#stamp').value=at.toFixed(1)+' / '+sample.duration.toFixed(1)+' s';
}
function useSource(key){
  if(source===key)return;
  audio.pause();source=key;audio.src='assets/'+key+'.wav';
}
function fail(){
  for(const el of all('.audio-status'))el.innerHTML='无法播放。<a href="assets/'+source+'.wav" download>下载音频</a>';
}
for(const b of all('.play')){
  b.onclick=()=>{
    if(source===b.dataset.audio&&!audio.paused){audio.pause();return}
    useSource(b.dataset.audio);
    for(const el of all('.audio-status'))el.textContent='';
    audio.play().catch(e=>{if(e.name!=='AbortError')fail()});
  };
}
for(const key of ['play','pause','timeupdate','ended','loadedmetadata'])audio.addEventListener(key,playback);
scrub.oninput=()=>{const at=+scrub.value;useSource('mix');audio.preload='metadata';audio.currentTime=at;playback()};
function selectTarget(n){
  target=n;
  if(source!=='mix')useSource('mix');
  $('#solo').dataset.audio=n?'b':'a';
  all('[data-person]').forEach(b=>b.setAttribute('aria-pressed',+b.dataset.person===n));
  const v=sample.people[n],name=n?'乙':'甲';
  $('#demo-id').textContent='第 '+sample.pair+' 组 · 0 dB';
  const result=[['目标原文 · '+name,v.ref],['A　先验证',v.cosine>=.3?v.sense:'整句被拒绝'],['B　声纹调制',v.film],['C　交叉注意力',v.attn]];
  const words=$('#words');
  words.replaceChildren();
  result.forEach(([label,value],i)=>{
    const dt=document.createElement('dt'),dd=document.createElement('dd'),meta=document.createElement('small');
    dt.textContent=label;dd.textContent=value||'无输出';
    if(i===1)meta.textContent='余弦 '+v.cosine.toFixed(3);
    else if(i>1)meta.textContent=value===v.ref?'与原文相同':(i===2?v.film_edits:v.attn_edits)+' 处编辑';
    dd.append(meta);words.append(dt,dd);
  });
  $('#interpretation').textContent=sample.note;
  playback();
}
all('[data-person]').forEach(b=>b.onclick=()=>selectTarget(+b.dataset.person));
selectTarget(0);
const measures=[['gate_sense','A　先验证'],['film','B　声纹调制'],['attn','C　交叉注意力']];
const readings={
  clean:'没有人抢话时，现用方案 A 的字错率最低。C 在单人朗读上漏掉了许多字，不能因为模型结构更新就认定它更好。',
  plus6:'目标比旁人强 6 dB。A 放行 194 句，仍有近四分之一的字要改。B 已经能把更多目标内容从混音中读出来。',
  equal:'两路语音等强。A 放行 178 句，只有 14 句全文正确。B 在 200 次中完整写对 118 句，C 写对 62 句。',
  minus6:'旁人比本人强 6 dB。A 拒绝了 87 句，整句正确的只有 1 句。B 在 200 次中仍有 87 句完全正确。',
  playback:'中文目标句与项目合成回复等强混合。A 写进了大量额外文字，编辑次数超过了原文总字数。B 和 C 在这组跨来源混音上都能较好地保留目标句。',
  absent:'只给另一位说话人的声音。A 有 42 次仍输出文字，B 有 178 次，C 有 159 次。擅长选出一个人的话，不能保证他没说话时会保持沉默。'
};
function choose(key){
  all('[data-scene]').forEach(b=>b.setAttribute('aria-pressed',b.dataset.scene===key));
  const absent=key==='absent';
  const title=absent?'本人缺席时的出字率':'目标字错率';
  $('#plot-name').textContent=title;
  const series=measures.map(([k,label])=>{
    const val=summary[key][k];
    return [k,label,absent?100*val.emitted/val.n:val.cer];
  });
  const max=Math.max(100,Math.ceil(Math.max(...series.map(x=>x[2]))/10)*10);
  $('#bars').innerHTML=series.map(([cls,name,v])=>'<span>'+name+'</span><div><i class="'+cls+'" style="width:'+100*v/max+'%"></i></div><b>'+v.toFixed(absent?1:2)+'%</b>').join('');
  $('#observation').textContent=readings[key];
}
all('[data-scene]').forEach(b=>b.onclick=()=>choose(b.dataset.scene));
choose('equal');

// One row per target. The same twenty tasks are paired across all three paths.
const palette={
  equal:['等强混音字错率','全部 10 位注册人的字错率都下降了。每人 20 句，按各自原文字数计算。',
    '只换转写模型，已经能消除大部分错误。进一步复核后，8 人改善、1 人持平、1 人变差。第 05 位从 17.38% 升至 24.70%。'],
  absent:['单旁人出字率','10 人都改善。每位注册人各测 20 次，本轮没有误出字。样本有限，仍可能在新录音中出错。',
    '加入复核后，10 人都改善。每位注册人各测 20 次，此前共 52 次非空输出。'],
  double:['双旁人出字率','8 人改善，2 人原本就没有出字。3 次误出字都来自高分直接放行的分支。',
    '这组的两种对照恰好相同。8 人改善，2 人持平。151 次进入分离复核的录音全部被挡下。']
};
let endpoint='equal',baseline=0;
function showPairs(){
  const [name,...notes]=palette[endpoint];
  $('#pair-title').textContent=name;
  const grid=$('#pair-table');
  const heading=baseline?'换模型':'原系统';
  all('[data-endpoint]').forEach(b=>b.setAttribute('aria-pressed',b.dataset.endpoint===endpoint));
  all('[data-baseline]').forEach(b=>b.setAttribute('aria-pressed',Number(b.dataset.baseline)===baseline));
  const axis=endpoint==='equal'?100:50;
  grid.innerHTML='<span class="pair-head">注册人</span><span class="pair-head pair-axis"><span>0%</span><span>'+axis/2+'%</span><span>'+axis+'%</span></span><span class="pair-head"><em></em>'+heading+'</span><span class="pair-head"><em class="round"></em>新方案</span>';
  Object.values(window.comparison[endpoint]).forEach((row,i)=>{
    const old=row[baseline],now=row[2],l=Math.min(old,now),gap=Math.abs(old-now);
    const format=n=>n.toFixed(endpoint==='equal'?2:0)+'%';
    const style='--base:'+100*old/axis+'%;--new:'+100*now/axis+'%;--lo:'+100*l/axis+'%;--gap:'+100*gap/axis+'%';
    grid.insertAdjacentHTML('beforeend','<span>'+String(i+1).padStart(2,'0')+'</span><div aria-hidden="true" class="pair-plot'+(gap===0?' tie':'')+'" style="'+style+'"><i></i></div><span>'+format(old)+'</span><b>'+format(now)+'</b>');
  });
  $('#pair-text').textContent=notes[baseline];
}
all('[data-endpoint]').forEach(b=>b.onclick=()=>{endpoint=b.dataset.endpoint;showPairs()});
all('[data-baseline]').forEach(b=>b.onclick=()=>{baseline=Number(b.dataset.baseline);showPairs()});
showPairs();
