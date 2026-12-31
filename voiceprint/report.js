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
  $('#reading').textContent='本人单独说话时误拒 '+missed[0]+' 句，旁人单独说话时误接 '+(200-missed[2])+' 句。两人等强时，有 '+missed[1]+' 句未通过验证。按此阈值重算，原系统的目标字错率为 '+(errors*100/total).toFixed(1)+'%。';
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
    const label=b.dataset.label?(active?'暂停':'试听')+b.dataset.label:(active?'暂停':isMix||track?'试听':'单听')+subject;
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
  const result=[['目标原文 · '+name,v.ref],['原系统',v.cosine>=.3?v.sense:'未通过验证'],['声纹引导',v.film]];
  const words=$('#words');
  words.replaceChildren();
  result.forEach(([label,value],i)=>{
    const dt=document.createElement('dt'),dd=document.createElement('dd'),meta=document.createElement('small');
    dt.textContent=label;dd.textContent=value||'无输出';
    if(i===1)meta.textContent='余弦 '+v.cosine.toFixed(3);
    else if(i>1)meta.textContent=value===v.ref?'与原文相同':v.film_edits+' 处编辑';
    dd.append(meta);words.append(dt,dd);
  });
  $('#interpretation').textContent='两次输入的混音完全相同。原系统的声纹得分变了，文字没变。声纹引导两次都写对了目标句。这里展示的是预先测得的结果。';
  playback();
}
all('[data-person]').forEach(b=>b.onclick=()=>selectTarget(+b.dataset.person));
selectTarget(0);
const measures=[['gate_sense','A　原系统'],['film','B　声纹调制'],['attn','C　交叉注意力']];
const readings={
  clean:'200 句单人录音中，A 的字错率最低。按整句统计，A 有 132 句与原文完全一致，B 有 139 句，C 有 26 句。',
  plus6:'本人比旁人强 6 dB 时，A 有 194 句通过验证，其中 71 句转写完全正确。B 和 C 分别有 147 句和 68 句完全正确。',
  equal:'两路语音等强时，A 有 178 句通过验证，其中 14 句与原文一致。B 和 C 分别有 118 句和 62 句完全正确。',
  minus6:'旁人比本人强 6 dB 时，A 拒绝了 87 句，转写完全正确的只有 1 句。B 和 C 分别有 87 句和 49 句完全正确。',
  playback:'中文目标句与系统合成回复等强混合时，A 的字符编辑次数超过了原文总字数。200 句中，A 有 3 句完全正确，B 有 136 句，C 有 122 句。',
  absent:'这 200 段录音中只有旁人说话。A 有 42 次输出了文字，B 有 178 次，C 有 159 次。输出一个字也计作一次。'
};
function choose(key){
  all('[data-scene]').forEach(b=>b.setAttribute('aria-pressed',b.dataset.scene===key));
  const absent=key==='absent';
  const title=absent?'仅旁人说话时的误输出率':'目标字错率';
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
  equal:['等强混音字错率','与原系统相比，10 位注册人的字错率均有下降。每人 20 句，按各自的参考总字数计算。',
    '与验证后用 B 相比，8 人的字错率下降，1 人持平，1 人上升。第 05 位注册人的字错率从 17.38% 升至 24.70%。'],
  absent:['一名旁人说话时的误输出率','原系统在 200 次测试中有 56 次误输出。按需复核在这组录音中未出现误输出。',
    '验证后用 B 有 52 次误输出。按需复核在这组录音中未出现误输出。'],
  double:['两名旁人说话时的误输出率','与原系统相比，8 人的误输出率下降，另 2 人在两种方案下均为零。3 次误输出均发生在直接通过验证的片段中。',
    '与验证后用 B 相比，8 人的误输出率下降，2 人持平。151 个需要分离复核的片段均未通过验证。']
};
let endpoint='equal',baseline=0;
function showPairs(){
  const [name,...notes]=palette[endpoint];
  $('#pair-title').textContent=name;
  const grid=$('#pair-table');
  const heading=baseline?'验证后用 B':'原系统';
  all('[data-endpoint]').forEach(b=>b.setAttribute('aria-pressed',b.dataset.endpoint===endpoint));
  all('[data-baseline]').forEach(b=>b.setAttribute('aria-pressed',Number(b.dataset.baseline)===baseline));
  const axis=endpoint==='equal'?100:50;
  grid.innerHTML='<span class="pair-head">注册人</span><span class="pair-head pair-axis"><span>0%</span><span>'+axis/2+'%</span><span>'+axis+'%</span></span><span class="pair-head"><em></em>'+heading+'</span><span class="pair-head"><em class="round"></em>按需复核</span>';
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

const zoom=$('#zoom'), view=$('.zoom-view'), figure=view.querySelector('img');
function zoomFit(fit) {
  view.classList.toggle('fit',fit);
  $('#fit').textContent=fit?'放大':'适应窗口';
  view.scrollTo(0,0);
}
for(const link of all('.graphic')) link.addEventListener('click',event=>{
  if(event.metaKey||event.ctrlKey||event.shiftKey||event.altKey||!zoom.showModal)return;
  event.preventDefault();
  figure.src=link.href;
  figure.alt=link.querySelector('img').alt;
  $('#zoom-title').textContent=link.nextElementSibling.firstElementChild.textContent;
  zoom.showModal();
  zoomFit(false);
  $('#close').focus();
});
$('#fit').onclick=()=>zoomFit(!view.classList.contains('fit'));
$('#close').onclick=()=>zoom.close();
zoom.onclick=e=>{if(e.target===zoom)zoom.close()};
