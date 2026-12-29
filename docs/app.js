'use strict';
const $=s=>document.querySelector(s), $$=s=>Array.from(document.querySelectorAll(s));
const icons={
 github:'<path fill="currentColor" stroke="none" d="M12 1a11.1 11.1 0 0 0-3.5 21.6c.55.1.76-.24.76-.53v-2c-3.1.67-3.75-1.32-3.75-1.32-.5-1.3-1.24-1.63-1.24-1.63-1-.69.08-.68.08-.68 1.12.08 1.71 1.15 1.71 1.15.99 1.71 2.61 1.22 3.25.93.1-.72.4-1.22.7-1.49-2.47-.28-5.07-1.24-5.07-5.49 0-1.22.43-2.21 1.15-2.99-.11-.28-.5-1.41.11-2.95 0 0 .93-.3 3.06 1.14a10.67 10.67 0 0 1 5.58 0c2.13-1.44 3.05-1.14 3.05-1.14.61 1.54.23 2.67.11 2.95.72.78 1.15 1.77 1.15 2.99 0 4.26-2.6 5.2-5.08 5.47.4.35.76 1.03.76 2.08v3.09c0 .29.2.64.77.53A11.1 11.1 0 0 0 12 1Z"/>',
 globe:'<circle cx="12" cy="12" r="9.3"/><ellipse cx="12" cy="12" rx="4.1" ry="9.3"/><path d="M3 12h18"/>',
 menu:'<path d="M3 6h18M3 12h18M3 18h18"/>',x:'<path d="M5 5l14 14M19 5 5 19"/>',
 grid:'<rect x="3" y="3" width="7" height="7" rx="1"/><rect x="14" y="3" width="7" height="7" rx="1"/><rect x="3" y="14" width="7" height="7" rx="1"/><rect x="14" y="14" width="7" height="7" rx="1"/>',
 list:'<path d="M8 5h13M8 12h13M8 19h13M3 5h.5M3 12h.5M3 19h.5"/>',
 out:'<path d="M5 19 19 5M5 5h14v14"/>',arrow:'<path d="M3 12h17m-7-7 7 7-7 7"/>',
 play:'<path d="M6 4.5v15L19 12z" fill="currentColor" stroke-linejoin="round"/>',pause:'<path stroke-width="4" d="M7.5 5v14M16.5 5v14"/>',
 r:'<path d="m9 5 7 7-7 7"/>',l:'<path d="m15 5-7 7 7 7"/>',down:'<path d="m5 9 7 7 7-7"/>',
 search:'<circle cx="10" cy="10" r="7"/><path d="m15 15 6 6"/>',
 zoom:'<circle cx="10" cy="10" r="7"/><path d="m15 15 6 6M10 7v6m-3-3h6"/>',
 move:'<path d="M9 5l3-3 3 3M12 2v20m-3-3 3 3 3-3M5 9l-3 3 3 3M2 12h20m-3-3 3 3-3 3"/>',
 expand:'<path d="M3 9V3h6M15 3h6v6m0 6v6h-6M9 21H3v-6"/>',
 plus:'<path d="M4 12h16M12 4v16"/>',minus:'<path d="M4 12h16"/>',
 download:'<path d="M12 3v12m-5-5 5 5 5-5M4 16v5h16v-5"/>',
 reset:'<path d="M3 11a9 9 0 1 1 2 7M3 4v7h7"/>',
 cube:'<path d="m12 2 9 5v10l-9 5-9-5V7zM3 7l9 5 9-5m-9 5v10"/>',
 next:'<path d="M5 5v14l11-7z" fill="currentColor"/><path d="M19 5v14"/>',
 prev:'<path d="M19 5v14L8 12z" fill="currentColor"/><path d="M5 5v14"/>',
 photo:'<rect x="2" y="4" width="20" height="16" rx="2"/><circle cx="8" cy="9" r="1.5"/><path d="m3 18 5-5 3 3 5-6 6 7"/>',
 pulse:'<path d="M2 13h5l3-9 4 16 3-10 2 3h3"/>',
 layers:'<path d="m2 8 10-5 10 5-10 5zM2 12l10 5 10-5M2 16l10 5 10-5"/>',
 back:'<path d="M21 12H3m7-7-7 7 7 7"/>',
 link:'<path d="M9 15l6-6m-8 2-2 2a4 4 0 0 0 6 6l2-2m4-4 2-2a4 4 0 0 0-6-6l-2 2"/>'
};
const icon=(s,w=18)=>`<svg width="${w}" height="${w}" class="ico" aria-hidden="true" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round">${icons[s]}</svg>`;
const github='https://github.com/aftersyy/LeatherLib';
const main=$('#main'), dialog=$('#overlay'), header=$('#header');
let en=false;
try{en=localStorage.getItem('ll:lang')==='en'}catch{}
const t=(c,e)=>en?e:c, nameOf=s=>en?s.en:s.zh, num=n=>String(n).padStart(3,'0');
const key=n=>'Leather_'+num(n);
const micro=s=>t(['光滑','微孔','颗粒'],['Smooth','Micro-pored','Granular'])[s.micro];
const macro=s=>t(['无压纹','柔边起伏','锐边起伏'],['Unembossed','Soft-edged relief','Sharp relief'])[s.macro];
const tier=s=>t(['较软','中等','较硬'],['Soft','Medium','Hard'])[s.tier];
const special=s=>picks.includes(s.id);
const portrait=(s,big=false,load='lazy')=>`<img src="assets/${big?'rgb':'thumb'}/${num(s.id)}.jpg" alt="${key(s.id)} · ${nameOf(s)}" draggable="false" loading="${load}">`;
const linkOut=(url,txt)=>`<a class="ext" href="${url}" target="_blank" rel="noopener">${txt} ${icon('out',14)}</a>`;
const ib=(key,id,title,extra='')=>`<button class="icobtn ${extra}" id="${id}" title="${title}" aria-label="${title}">${icon(key)}</button>`;
function label(n){return `<span class="snum">${key(n)}</span>`}
function branded(){return `<a href="#home" class="brand"><img width="170" height="34" src="leatherlib.svg" alt="LeatherLib"></a>`}
const opt=(k,n,active)=>`<option value="${k}" ${String(k)===String(active)?'selected':''}>${n}</option>`;
function dropdown(id,title,options,active,cl=''){
  return `<label class="select ${cl}"><select id="${id}" aria-label="${title}">${options.map(([k,v])=>opt(k,v,active)).join('')}</select>${icon('down',14)}</label>`
}
function setTitle(v){document.title=v+' · LeatherLib'}
function topbar(current){
  const nav=[['home',t('首页','Home')],['library',t('样品库','Collection')],['interactive',t('交互展示','Interactive')],['about',t('数据与方法','Data & methods')]];
  header.innerHTML=`<div class="container headin">${branded()}<nav>${nav.map(([h,l])=>`<a href="#${h}" ${h===current?'aria-current="page"':''}>${l}</a>`).join('')}</nav>
   <div class="rightnav"><button id="language" aria-label="${t('Switch to English','切换中文')}">${icon('globe',17)} ${t('EN','中文')}</button><i></i>${linkOut(github,icon('github',19)+' GitHub')}${ib('menu','menu',t('菜单','Menu'))}</div></div>`;
  $('#menu').onclick=()=>header.classList.toggle('expanded');
  $('#language').onclick=()=>{
    en=!en;try{localStorage.setItem('ll:lang',en?'en':'zh')}catch{}render(true);
  };
  header.classList.remove('expanded');
  $('#footer').innerHTML=`<div class="container footin">${branded()}<span>${t('多模态皮革数据集','Multimodal leather dataset')}</span><div>${linkOut('https://creativecommons.org/licenses/by/4.0/','CC BY 4.0')}${linkOut(github,'GitHub')}<a href="#about">${t('数据说明','Dataset')}</a></div></div>`
}
const ui={q:'',micro:'',macro:'',tier:'',only:false,sort:'asc',view:'grid',scroll:0,from:'home',sample:78,action:'P02',scan:1,mode:'surf',speed:1};
let route='',releasePane=()=>{},releaseDialog=()=>{},epoch=0;
function cleanPane(){releasePane();releasePane=()=>{}}
function fetchAsset(key,type){
  if(LLData[key])return Promise.resolve(LLData[key]);
  return new Promise((resolve,reject)=>{
    const s=document.createElement('script');
    s.src='assets/'+type+'/'+key+'.js';s.onload=()=>{s.remove();LLData[key]?resolve(LLData[key]):reject(Error(key))};s.onerror=()=>{s.remove();reject(Error(key))};
    document.head.append(s)
  })
}
function unpack(b64,T){let raw=atob(b64),b=new Uint8Array(raw.length);for(let i=0;i<raw.length;i++)b[i]=raw.charCodeAt(i);return new T(b.buffer)}
function home(){
  setTitle(t('皮革多模态数据集','Multimodal leather dataset'));
  main.innerHTML=`<section class="hero">
    <div class="leathers" aria-hidden="true"><div class="sw sw4"></div><div class="sw sw3"></div><div class="sw sw2"></div><div class="sw sw1"></div></div>
    <div class="container herocontent">
      <div class="eyebrow"><i></i>${t('MULTIMODAL LEATHER DATASET','LEATHERLIB  /  RESEARCH COLLECTION')}</div>
      <h1>${t('皮革多模态数据集','Multimodal leather<br>dataset')}</h1>
      <p>${t('探索 100 张皮革的表面纹理、三维形貌与触觉交互。','Explore surface texture, 3D geometry and tactile responses across 100 leather specimens.')}</p>
      <div class="herobuttons"><a class="btn paper" href="#library">${icon('grid',17)}${t('浏览样品库','Browse collection')}</a><a class="btn glass" href="#interactive">${icon('play',15)}${t('交互展示','Explore interactions')}</a></div>
      <dl class="stats">${[['100',t('皮革样品','Specimens')],['200',t('表面扫描','Scans')],['15',t('交互工况','Conditions')],['4,500',t('交互记录','Recordings')]].map(([n,v])=>`<div><dt>${n}</dt><dd>${v}</dd></div>`).join('')}</dl>
    </div>
  </section>
  <section class="container picks">
    <div class="sectionhead"><h2>${t('精选交互样品','Interactive specimens')}</h2><a class="textlink" href="#library">${t('查看全部 100 张','View all 100')} ${icon('arrow',17)}</a></div>
    <div class="grid featured">${picks.map(i=>card(catalog[i-1],true)).join('')}</div>
  </section>
  <section class="container intro">
    <div class="introimage">${portrait(catalog[9])}<div class="engrave">Leather_010</div></div>
    <div><div class="kicker">DATA &amp; METHODS</div><h2>${t('从表面纹理到接触响应','From surface grain to touch')}</h2>
      <p>${t('每张皮革包含 1 张表面照片、2 次三维扫描和 45 条交互记录。按压、滑动与扭转过程中，视触觉视频、六维力与力矩、五维位姿通过帧索引关联。','Each specimen pairs a surface photograph and two 3D scans with 45 interaction recordings. Frame indices link tactile video to six-axis force and torque, and five-dimensional pose.')}</p>
      <a class="textlink" href="#about">${t('查看采集方法与数据目录','Explore methods and files')} ${icon('arrow',17)}</a>
    </div>
  </section>`;
}
function card(s,star=false){
  return `<a class="card" href="#sample/${num(s.id)}/${star?'play':'overview'}">
    <div class="swatch">${portrait(s,false,star?'eager':'lazy')}
      ${star?`<span class="photoid">${key(s.id)}</span><span class="roundplay">${icon('play',14)}</span>`:special(s)?`<span class="hasplay">${icon('play',12)}${t('交互','Interactive')}</span>`:''}
    </div>
    <div class="cardbody">${star?'':label(s.id)}<h3>${nameOf(s)}</h3>
    <div class="summary"><span>${micro(s)}</span><i></i><span>${macro(s)}</span></div></div>
    <span class="hard"><b>${s.h.toFixed(1)}</b> Shore A</span>
  </a>`
}
function rowsFiltered(){
  let q=ui.q.trim().toLowerCase().replace(/\s+/g,'');
  return catalog.filter(s=>(!ui.only||special(s))&&['macro','micro','tier'].every(k=>ui[k]===''||s[k]===+ui[k])&&(!q||(q.match(/^\d{1,3}$/)?s.id===+q:[key(s.id),s.zh,s.en,micro(s),macro(s),tier(s),s.h].join(' ').toLowerCase().replace(/\s+/g,'').includes(q)))).sort((a,b)=>({asc:a.id-b.id,desc:b.id-a.id,soft:a.h-b.h,hard:b.h-a.h})[ui.sort]);
}
function showRows(){
  const matches=rowsFiltered();
  $('#found').textContent=t('共 '+matches.length+' 张',matches.length+' specimens');
  $('#results').className='grid '+ui.view;
  $('#results').innerHTML=matches.length?matches.map(s=>card(s)).join(''):`<div class="empty">${icon('search',26)}<h3>${t('没有匹配的样品','No matches')}</h3><button class="btn light" id="emptyReset">${t('清空筛选','Clear filters')}</button></div>`;
  if(!matches.length)$('#emptyReset').onclick=clear;
  $('#clear').disabled=!(ui.q||ui.macro||ui.micro||ui.tier||ui.only);
  $('#grid').classList.toggle('active',ui.view==='grid');$('#list').classList.toggle('active',ui.view==='list');
}
function clear(){Object.assign(ui,{q:'',micro:'',macro:'',tier:'',only:false,sort:'asc'});library()}
function library(){
  setTitle(t('样品库','Collection'));
  const opts=(k,fn,title,extra=[])=>dropdown(k,title,[['',title],...[0,1,2].map((i)=>[i,fn({[k]:i})+(extra[i]||'')])],ui[k]);
  main.innerHTML=`<section class="container library"><div class="heading"><div class="kicker">SPECIMEN COLLECTION</div><h1>${t('样品库','Collection')}<em>100</em></h1></div>
  <div class="filters"><label class="search">${icon('search')}<input id="query" type="search" aria-label="${t('搜索样品','Search specimens')}" placeholder="${t('搜索编号或中英文名称','Search ID or name')}"></label>
  ${opts('micro',micro,t('微观纹理','Microtexture'))}${opts('macro',macro,t('宏观起伏','Relief'))}${opts('tier',tier,t('硬度分档','Hardness'),['  < 80','  80–85','  > 85'])}
  <label class="check"><input id="only" type="checkbox" ${ui.only?'checked':''}>${t('仅交互样品','Interactive only')}</label>
  <button class="textlink" id="clear">${t('重置','Reset')}</button></div>
  <div class="resultline"><span id="found" aria-live="polite"></span><div>${dropdown('sort',t('排序','Sort'),[['asc',t('编号升序','ID ascending')],['desc',t('编号降序','ID descending')],['soft',t('硬度从低到高','Hardness ascending')],['hard',t('硬度从高到低','Hardness descending')]],ui.sort)}<i></i>${ib('grid','grid',t('网格','Grid'))}${ib('list','list',t('列表','List'))}</div></div>
  <div id="results"></div></section>`;
  $('#query').value=ui.q;
  $('#query').oninput=e=>{ui.q=e.target.value;showRows()};
  ['micro','macro','tier','sort','only'].forEach(k=>$('#'+k).onchange=e=>{ui[k]=k==='only'?e.target.checked:e.target.value;showRows()});
  ['grid','list'].forEach(k=>$('#'+k).onclick=()=>{ui.view=k;showRows()});
  $('#clear').onclick=clear;showRows();
}


function popup(body,title,finish=()=>{}){
  if(dialog.open)dialog.close();releaseDialog();
  dialog.innerHTML=`<div class="dialogbar"><b>${title}</b>${ib('x','closeDialog',t('关闭','Close'))}</div>${body}`;
  dialog.setAttribute('aria-label',title);
  $('#closeDialog').onclick=()=>dialog.close();
  dialog.onclick=e=>{if(e.target===dialog)dialog.close()};
  releaseDialog=finish;dialog.showModal();
}
dialog.onclose=()=>{if(!dialog.open){releaseDialog();releaseDialog=()=>{};dialog.innerHTML=''}};
function enlarge(s){
  popup(`<div id="magnify">${portrait(s,true,'eager')}</div><div class="ztools">${ib('minus','zout',t('缩小','Zoom out'))}<output></output>${ib('plus','zin',t('放大','Zoom in'))}${ib('reset','zreset',t('复位','Reset'))}</div>`,key(s.id)+' · '+nameOf(s));
  const area=$('#magnify');let scale=1,x=0,y=0,drag;
  function adjust(z){scale=Math.max(1,Math.min(6,z));let clamp=(v,m)=>Math.min(m,Math.max(-m,v));
    x=clamp(x,area.clientWidth*(scale-1)/2);y=clamp(y,area.clientHeight*(scale-1)/2);
    $('#magnify img').style.transform=`translate(${x}px,${y}px) scale(${scale})`;
    $('.ztools output').textContent=Math.round(scale*100)+'%';
  }
  $('#zin').onclick=()=>adjust(scale+.5);$('#zout').onclick=()=>adjust(scale-.5);$('#zreset').onclick=()=>adjust(1);
  area.onwheel=e=>{e.preventDefault();adjust(scale*Math.exp(-.0016*e.deltaY))};
  area.ondblclick=()=>adjust(scale===1?2.5:1);
  area.onpointerdown=e=>{drag=[e.clientX-x,e.clientY-y];area.setPointerCapture(e.pointerId)};
  area.onpointermove=e=>{if(drag){x=e.clientX-drag[0];y=e.clientY-drag[1];adjust(scale)}};
  area.onpointerup=area.onpointercancel=()=>drag=null;adjust(1);
}
function overview(s){
  $('#pane').innerHTML=`<div class="profile">
    <button id="fullphoto" title="${t('放大表面照片','Enlarge photograph')}">${portrait(s,true,'eager')}<span>${icon('zoom',20)}</span></button>
    <div class="profiledata"><div class="kicker">SHORE A</div><div class="bigval">${s.h.toFixed(1)}<small>${tier(s)}</small></div>
      <dl>${[[t('微观纹理','Microtexture'),micro(s)],[t('宏观起伏','Relief'),macro(s)],[t('样品编号','Specimen'),key(s.id)],[t('数据包','Archive'),key(s.id)+'.zip']].map(([k,v])=>`<div><dt>${k}</dt><dd>${v}</dd></div>`).join('')}</dl>
      <h3>${t('7 次硬度读数','Seven Shore A readings')}</h3>
      <div class="readings">${s.shore.map((v,i)=>`<div><span>0${i+1}</span><b>${v.toFixed(1)}</b></div>`).join('')}</div>
      <p class="note">${t('各去掉一次最高值和最低值，取其余五次的均值。硬度分档仅作为柔软度的代理。','Mean of the five remaining values after removing one minimum and one maximum. Hardness is a proxy for softness.')}</p>
    </div></div>
    <div class="samplehint"><span>${special(s)?t('该样品提供两次扫描和三种交互回放。','Two scans and three interactive replays are available.'):t('该样品展示实拍照片和材料属性。可在交互展示中体验五张代表样品。','This entry includes a photograph and material properties. Explore the five interactive specimens for scans and replays.')}</span>
    <button class="textlink comparelink" id="compare">${icon('layers',17)}${t('对比样品','Compare')}</button><a class="textlink" href="${special(s)?'#sample/'+num(s.id)+'/scan':'#interactive'}">${special(s)?t('查看三维形貌','View 3D surface'):t('查看交互样品','Explore interactions')} ${icon('arrow')}</a></div>`;
  $('#fullphoto').onclick=()=>enlarge(s);$('#compare').onclick=()=>compare(s)
}
function details(s,pane,direct){
  const pool=direct?picks.map(i=>catalog[i-1]):(ui.from==='library'&&rowsFiltered().includes(s)?rowsFiltered():catalog);
  const id=pool.indexOf(s),tabs=[['overview','photo',t('样品概览','Overview')],['scan','cube',t('三维形貌','3D surface')],['play','pulse',t('交互回放','Replay')]];
  if(!special(s))pane='overview';
  ui.sample=s.id;
  setTitle(nameOf(s)+' · '+key(s.id));
  main.innerHTML=`<section class="container details">
    <div class="breadcrumbs"><a href="${direct?'#home':'#library'}">${icon('back',16)} ${direct?t('首页','Home'):t('返回样品库','Collection')}</a>
    <div class="pager">${direct?dropdown('switchSample',t('切换交互样品','Choose specimen'),pool.map(u=>[u.id,num(u.id)+' · '+nameOf(u)]),s.id):''}
    <span>${id+1} / ${pool.length}</span>${ib('l','prevSample',t('上一张','Previous specimen'))}${ib('r','nextSample',t('下一张','Next specimen'))}</div></div>
    <div class="sampletitle"><div class="samplehead">${portrait(s,false,'eager')}<div>${label(s.id)}<h1>${nameOf(s)}</h1></div></div>
    <div class="attributes"><span>${micro(s)}</span><i></i><span>${macro(s)}</span><i></i><span>${s.h.toFixed(1)} Shore A</span></div></div>
    <div class="tabs">${tabs.filter(([k])=>special(s)||k==='overview').map(([k,ic,title])=>`<a href="#sample/${num(s.id)}/${k}" class="${k===pane?'chosen':''}">${icon(ic,17)}${title}</a>`).join('')}
      <a class="small-link" href="#about">${t('数据说明','Methods')} ${icon('out',13)}</a></div>
    <div id="pane"></div>
    </section>`;
  const go=u=>{location.hash='sample/'+num(u.id)+'/'+(special(u)?pane:'overview')};
  $('#prevSample').onclick=()=>go(pool[(id+pool.length-1)%pool.length]);$('#nextSample').onclick=()=>go(pool[(id+1)%pool.length]);
  if($('#switchSample'))$('#switchSample').onchange=e=>go(catalog[e.target.value-1]);
  if(pool.length===1){$('#prevSample').disabled=$('#nextSample').disabled=true}
  if(pane==='scan')surface(s);else if(pane==='play')playback(s);else overview(s);
}
function about(){
  setTitle(t('数据与方法','Data & methods'));
  const docs=[['specimens.csv',t('100 张样品与原始硬度读数','100 specimens and Shore A readings')],['conditions.json',t('15 组工况及目标参数','Protocols and nominal settings')],['trials.csv',t('4,500 条交互记录索引','Index of 4,500 recordings')],['FORMAT.md',t('数据结构与字段说明（英文）','File format and field definitions')]];
  const overviewData=[
    [t('表面照片与三维扫描','Photographs and 3D scans'),t('每张样品配有 1 张 RGB 实拍和 2 次独立表面扫描。三维视图从每次扫描的有效测点分区抽样。相对高度按约 0.16 mm 网格求均值，再减去 3 mm 高斯平滑背景，缺测位置保留为空。照片、点云与触觉图像没有空间配准。','Each specimen includes one RGB photograph and two independent surface scans. Points are sampled by spatial bin. Relative height uses approximately 0.16 mm cells, subtracting a Gaussian baseline with σ = 3 mm. Missing cells are left empty. The three modalities have no shared spatial registration.')],
    [t('纹理与硬度','Texture and hardness'),t('微观纹理与宏观起伏分别标注。每张皮革测量 7 次 Shore A 硬度，剔除一个最高值和一个最低值后取均值 H。H < 80 为较软，80 ≤ H ≤ 85 为中等，H > 85 为较硬。这里的分档基于仪器硬度，未测量人体感知的柔软度。','Microtexture and macro relief are independent annotations. The Shore A mean H excludes one minimum and one maximum of seven readings. The hardness bands are soft (H < 80), medium (80 ≤ H ≤ 85) and hard (H > 85). These are instrumental proxies for softness. Human perceptual softness was not measured here.')],
    [t('逐帧关联','Frame-level mapping'),t('每种工况含 3 次选用记录，编号表示选用槽位。网页只播放时间有效的连续帧，按原始帧号合并三路画面，以均匀帧率编码。横轴和读数使用采集时间映射。六维力与力矩取世界坐标系逐帧窗口均值，保留正负号。位姿取该帧的插值结果。软件时间对应关系未经硬件同步精度标定。','Each protocol has three selected trials. Repeat indices mark selection slots. Three views are combined by source frame and encoded at a uniform cadence using only time-supported frames. Charts use the recorded time mapping, signed world-frame wrench means over each frame window, and interpolated poses. Physical synchronization accuracy has not been calibrated.')],
    [t('形变图如何读','Reading the deformation maps'),t('λmax 和 λmin 是相对固定参考帧的逆光流梯度对称部分的两个特征值，单位为 px/px。两图共用色标，反映图像形变趋势。参考帧未独立验证为无接触状态，图像形变未经真实应变标定。','λmax and λmin are the two eigenvalues of the symmetric part of the inverse optical-flow gradient relative to a fixed reference. Both use the same scale in px/px. These maps represent optical deformation. The reference was not independently confirmed as contact-free and the maps are not calibrated physical strain.')],
    [t('五张样品怎样选出','Selection of five examples'),t('从源视频可核对、两次扫描覆盖充分的材料中，选择 063、078、084、090 和 100，覆盖三类微观纹理、三类宏观起伏及三档硬度。每张展示 P02、S03、T02 各一个重复。五张只用于展示差异，不能代表各类在全库的比例。','Specimens 063, 078, 084, 090 and 100 span the three categories of microtexture, relief and hardness. Each has verified source videos and two well-supported scans. One trial is shown for each of P02, S03 and T02. The selection illustrates diversity, without estimating population frequencies.')]
  ];
  main.innerHTML=`<section class="container about"><div class="heading"><div class="kicker">LEATHERLIB &nbsp; / &nbsp; DATA</div><h1>${t('数据与方法','Data & methods')}</h1>
    <p>${t('100 张皮革，15 个工况，每个工况 3 次重复，共 4,500 条交互记录。','100 specimens, 15 conditions and three repeats per condition yield 4,500 interaction recordings.')}</p></div>
    <div class="aboutcols"><div class="articles">
    ${overviewData.map(([title,body])=>`<article><h2>${title}</h2><p>${body}</p></article>`).join('')}
    <article><h2>${t('15 个工况','15 conditions')}</h2><div class="protocols">${Object.entries(protocol).map(([k,v])=>`<div><b>${k}</b><span>${v.steps.map(describeStep).join(' · ')}</span></div>`).join('')}</div></article></div>
    <aside><div class="download"><h2>${t('下载数据目录','Catalog downloads')}</h2>${docs.map(([file,desc])=>`<a href="assets/catalog/${file}" download><div><b>${file}</b><small>${desc}</small></div>${icon('download')}</a>`).join('')}</div>
    <h3>${t('完整数据与代码','Data and code')}</h3>
    <p>${t('可在 Science Data Bank 检索 LeatherLib。完整数据按样品分包，目录包名为 LeatherLib_catalog.zip。','Search Science Data Bank for LeatherLib. Use LeatherLib_catalog.zip with the individual specimen archives.')}</p>
    <div class="resources">${linkOut('https://www.scidb.cn/','ScienceDB') }${linkOut(github,'GitHub')}</div>
    <h3>${t('许可与引用','License and citation')}</h3><p>${t('数据与说明使用 CC BY 4.0。首页横幅采用调色拼贴设计，样品库展示原照片的缩小版。引用时请采用 ScienceDB 对应版本的作者、年份和 DOI。本站提供缩放照片、扫描预览、合成回放与帧级曲线。','Data and documentation are licensed under CC BY 4.0. The banner is a tinted composition. Catalog photos are resized from the originals. Cite the authors, year and DOI of the relevant ScienceDB version. This site provides resized photographs, scan previews, composite replays and frame-level curves.')}</p>
    <a class="textlink" href="assets/catalog/LICENSE.txt" target="_blank">${t('查看数据许可','Read data license')} ${icon('out',14)}</a>
    </aside></div></section>`
}
function describeStep(v){
  const force=v.target_normal_force_n+' N';
  if(v.action==='normal_indentation')return t('按压','Press')+' '+force+' · '+v.action_duration_ms/1000+' s';
  if(v.action==='torsional_shear')return t('扭转','Twist')+' '+force+' · '+v.target_angular_velocity_deg_s+'°/s · '+v.rotation_amplitude_deg+'°';
  return (v.direction==='transverse'?t('横向','Transverse '):t('纵向','Longitudinal '))+(v.reciprocating?t('往复','reciprocal '):'')+t('滑动','slide')+' '+force+' · '+v.target_velocity_mm_s+' mm/s · '+v.target_travel_mm+' mm'
}
function render(translate=false){
  const old=route;let [page,n,pane,action]=location.hash.slice(1).split('/');
  const y=scrollY;
  if(old==='library')ui.scroll=y;
  if(dialog.open)dialog.close();
  if(page==='interactive'){ui.from='home';n=num(ui.sample&&picks.includes(ui.sample)?ui.sample:picks[0]);pane='play';page='sample';history.replaceState(null,'','#sample/'+n+'/play')}
  if(page==='sample'&&pane==='play'&&['P02','S03','T02'].includes(action))ui.action=action;
  if(page==='sample'&&(!catalog[+n-1]||!['overview','play','scan'].includes(pane)))page='library';
  if(!['sample','library','about','home'].includes(page))page='home';
  if(page!=='sample')ui.from=page;
  if(page==='sample'&&!picks.includes(+n))ui.from='library';
  const direct=ui.from!=='library'&&page==='sample';
  cleanPane();epoch++;route=page;
  document.documentElement.lang=en?'en':'zh-CN';
  topbar(page==='sample'?(direct?'interactive':'library'):page);
  if(page==='home')home();if(page==='library')library();if(page==='about')about();
  if(page==='sample')details(catalog[+n-1],pane,direct);
  window.scrollTo(0,translate?y:page==='library'&&old==='sample'?ui.scroll:0);
}
history.scrollRestoration='manual';
header.addEventListener('click',e=>{if(e.target.closest('a'))header.classList.remove('expanded')});
window.addEventListener('hashchange',()=>render());
render();


function compare(s){
 const second=catalog[picks.find(i=>i!==s.id)-1];
 const field=(u,id)=>`<div class="comparison"><div>${dropdown('pick'+id,t('选择样品','Choose a specimen'),catalog.map(v=>[v.id,num(v.id)+' · '+nameOf(v)]),u.id)}</div><article id="target${id}"></article></div>`;
 popup(`<div class="pair">${field(s,0)}${field(second,1)}</div><div class="pairmsg"></div>`,t('样品对比','Compare specimens'));
 function refresh(){
   const selected=[0,1].map(i=>catalog[+$('#pick'+i).value-1]);
   selected.forEach((u,i)=>{
     $('#target'+i).innerHTML=`${portrait(u,true,'eager')}<div>${label(u.id)}<h3>${nameOf(u)}</h3><b>${u.h.toFixed(1)} Shore A</b> · ${tier(u)}
     <p>${micro(u)} · ${macro(u)}</p>
     <a class="textlink" href="#sample/${num(u.id)}/${special(u)?'play':'overview'}">${special(u)?t('交互回放','Replay'):t('样品详情','Overview')} ${icon('arrow',15)}</a></div>`
   });
   $('.pairmsg').textContent=selected[0]===selected[1]?t('已选中同一张样品。','Both selections are the same specimen.'):t('硬度均值相差 ','Difference in trimmed means · ')+Math.abs(selected[0].h-selected[1].h).toFixed(1)+' Shore A';
   $$('.pair .textlink').forEach(a=>a.onclick=()=>dialog.close());
 }
 $('#pick0').onchange=$('#pick1').onchange=refresh;refresh()
}

