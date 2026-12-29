'use strict';
function playback(s){
  const keys=['P02','S03','T02'];
  const names=t(['按压','滑动','扭转'],['Press','Slide','Twist']);
  const pane=$('#pane'),k=ui.action;
  pane.innerHTML=`<div class="tools"><div class="switch trichoice">${keys.map((code,i)=>`<button data-cond="${code}" aria-pressed="${k===code}">${names[i]} <b>${code}</b></button>`).join('')}</div>
  <div class="target"><span>${t('目标','Target')} · ${describeStep(protocol[k].steps[0])}</span><b id="repeat"></b></div></div>
  <div id="replay"><div class="load">${t('正在加载回放','Loading replay')}</div></div>`;
  $$('.trichoice button').forEach(b=>b.onclick=()=>{if(ui.action===b.dataset.cond)return;ui.action=b.dataset.cond;history.replaceState(null,'','#sample/'+num(s.id)+'/play/'+ui.action);cleanPane();epoch++;playback(s)});
  const token=epoch,tag=num(s.id)+'-'+k;
  const panel=$('#replay');
  fetchAsset(tag,'trials').then(d=>{
    if(token!==epoch)return;
    drawReplay(panel,s,k,tag,d);
  }).catch(e=>{if(token===epoch)panel.innerHTML=`<p class="note">${t('未能读取记录，请确认样品数据目录完整。','The recording could not be loaded. Check the data folder.')}</p>`;console.error(e)});
}
function drawReplay(panel,s,k,tag,d){
 const values=unpack(d.values,Float32Array),last=d.n-1,step=d.duration/last;
 const cols=t(['视触觉图像','最大形变','最小形变'],['Visuotactile image','Maximum eigenvalue','Minimum eigenvalue']);
 const sym=['RGB','λmax','λmin'];
 const cuts=[[0,0,896,504],[0,504,448,360],[448,504,448,360]];
 const axes=[null,['Fx','N'],['Fy','N'],['Fz','N'],['Mx','N·m'],['My','N·m'],['Mz','N·m'],['X','mm'],['Y','mm'],['Z','mm'],['Yaw','°'],['Pitch','°']];
 const titles=t(['力与力矩','位姿'],['Force & torque','Pose']);
 const axis=[3,k==='P02'?9:k==='S03'?7:10];
 const mark=t('采集帧','Frame');
 const get=(i,a=0)=>values[i*12+a];
 const ts=i=>get(i).toFixed(2);
 $('#repeat').textContent='r0'+d.repeat;
 panel.innerHTML=`<div class="movies" aria-busy="true">${cuts.map(([x,y,w,h],i)=>`<figure><figcaption><span>${cols[i]}${i?' · '+sym[i]:''}</span>${ib('expand','expand'+i,t('放大','Expand')+' '+cols[i])}</figcaption><button class="frame" data-view="${i}" aria-label="${t('放大','Expand')+' '+cols[i]}"><canvas width="${w}" height="${h}"></canvas></button></figure>`).join('')}</div>
 <video id="stream" preload="auto" muted playsinline disablepictureinpicture></video><div id="problem" role="status" hidden></div>
 <div class="transport">
 <div class="buttons">${ib('reset','rewind',t('回到开头','Return to start'))}${ib('prev','stepBack',t('上一帧','Previous frame'))}${ib('play','toggle',t('播放','Play'))}${ib('next','stepFwd',t('下一帧','Next frame'))}</div>
 <div class="watch"><output id="elapsed">0.00</output> / ${ts(last)} s</div>
 <input id="scrub" type="range" min="0" max="${last}" value="0" step="1" aria-label="${t('选择回放帧','Seek frame')}">
 <div class="framecount"><span>${mark}</span> <output id="sampleFrame">${d.origin}</output></div>
 ${dropdown('speed',t('播放速度','Speed'),[.25,.5,1,1.5,2].map(j=>[j,j+'×']),ui.speed)}
 </div>
 <div class="signals">${[0,1].map(j=>`<section class="chart"><div class="charttitle"><span>${titles[j]}</span>
 ${dropdown('axis'+j,titles[j],(j?[7,8,9,10,11]:[1,2,3,4,5,6]).map(a=>[a,axes[a][0]]),axis[j])}<output></output></div>
 <div class="plot"><canvas aria-label="${titles[j]}"></canvas><div class="marker"><i></i></div></div></section>`).join('')}</div>
 <div class="moviefoot"><button id="cue">${icon('pulse',17)} ${t('定位加载段','Jump to load')} · ${ts(d.cue)} s</button><span>${t('点击曲线定位，方向键逐帧查看。','Click a trace to seek. Arrow keys step by frame.')}</span><button id="limits">${t('查看回放说明','Replay notes')} ${icon('plus',15)}</button></div>
 <div id="explain" hidden>${t('本次显示','Showing')} ${d.n.toLocaleString('en-US')} / ${d.total.toLocaleString('en-US')} ${t('帧。采集帧从 0 编号，仅回放时间有效部分。力与力矩采用世界坐标系窗口均值，位姿为帧时刻的插值。λ 为逆光流梯度对称部分的特征值，反映图像形变。初始位置为首次加载后的一帧，可回到开头查看完整过程。参考帧','frames. Source indexing starts at zero. Only supported frames play. Wrench values are world-frame window means. Pose is interpolated. λ values are eigenvalues of the symmetric inverse flow gradient. The replay opens under load. Rewind to see the approach. Reference frame')} ${d.ref} · ${t('色标','Scale')} ±${d.lim.toFixed(4)} px/px. ${t('该指标未经物理应变标定。','Optical values have not been calibrated as physical strain.')}</div>`;
 const movieGroup=$('.movies'),video=$('#stream'),scrub=$('#scrub'),toggle=$('#toggle'),time=$('#elapsed'),frame=$('#sampleFrame');
 const surfaces=$$('.frame canvas').map(c=>c.getContext('2d',{alpha:false}));
 const plots=$$('.plot').map(div=>({div,c:div.querySelector('canvas'),bar:div.querySelector('.marker'),out:div.parentElement.querySelector('output')}));
 let dead=false,idx=0,prev=-1,waiting=-1,zoom=null,vidTicket,raf;
 const tRatio=i=>get(i)/get(last);
 const getIndex=sec=>Math.max(0,Math.min(last,Math.round(sec/step)));
 const mediaIndex=()=>Math.min(last,Math.max(0,Math.floor(video.currentTime/step+.002)));
 function renderPanels(i){
    if(dead||video.readyState<2)return;
    for(let j=0;j<3;j++)blit(surfaces[j],j);
    if(movieGroup.getAttribute('aria-busy')==='true')movieGroup.setAttribute('aria-busy','false');
    if(zoom)blit(zoom.ctx,zoom.j);
    update(i);
 }
 function blit(ctx,j){const [x,y,w,h]=cuts[j];ctx.drawImage(video,x,y,w,h,0,0,w,h)}
 function update(i){
    idx=i;
    time.value=ts(i);frame.value=String(i+d.origin);
    scrub.value=i;
    scrub.setAttribute('aria-valuetext',ts(i)+' s');
    scrub.style.setProperty('--pos',i*100/last+'%');
    plots.forEach((p,j)=>{
      if(!p.scale)return;
      const a=axis[j],v=get(i,a);
      p.out.textContent=v.toFixed(a>=4&&a<=6?4:2)+' '+axes[a][1];
      p.bar.style.transform='translateX('+p.scale.x(i)+'px)';
      p.bar.firstElementChild.style.top=(p.scale.y(v)-p.scale.top)+'px'
    });
    $('#stepBack').disabled=i===0;$('#stepFwd').disabled=i===last;
    if(zoom){$('#dialogTime').value=ts(i)+' s';$('#dialogSeek').value=i;$('#dialogSeek').style.setProperty('--pos',i*100/last+'%')}
 }
 function plot(j){
    const P=plots[j],c=P.c,w=P.div.clientWidth,h=P.div.clientHeight;
    if(!w||!h)return;
    const r=Math.min(window.devicePixelRatio||1,2);
    c.width=Math.round(w*r);c.height=Math.round(h*r);
    const ctx=c.getContext('2d');ctx.scale(r,r);
    const a=axis[j];let min=Infinity,max=-Infinity;
    for(let i=0;i<=last;i++){const v=get(i,a);min=Math.min(min,v);max=Math.max(max,v)}
    const extra=Math.max((max-min)*.07,1e-4);min-=extra;max+=extra;
    const precision=Math.min(5,Math.max(0,Math.ceil(-Math.log10((max-min)/5))+1));
    const fmt=y=>y.toFixed(precision);
    ctx.font='12px '+getComputedStyle(document.body).getPropertyValue('--mono');
    const x0=Math.ceil(Math.max(ctx.measureText(fmt(min)).width,ctx.measureText(fmt(max)).width))+11,x1=w-19,top=10,bottom=h-25;
    const x=i=>x0+(x1-x0)*tRatio(i),y=v=>top+(max-v)*(bottom-top)/(max-min);
    P.bar.style.top=top+'px';P.bar.style.height=(bottom-top)+'px';
    P.scale={x,y,top,x0,x1};
    ctx.textBaseline='middle';ctx.textAlign='right';ctx.fillStyle='#78756f';ctx.lineWidth=1;
    for(let g=0;g<4;g++){
      const v=min+(max-min)*g/3;
      ctx.strokeStyle='#eae7e2';ctx.beginPath();ctx.moveTo(x0,y(v));ctx.lineTo(x1,y(v));ctx.stroke();
      ctx.fillText(fmt(v),x0-8,y(v));
    }
    ctx.textAlign='center';
    let inc= Math.ceil(d.duration/(w>430?6:4)/5)*5;
    for(let s=0;s<d.duration-.35;s+=inc)ctx.fillText(s+' s',x0+s/d.duration*(x1-x0),bottom+15);
    ctx.save();ctx.beginPath();ctx.rect(x0,top,x1-x0,bottom-top);ctx.clip();
    ctx.beginPath();
    for(let i=0;i<=last;i++){if(i===0)ctx.moveTo(x(i),y(get(i,a)));else ctx.lineTo(x(i),y(get(i,a)))}
    const color=j?'#26767c':'#b65830';ctx.lineWidth=1.28;ctx.strokeStyle=color;ctx.lineJoin='round';ctx.stroke();
    ctx.lineTo(x1,bottom);ctx.lineTo(x0,bottom);ctx.closePath();let grad=ctx.createLinearGradient(0,top,0,bottom);grad.addColorStop(0,color+'25');grad.addColorStop(1,color+'04');ctx.fillStyle=grad;ctx.fill();ctx.restore();
    update(idx)
 }
 const rs=new ResizeObserver(()=>{if(!dead){plot(0);plot(1)}});
 plots.forEach((p,j)=>{
   rs.observe(p.div);$('#axis'+j).onchange=e=>{axis[j]=+e.target.value;plot(j)};
   function choose(e){
     if(!p.scale)return;
     const {x0,x1}=p.scale,r=(e.clientX-p.div.getBoundingClientRect().left-x0)/(x1-x0);
     let lo=0,hi=last;
     while(lo<hi){let m=(lo+hi)>>1;if(tRatio(m)<r)lo=m+1;else hi=m}
     if(lo>0&&r-tRatio(lo-1)<tRatio(lo)-r)lo--;
     seek(lo);
   }
   p.div.onpointerdown=e=>{p.div.setPointerCapture(e.pointerId);choose(e)};
   p.div.onpointermove=e=>{if(p.div.hasPointerCapture(e.pointerId))choose(e)}
 });
 const switcher=()=>{
   const l=video.paused?t('播放','Play'):t('暂停','Pause');
   [toggle,$('#dialogPlay')].filter(Boolean).forEach(b=>{b.innerHTML=icon(video.paused?'play':'pause',18);b.title=l;b.setAttribute('aria-label',l)})
 };
 function seek(v){
   video.pause();const n=Math.min(last,Math.max(0,v));waiting=n;
   update(n);video.currentTime=(n+.18)*step;
 }
 function play(){
   if(!video.paused){video.pause();return}
   if(video.ended||idx===last)seek(0);waiting=-1;
   video.play().catch(err=>{if(!dead&&err.name!=='AbortError')failure()});
 }
 function failure(){
   if(dead)return;
   movieGroup.setAttribute('aria-busy','false');$('#problem').hidden=false;
   $('#problem').textContent=t('此浏览器未能播放视频。请在 Chrome 或 Edge 中打开页面，并保留完整的 assets 目录。','Video unavailable. Open the page in Chrome or Edge with its full assets folder.')
 }
 video.addEventListener('error',failure);
 video.onloadedmetadata=()=>{if(!dead&&idx===0&&video.paused)seek(d.cue)};
 video.onloadeddata=()=>{if(waiting<0)renderPanels(mediaIndex())};
 video.onseeked=()=>{if(video.seeking||dead)return;const n=mediaIndex();if(waiting<0||n===waiting){waiting=-1;renderPanels(n)}};
 video.onplay=switcher;video.onpause=switcher;video.onended=()=>{renderPanels(last);switcher()};
 function tick(_,info){
   if(dead)return;
   if(!video.seeking&&waiting<0&&video.readyState>=2){
     const i=info?getIndex(info.mediaTime):mediaIndex();
     if(prev!==i||info){renderPanels(i);prev=i}
   }
   if(video.requestVideoFrameCallback)vidTicket=video.requestVideoFrameCallback(tick);
   else raf=requestAnimationFrame(tick)
 }
 function keypress(e){
   if(e.ctrlKey||e.altKey||e.metaKey||e.target.matches('select,textarea,input:not([type=range])'))return;
   if(e.code==='Space'&&!e.target.matches('button')){e.preventDefault();play()}
   if(['ArrowLeft','ArrowRight'].includes(e.code)){e.preventDefault();seek(idx+(e.code==='ArrowLeft'?-1:1))}
 }
 document.addEventListener('keydown',keypress);
 toggle.onclick=play;$('#rewind').onclick=()=>seek(0);$('#cue').onclick=()=>seek(d.cue);$('#stepBack').onclick=()=>seek(idx-1);$('#stepFwd').onclick=()=>seek(idx+1);
 scrub.oninput=()=>seek(+scrub.value);$('#speed').onchange=e=>video.playbackRate=ui.speed=+e.target.value;
 $('#limits').onclick=()=>{$('#explain').hidden=!$('#explain').hidden;$('#limits svg').outerHTML=icon($('#explain').hidden?'plus':'minus',15)};
 function popupView(j){
   let [,,w,h]=cuts[j];
   popup(`<canvas id="focusVideo" width="${w}" height="${h}"></canvas><div class="miniTransport">${ib('play','dialogPlay',t('播放','Play'))}<input type="range" min="0" max="${last}" id="dialogSeek" aria-label="${t('选择回放帧','Seek frame')}"><output id="dialogTime"></output></div>`,key(s.id)+' · '+cols[j],()=>zoom=null);
   zoom={j,ctx:$('#focusVideo').getContext('2d',{alpha:false})};if(video.readyState>=2)blit(zoom.ctx,j);
   $('#dialogPlay').onclick=play;$('#dialogSeek').oninput=e=>seek(+e.target.value);switcher();update(idx)
 }
 cuts.forEach((_,i)=>{$('#expand'+i).onclick=$('.frame[data-view="'+i+'"]').onclick=()=>popupView(i)});
 video.src='assets/trials/'+tag+'.mp4';video.defaultPlaybackRate=video.playbackRate=ui.speed;
 update(0);tick();
 releasePane=()=>{
   dead=true;document.removeEventListener('keydown',keypress);rs.disconnect();
   if(vidTicket!==undefined)video.cancelVideoFrameCallback(vidTicket);cancelAnimationFrame(raf);
   video.pause();video.removeAttribute('src');video.load();
 }
}

