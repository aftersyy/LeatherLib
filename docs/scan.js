'use strict';
function surface(s){
 const pane=$('#pane'),token=epoch,tag=num(s.id)+'-s'+ui.scan;
 pane.innerHTML=`<div class="tools">
   <div class="switch modes">${['surf','map','raw'].map((v,i)=>`<button data-view="${v}" aria-pressed="${v===ui.mode}">${t(['三维表面','高度图','实测点云'],['3D surface','Height map','Point cloud'])[i]}</button>`).join('')}</div>
   <div class="switch scans">${[1,2].map(i=>`<button data-no="${i}" aria-pressed="${ui.scan===i}">${t('扫描','Scan')} 0${i}</button>`).join('')}</div></div>
   <div id="surface"><div class="load">${t('正在读取扫描数据','Loading scan')}</div></div>`;
 $$('.scans button').forEach(b=>b.onclick=()=>{if(+b.dataset.no===ui.scan)return;ui.scan=+b.dataset.no;cleanPane();epoch++;surface(s)});
 fetchAsset(tag,'scans').then(d=>{if(epoch===token)plotSurface($('#surface'),d)})
 .catch(e=>{if(epoch===token)$('#surface').textContent=t('扫描数据加载失败，请检查 assets/scans 目录。','Unable to load scan. Check the assets/scans folder.');console.error(e)});
}
function plotSurface(box,d){
 const size=d.w*d.h,z=unpack(d.height,Int16Array),raw=unpack(d.points,Float32Array);
 const W=d.y[1]-d.y[0],H=d.x[1]-d.x[0],missing=-32768,limit=240;
 let low=Infinity,high=-Infinity;
 for(let i=2;i<raw.length;i+=3){low=Math.min(low,raw[i]);high=Math.max(high,raw[i])}
 const mid=(low+high)/2;
 box.innerHTML=`<div class="viewstage">
  <canvas id="cloud" tabindex="0" aria-label="${t('三维扫描，可拖动旋转和缩放','3D scan, drag to orbit, scroll to zoom')}"></canvas>
  <div class="scanops">${ib('minus','away',t('缩小','Zoom out'))}${ib('plus','closer',t('放大','Zoom in'))}${ib('reset','resetCamera',t('复位','Reset view'))}${ib('expand','growScan',t('展开','Expand'))}</div>
  <div class="scaninfo"></div><div class="scale"></div></div>
  <div class="controller"><div id="controlhint"></div><label id="stretch">${t('Z 轴倍率','Z scale')}<input type="range" min="1" max="50" step="1" value="18" id="zrange"><output>18×</output></label></div>
  <p class="note" id="scanexplain"></p>`;
 let canvas=$('#cloud'),queued,dead=false,centerX=0,centerY=0,pitch,yaw,zoom,stretch,model,renderer;
 const stage=$('.viewstage'),zrange=$('#zrange');
 function rgb(v,out,k,shade=1){
   const q=Math.min(1,Math.max(-1,v)),r=Math.pow(Math.abs(q),.8);
   const a=q<0?[21,91,105]:[177,75,35],b=[236,217,187];
   for(let j=0;j<3;j++)out[k+j]=Math.min(1,(b[j]+(a[j]-b[j])*r)*shade/255)
 }
 function geometry(mode){
   const point=mode==='raw',map=mode==='map';
   const N=point?raw.length/3:size,buf=new Float32Array(N*6);
   let ix=point?null:new Uint32Array(6*(d.h-1)*(d.w-1)),count=0;
   if(point){
     for(let n=0;n<N;n++){
       let k=6*n;buf[k]=raw[n*3+1]-(d.y[0]+d.y[1])/2;
       buf[k+1]=raw[n*3]-(d.x[0]+d.x[1])/2;buf[k+2]=raw[n*3+2]-mid;
       rgb(buf[k+2]/((high-low)/2||1),buf,k+3);
     }
   }else{
     for(let row=0;row<d.h;row++)for(let col=0;col<d.w;col++){
       const n=row*d.w+col,k=n*6,v=z[n];if(v===missing){buf[k+2]=NaN;continue}
       buf[k]=W*(row/(d.h-1)-.5);buf[k+1]=H*(col/(d.w-1)-.5);buf[k+2]=map?0:v*.001;
       let shade=1;
       if(!map){
         const dx=col>0&&z[n-1]!==missing?v-z[n-1]:0;
         const dy=row>0&&z[n-d.w]!==missing?v-z[n-d.w]:0;
         shade=.93+.27*Math.tanh((dx*.65-dy)/11);
       }
       rgb(v/limit,buf,k+3,shade);
       if(row===d.h-1||col===d.w-1)continue;
       let u=n+d.w;
       if(z[n+1]!==missing&&z[u]!==missing){ix[count++]=n;ix[count++]=n+1;ix[count++]=u}
       if(z[n+1]!==missing&&z[u+1]!==missing&&z[u]!==missing){ix[count++]=n+1;ix[count++]=u;ix[count++]=u+1}
     }
   }
   return {buf,ix:ix?ix.subarray(0,count):null,N,point}
 }
 function reset(){
   const flat=ui.mode==='map';
   centerX=centerY=0;pitch=flat?0:1.01;yaw=flat?0:-.31;zoom=1;stretch=ui.mode==='raw'?4:18;zrange.value=stretch;setZ();queue()
 }
 function setZ(){
   stretch=+zrange.value;
   $('#stretch output').value=stretch+'×';zrange.style.setProperty('--pos',((stretch-1)*100/49)+'%');queue();
 }
 function choose(){
   const points=ui.mode==='raw',map=ui.mode==='map';
   $$('.modes button').forEach(b=>b.setAttribute('aria-pressed',b.dataset.view===ui.mode));
   model=geometry(ui.mode);renderer.fill(model);reset();
   const amount=points?(raw.length/3).toLocaleString('en-US')+' '+t('个实测点','measured points'):(d.fraction*100).toFixed(2)+'% '+t('网格覆盖','grid coverage');
   $('.scaninfo').innerHTML=`<b>${W.toFixed(1)} × ${H.toFixed(1)} mm</b><span>${amount}</span>`;
   $('.scale').innerHTML=`<span>${points?low.toFixed(2):'−240'}</span><i></i><span>${points?high.toFixed(2)+' mm':'+240 μm'}</span>`;
   $('#controlhint').textContent=map?t('拖动平移 · 滚轮或双指缩放','Drag to pan · Scroll or pinch to zoom'):t('拖动旋转 · 滚轮或双指缩放 · Shift + 拖动平移','Drag to orbit · Scroll or pinch to zoom · Shift + drag to pan');
   $('#stretch').hidden=map;
   $('#scanexplain').textContent=points?t('每个分区选取一个实测 XYZ 点，颜色表示扫描仪原始高度。Z 轴倍率只影响显示。','One measured XYZ return per occupied bin. Color indicates original scanner height. The Z scale changes only the view.'):t('颜色表示相对于局部基面的高度。色标在 ±240 μm 处截断，未测到的网格保留为空。扫描起始端的部分相邻轮廓高度相近，边缘条带应谨慎解读。','Colors show height relative to the local baseline and saturate at ±240 μm. Unmeasured cells are left empty. Similar profiles at scan onset can form bands. Interpret this edge cautiously.');
 }
 function queue(){if(!queued&&!dead)queued=requestAnimationFrame(frame)}
 function frame(){
   queued=0;if(dead||!model)return;
   let w=canvas.clientWidth,h=canvas.clientHeight,r=Math.min(devicePixelRatio||1,2);
   if(!w||!h)return;
   if(canvas.width!==Math.round(w*r)||canvas.height!==Math.round(h*r)){canvas.width=Math.round(w*r);canvas.height=Math.round(h*r)}
   let unit=Math.min((w-28)/123,(h-65)/(ui.mode==='map'?H:64))*zoom;
   renderer.draw({yaw,pitch,unit:unit*r,cx:centerX*r,cy:centerY*r,z:stretch,pointSize:Math.max(2,Math.min(7,unit*.52))*r})
 }
 function start(){
   try{
     const gl=canvas.getContext('webgl',{alpha:true,antialias:true,preserveDrawingBuffer:true});
     if(gl&&gl.getExtension('OES_element_index_uint'))return engineGL(gl);
   }catch(e){console.warn('WebGL fallback',e.message)}
   canvas.replaceWith(canvas.cloneNode(false));canvas=$('#cloud');return engineCPU(canvas)
 }
 renderer=start();choose();
 $$('.modes button').forEach(b=>b.onclick=()=>{if(ui.mode===b.dataset.view)return;ui.mode=b.dataset.view;choose()});
 function scaleZoom(f){zoom=Math.max(.35,Math.min(8,zoom*f));queue()}
 const mouse=new Map();
 let distance=0;
 canvas.onpointerdown=e=>{mouse.set(e.pointerId,[e.clientX,e.clientY]);canvas.setPointerCapture(e.pointerId);distance=0};
 canvas.onpointermove=e=>{
   if(!mouse.has(e.pointerId))return;
   const [x,y]=mouse.get(e.pointerId);
   mouse.set(e.pointerId,[e.clientX,e.clientY]);
   if(mouse.size>1){
      const [a,b]=Array.from(mouse.values()),dist=Math.hypot(a[0]-b[0],a[1]-b[1]);
      if(distance&&dist)scaleZoom(dist/distance);distance=dist;return;
   }
   if(e.shiftKey||ui.mode==='map'){centerX+=e.clientX-x;centerY+=e.clientY-y}
   else{yaw+=(e.clientX-x)*.009;pitch=Math.min(1.55,Math.max(0,pitch+(e.clientY-y)*.008))}
   queue()
 };
 canvas.onpointerup=canvas.onpointercancel=canvas.onlostpointercapture=e=>mouse.delete(e.pointerId);
 canvas.onwheel=e=>{e.preventDefault();scaleZoom(Math.exp(-e.deltaY*.0015))};
 canvas.onkeydown=e=>{
   if(e.key==='+'||e.key==='=')scaleZoom(1.2);else if(e.key==='-')scaleZoom(.8);else if(e.key==='Home')reset();
   else if(e.key.startsWith('Arrow')&&ui.mode!=='map'){yaw+=e.key==='ArrowRight'?.1:e.key==='ArrowLeft'?-.1:0;pitch=Math.max(0,Math.min(1.55,pitch+(e.key==='ArrowDown'?.1:e.key==='ArrowUp'?-.1:0)));queue()}else return;
   e.preventDefault();
 };
 zrange.oninput=setZ;$('#closer').onclick=()=>scaleZoom(1.32);$('#away').onclick=()=>scaleZoom(1/1.32);
 $('#resetCamera').onclick=canvas.ondblclick=reset;
 const grow=()=>{let full=stage.classList.toggle('wide');document.body.classList.toggle('expandedScan',full);$('#growScan').innerHTML=icon(full?'x':'expand');$('#growScan').title=t(full?'退出':'展开',full?'Close':'Expand');queue()};
 $('#growScan').onclick=grow;
 const esc=e=>{if(e.key==='Escape'&&stage.classList.contains('wide'))grow()};
 document.addEventListener('keydown',esc);
 const observer=new ResizeObserver(queue);observer.observe(canvas);
 releasePane=()=>{dead=true;cancelAnimationFrame(queued);document.body.classList.remove('expandedScan');document.removeEventListener('keydown',esc);observer.disconnect();renderer.done()}
}
function engineGL(gl){
 const program=gl.createProgram();
 function part(kind,src){
  const s=gl.createShader(kind);gl.shaderSource(s,src);gl.compileShader(s);
  if(!gl.getShaderParameter(s,gl.COMPILE_STATUS))throw Error(gl.getShaderInfoLog(s));
  gl.attachShader(program,s);gl.deleteShader(s)
 }
 part(gl.VERTEX_SHADER,`
 attribute vec3 position;
 attribute vec3 tint;
 uniform vec4 rot;
 uniform vec4 box;
 uniform vec2 factor;
 varying vec3 color;
 void main(){
   float x = position.x * rot.x - position.y * rot.y;
   float y = position.x * rot.y + position.y * rot.x;
   float z = position.z*factor.x;
   gl_Position = vec4(vec2(x,y*rot.z+z*rot.w)*box.xy+box.zw,(y*rot.w-z*rot.z)*0.005,1.);
   gl_PointSize=factor.y;
   color=tint;
 }`);
 part(gl.FRAGMENT_SHADER,'precision mediump float; varying vec3 color; void main(){gl_FragColor=vec4(color,1.); }');
 gl.linkProgram(program);
 if(!gl.getProgramParameter(program,gl.LINK_STATUS))throw Error(gl.getProgramInfoLog(program));
 gl.useProgram(program);gl.enable(gl.DEPTH_TEST);gl.clearColor(0,0,0,0);
 const vb=gl.createBuffer(),ibuf=gl.createBuffer(),[rot,box,factor]=['rot','box','factor'].map(a=>gl.getUniformLocation(program,a));
 gl.bindBuffer(gl.ARRAY_BUFFER,vb);
 ['position','tint'].forEach((name,i)=>{const attr=gl.getAttribLocation(program,name);gl.enableVertexAttribArray(attr);gl.vertexAttribPointer(attr,3,gl.FLOAT,false,24,i*12)});
 gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,ibuf);let data;
 return {fill(g){data=g;gl.bufferData(gl.ARRAY_BUFFER,g.buf,gl.STATIC_DRAW);if(g.ix)gl.bufferData(gl.ELEMENT_ARRAY_BUFFER,g.ix,gl.STATIC_DRAW)},
 draw(m){
   const {width:w,height:h}=gl.canvas;
   gl.viewport(0,0,w,h);gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);
   gl.uniform4f(rot,Math.cos(m.yaw),Math.sin(m.yaw),Math.cos(m.pitch),Math.sin(m.pitch));
   gl.uniform4f(box,m.unit*2/w,m.unit*2/h,2*m.cx/w,-2*m.cy/h);
   gl.uniform2f(factor,m.z,m.pointSize);
   if(data.point)gl.drawArrays(gl.POINTS,0,data.N);else gl.drawElements(gl.TRIANGLES,data.ix.length,gl.UNSIGNED_INT,0)
 },done(){gl.deleteBuffer(vb);gl.deleteBuffer(ibuf);gl.deleteProgram(program);gl.getExtension('WEBGL_lose_context')?.loseContext()}}
}
function engineCPU(canvas){
 const ctx=canvas.getContext('2d');let data;
 return {fill(g){data=g},draw(m){
   const c=Math.cos(m.yaw),s=Math.sin(m.yaw),q=Math.cos(m.pitch),v=Math.sin(m.pitch);
   const buf=data.buf,w=canvas.width,h=canvas.height,o=ctx.createImageData(w,h),zBuf=new Float32Array(w*h);zBuf.fill(Infinity);
   const dots=Math.round(data.point?m.pointSize:Math.min(7,Math.max(2,.22*m.unit)));
   for(let n=0;n<buf.length;n+=6){
     if(!Number.isFinite(buf[n+2]))continue;
     let y=buf[n]*s+buf[n+1]*c,z=buf[n+2]*m.z;
     const tx=Math.floor((buf[n]*c-buf[n+1]*s)*m.unit+w/2+m.cx),ty=Math.floor(-(y*q+z*v)*m.unit+h/2+m.cy),depth=y*v-z*q;
     if(tx<0||ty<0||tx>=w||ty>=h)continue;
     for(let i=0;i<dots&&ty+i<h;i++)for(let j=0;j<dots&&tx+j<w;j++){const a=(ty+i)*w+tx+j;
       if(zBuf[a]<depth)continue;zBuf[a]=depth;
       o.data[4*a]=buf[n+3]*255;o.data[4*a+1]=buf[n+4]*255;o.data[4*a+2]=buf[n+5]*255;o.data[4*a+3]=255
     }
   }
   ctx.putImageData(o,0,0)
 },done(){}}
}

