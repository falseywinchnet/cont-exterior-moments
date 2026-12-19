/* Reproject saved positions with a per-pixel depth test. Only the two-pose layer trial interpolates a chord. */
(function(){
  const root=document.getElementById('cont-film');
  const el=k=>root.querySelector('#ct-'+k);
  const canvas=el('stage'),ctx=canvas.getContext('2d'),pick=el('case'),range=el('time'),play=el('run');
  const view=el('view'),hole=el('hole'),stack=el('stack'),detail=el('detail');
  const data=recordings;
  const defaults={
    return:[-.51,.46,12], impact:[.41,.334,44], closing:[-.44,.59,12],
    window:[.48,.31,15],stack:[-.24,.143,100],failure:[.12,.18,38]
  };
  const probe=document.createElement('canvas');
  probe.width=probe.height=1;
  const test=probe.getContext('2d',{willReadFrequently:true});
  const clip=(v,a,b)=>Math.max(a,Math.min(b,v));
  const blend=(a,b,t)=>a.map((u,k)=>u+(b[k]-u)*t);
  const css=c=>'rgb('+c.map(Math.round).join(',')+')';
  let mesh,scene,kind,index,yaw=0,tilt=0,cosY,sinY,cosT,sinT,cx,cy,gain;
  let theme,buf,depth,scale=1,running=false,start=0,at=0,request=0,pointer=null,fromStart=true;
  function palette(){
    theme=Array.from(root.querySelectorAll('.ct-swatches i'),i=>{
      test.fillStyle=getComputedStyle(i).color;
      test.fillRect(0,0,1,1);
      return [...test.getImageData(0,0,1,1).data].slice(0,3);
    });
  }
  function unpack(d){
    if(d.raw)return;
    const bin=Uint8Array.from(atob(d.p),c=>c.charCodeAt(0));
    const reader=new DataView(bin.buffer);
    d.raw=new Float64Array(bin.length/8);
    for(let i=0;i<d.raw.length;i++)d.raw[i]=reader.getFloat64(i*8,true);
    delete d.p;
    const map=new Map(), key=(a,b)=>Math.min(a,b)*d.n+Math.max(a,b);
    for(const [a,b,c]of d.f){
      for(const id of [key(a,b),key(b,c),key(c,a)])map.set(id,(map.get(id)||0)+1);
    }
    const edge=(a,b)=>map.get(key(a,b))===1;
    d.trim=d.f.map(([a,b,c])=>[edge(b,c),edge(c,a),edge(a,b)]);
  }
  function project(x,y,z){
    const back=sinY*x+cosY*y;
    return [cosY*x-sinY*y,sinT*back+cosT*z,sinT*z-cosT*back];
  }
  function coord(frame,i){
    const data=mesh.raw;
    if(scene==='stack'){
      const a=3*i,b=a+mesh.n*3,r=frame/100;
      return [data[a],data[a+1],20*((1-r)*data[a+2]+r*data[b+2])];
    }
    const a=(frame*mesh.n+i)*3;
    return [data[a],data[a+1],data[a+2]];
  }
  function closeUp(){return scene==='failure'&&detail.value==='detail'}
  function fit(){
    if(!mesh||!buf)return;
    cosY=Math.cos(yaw);sinY=Math.sin(yaw);cosT=Math.cos(tilt);sinT=Math.sin(tilt);
    const w=canvas.width,h=canvas.height;
    if(closeUp()){
      const center=project(0,-1.49,-.20);
      cx=center[0];cy=center[1];
      gain=Math.min(w/.43,h/.29);
      return;
    }
    let xl=Infinity,xh=-Infinity,yl=Infinity,yh=-Infinity;
    for(let frame=0;frame<=mesh.m;frame+=scene==='stack'?100:2){
      for(let i=0;i<mesh.n;i++){
        const p=project(...coord(frame,i));
        xl=Math.min(xl,p[0]);xh=Math.max(xh,p[0]);yl=Math.min(yl,p[1]);yh=Math.max(yh,p[1]);
      }
    }
    gain=.85*Math.min(w/Math.max(.01,xh-xl),h/Math.max(.01,yh-yl));
    cx=(xl+xh)*.5;cy=(yl+yh)*.5;
  }
  function setup(){
    const r=canvas.getBoundingClientRect();
    if(!r.width||!r.height)return;
    const s=Math.min(2,Math.max(1.3,window.devicePixelRatio||1));
    const w=Math.round(r.width*s),h=Math.round(r.height*s);
    scale=w/r.width;
    if(!buf||w!==canvas.width||h!==canvas.height){
      canvas.width=w;canvas.height=h;
      buf=ctx.createImageData(w,h);
      depth=new Float32Array(w*h);
    }
    palette();fit();draw();
  }
  function pigment(i){
    if(scene==='stack')return i<mesh.k?theme[2]:(i<2*mesh.k?theme[3]:blend(theme[0],theme[4],.55));
    if(scene==='window'||scene==='impact')return i<mesh.k?theme[2]:theme[3];
    const m=mesh.k-1;
    const f=(i%mesh.k)/m;
    return blend(theme[2],theme[3],clip((f-.18)/.64,0,1));
  }
  function triangle(a,b,c,material,edge,uv){
    const w=canvas.width,h=canvas.height;
    const xa=a[0],ya=a[1],xb=b[0],yb=b[1],xc=c[0],yc=c[1];
    const x0=Math.max(0,Math.floor(Math.min(xa,xb,xc))),x1=Math.min(w-1,Math.ceil(Math.max(xa,xb,xc)));
    const y0=Math.max(0,Math.floor(Math.min(ya,yb,yc))),y1=Math.min(h-1,Math.ceil(Math.max(ya,yb,yc)));
    if(x1<x0||y1<y0)return;
    const ax=xb-xa,ay=yb-ya,az=b[2]-a[2],bx=xc-xa,by=yc-ya,bz=c[2]-a[2];
    const area=ax*by-ay*bx,measure=Math.abs(area);
    if(measure<.01)return;
    const nx=ay*bz-az*by,ny=az*bx-ax*bz;
    const illum=Math.abs(.42*nx+.60*ny+.68*area)/Math.hypot(nx,ny,area);
    const dye=blend(theme[0],material,.62+.37*illum),wire=blend(material,theme[1],.61);
    const d1=measure/Math.hypot(xc-xb,yc-yb)/scale;
    const d2=measure/Math.hypot(bx,by)/scale;
    const d3=measure/Math.hypot(ax,ay)/scale;
    const pixels=buf.data;
    const u0=uv[0][0],v0=uv[0][1],du=uv[1][0]-u0,du2=uv[2][0]-u0,dv=uv[1][1]-v0,dv2=uv[2][1]-v0;
    const weave=clip((Math.min(d1,d2,d3)-8)/19,0,1);
    const density=closeUp()?108:18;
    for(let y=y0;y<=y1;y++){
      const yy=y+.5-ya;
      for(let x=x0;x<=x1;x++){
        const xx=x+.5-xa,g=(xx*by-bx*yy)/area,t=(ax*yy-xx*ay)/area,r=1-g-t;
        if(g<0||t<0||r<0)continue;
        const z=a[2]+g*az+t*bz,p=x+w*y;
        if(z<depth[p])continue;
        depth[p]=z;
        const ray=Math.min(d1*r/(edge[0]?1.5:.6),d2*g/(edge[1]?1.5:.6),d3*t/(edge[2]?1.5:.6));
        const stitch=Math.min(edge[0]?r*d1:1e6,edge[1]?g*d2:1e6,edge[2]?t*d3:1e6);
        const u=(u0+du*g+du2*t)*density,v=(v0+dv*g+dv2*t)*density;
        const grain=weave*(Math.abs(u-Math.round(u))-.25+.7*(Math.abs(v-Math.round(v))-.25));
        const alpha=clip((1-ray)*.81,0,.81);
        const line=stitch>2.4&&stitch<3.5&&Math.floor(u+v)%2===0?.68:0;
        const fill=(x/w*.095-y/h*.067+.04+grain*.17)+line;
        for(let k=0;k<3;k++)pixels[p*4+k]=dye[k]+alpha*(wire[k]-dye[k])+fill*(theme[0][k]-dye[k]);
        pixels[p*4+3]=255;
      }
    }
  }
  function marker(p){
    const [x,y]=p;
    const radius=12*scale;
    ctx.beginPath();ctx.arc(x,y,radius,0,Math.PI*2);
    ctx.strokeStyle=css(theme[0]);ctx.lineWidth=5*scale;ctx.stroke();
    ctx.strokeStyle=css(theme[5]);ctx.lineWidth=2.4*scale;ctx.stroke();
    ctx.beginPath();ctx.arc(x,y,2.5*scale,0,Math.PI*2);ctx.fillStyle=css(theme[5]);ctx.fill();
    if(closeUp()){
      ctx.beginPath();ctx.moveTo(x-radius*.8,y-radius*.8);ctx.lineTo(x-41*scale,y-41*scale);
      ctx.strokeStyle=css(theme[1]);ctx.lineWidth=1.25*scale;ctx.stroke();
      ctx.fillStyle=css(theme[1]);ctx.textAlign='right';ctx.font='500 '+(12*scale)+'px system-ui';
      const label='Edge 11–12';
      const width=ctx.measureText(label).width;
      ctx.fillStyle=css(theme[0]);ctx.fillRect(x-48*scale-width,y-58*scale,width+8*scale,18*scale);
      ctx.fillStyle=css(theme[1]);ctx.fillText(label,x-44*scale,y-44*scale);
    }
  }
  function formatReading(v){
    if(v===0)return '0';
    return Math.abs(v)<1.e-4?v.toExponential(3):String(Number(v.toPrecision(6)));
  }
  function draw(){
    if(!mesh||!buf)return;
    const w=canvas.width,h=canvas.height;
    depth.fill(-Infinity);buf.data.fill(0);
    const raw=Array.from({length:mesh.n},(_,i)=>coord(index,i));
    const points=raw.map(a=>{
      const [u,v,z]=project(...a);
      return [w/2+gain*(u-cx),h/2-gain*(v-cy),z*gain];
    });
    mesh.f.forEach(([a,b,c],j)=>{
      const patch=[a,b,c];
      if(closeUp()&&!(patch.includes(11)&&patch.includes(12)||patch.includes(10)&&patch.includes(21)))return;
      const dye=blend(blend(pigment(a),pigment(b),.5),pigment(c),1/3);
      triangle(points[a],points[b],points[c],dye,mesh.trim[j],patch.map(i=>mesh.uv[i]));
    });
    ctx.putImageData(buf,0,0);
    if(scene==='failure'&&index===38)marker(blend(points[11],points[12],mesh.hit));
    if(scene==='stack'){
      const gap=(raw[mesh.k][2]-raw[0][2])/(20*mesh.spacing);
      el('index').textContent='Chord '+index+'%';
      el('elapsed').textContent='Depth ×20';
      el('result').textContent=gap<0?'Moving layers crossed':kind==='scaled'?'Layer order preserved':'Fixed spacing';
      el('measure').textContent='Signed gap '+(gap>0?'+':'')+gap.toFixed(3)+' × initial';
    }else{
      el('index').textContent='Step '+index+' / '+mesh.m;
      el('elapsed').textContent='t = '+parseFloat((index*mesh.h).toFixed(4)).toString();
      const failing=scene==='failure';
      el('result').textContent=failing?(index===38?'First piercing · face 10–21–20':index<38?'First piercing at step 38':'After the piercing'):
        kind==='aperture'?'Free passage':kind==='intact'?'Patch rebounds':'Separation certified';
      let metric='Mechanical energy '+formatReading(mesh.energy[index]);
      if(scene==='window'){
        const a=raw.slice(mesh.k);
        const z=a.reduce((sum,p)=>sum+p[2],0)/a.length;
        metric='Patch height '+(z>0?'+':'')+z.toFixed(3);
      }
      if(closeUp())metric='Rim section, steps 30–42';
      el('measure').textContent=metric;
    }
    el('result').toggleAttribute('data-error',scene==='failure'||kind==='fixed');
    const stackMode=scene==='stack';
    el('k1').textContent=stackMode?'Layers':'Active pressure coordinates';
    el('k2').textContent=stackMode?'Initial gap':'Pulse energy loss';
    el('k3').textContent=stackMode?'Display depth':'Peak velocity change';
    el('v1').textContent=stackMode?'8':index===0?'—':mesh.calls[index];
    el('v2').textContent=stackMode?mesh.spacing:index===0?'—':formatReading(mesh.loss[index]);
    el('v3').textContent=stackMode?'×20':index===0?'—':formatReading(mesh.jump[index]);
    range.value=String(index);
    range.setAttribute('aria-valuetext',el('index').textContent);
  }
  function stop(){
    running=false;cancelAnimationFrame(request);play.textContent='Play';
  }
  function camera(){
    const angles=defaults[scene];
    yaw=angles[0];tilt=angles[1];
    if(!el('view-label').hidden&&view.value==='side'){yaw=0;tilt=.015}
    if(!el('view-label').hidden&&view.value==='top'){yaw=.08;tilt=1.44}
    if(closeUp()){yaw=0;tilt=.01}
    fit();draw();
  }
  function choose(step){
    stop();scene=pick.value;
    el('view-label').hidden=['stack','window','failure'].includes(scene);
    el('hole-label').hidden=scene!=='window';
    el('stack-label').hidden=scene!=='stack';
    el('detail-label').hidden=scene!=='failure';
    kind=scene==='window'?hole.value:scene==='stack'?stack.value:scene;
    mesh=data[kind];unpack(mesh);
    const descriptions={
      closing:['Self-contact of a rolled strip','The two free rims approach under the prescribed initial velocity. Color indexes the material coordinate.'],
      return:['Self-contact of a folded strip','The arms of a single connected strip rotate about a narrow joining band. The first active pressure occurs at step 19.'],
      impact:['Inter-surface contact','Two panels have distinct triangulations and opposing normal velocities. Pressure first acts on step 37. The three states in Figure 1 are steps 0, 44 and 96.'],
      intact:['Intact membrane','The patch rebounds from a stationary membrane. The initial motion of the patch is identical in the open and intact tests.'],
      aperture:['Membrane with an opening','Removing four central cells changes the boundary of the membrane. The patch crosses the aperture with no pressure response.'],
      failure:['Loss of embedding','Edge 11–12 penetrates the interior of face 10–21–20 at step 38. The marker shows the intersection of the recorded primitives.'],
      scaled:['Adaptive normal spacing','The normal pitch is set by the dispersion of face normals and the range of the predicted motion.'],
      fixed:['Fixed normal spacing','The aggregate signed reading misses the overtaking of the two moving layers. The remaining six layers are stationary.']
    };
    document.getElementById('figure-title').textContent=descriptions[kind][0];
    el('note').textContent=descriptions[kind][1];
    el('size').textContent=mesh.n+' / '+mesh.f.length;
    const filename=scene==='stack'?'stack-'+(kind==='scaled'?1:0):kind;
    el('data').href='https://github.com/falseywinchnet/cont-exterior-moments/blob/main/show/data/'+filename+'.npz';
    el('gesture').hidden=closeUp();canvas.style.cursor=closeUp()?'default':'';
    range.min=closeUp()?'30':'0';
    canvas.setAttribute('aria-label',closeUp()?'Close-up of the two rims from step 30 to 42. Edge 11–12 pierces triangle 10–21–20 at step 38.':'Three-dimensional material replay. Drag to rotate the view.');
    index=clip(Number.isInteger(step)?step:defaults[scene][2],Number(range.min),mesh.m);
    range.max=String(mesh.m);fromStart=!Number.isInteger(step);
    camera();
  }
  function persist(){
    el('live').textContent=pick.selectedOptions[0].textContent+', '+el('index').textContent+', '+el('result').textContent;
  }
  function route(){
    const key=location.hash.slice(1);
    if(key==='failure'||key==='impact'){
      pick.value=key;
      detail.value='detail';
      view.value='angle';
      choose(key==='failure'?38:44);
      persist();
      el('time').focus({preventScroll:true});
      root.scrollIntoView({block:'center'});
    }
  }
  function frame(time){
    if(!running)return;
    const limit=scene==='failure'&&at<38?38:mesh.m;
    const next=Math.min(limit,at+Math.floor((time-start)*mesh.m/(scene==='impact'?5300:4500)));
    if(index!==next){index=next;draw()}
    if(index===limit){stop();persist();return}
    request=requestAnimationFrame(frame);
  }
  play.addEventListener('click',()=>{
    if(running){stop();persist();return}
    if(fromStart||index===mesh.m)index=Number(range.min);
    at=index;fromStart=false;start=performance.now();running=true;
    play.textContent='Pause';draw();request=requestAnimationFrame(frame);
  });
  range.addEventListener('input',()=>{stop();fromStart=false;index=+range.value;draw()});
  range.addEventListener('change',persist);
  pick.addEventListener('change',()=>{view.value='angle';choose();persist();if(['#impact','#failure'].includes(location.hash)&&location.hash!=='#'+scene)history.replaceState(null,'','#experiments')});
  view.addEventListener('change',()=>{camera();persist()});
  for(const selector of [hole,detail,stack])selector.addEventListener('change',()=>{
    const first=fromStart;choose(index);fromStart=first;persist();
  });
  canvas.addEventListener('pointerdown',e=>{
    if(closeUp())return;
    pointer=[e.clientX,e.clientY,yaw,tilt];canvas.setPointerCapture(e.pointerId);
  });
  canvas.addEventListener('pointermove',e=>{
    if(!pointer)return;
    yaw=pointer[2]+(e.clientX-pointer[0])*.009;
    tilt=clip(pointer[3]+(e.clientY-pointer[1])*.008,-1.52,1.52);
    fit();draw();
  });
  canvas.addEventListener('pointerup',()=>{if(pointer){pointer=null;persist()}});
  canvas.addEventListener('pointercancel',()=>{pointer=null});
  for(const anchor of document.querySelectorAll('a[href="#failure"],a[href="#impact"]')){
    anchor.addEventListener('click',e=>{
      if(location.hash===anchor.hash){e.preventDefault();route()}
    });
  }
  window.addEventListener('hashchange',route);
  new ResizeObserver(setup).observe(canvas);

  window.matchMedia('(prefers-color-scheme:dark)').addEventListener('change',setup);
  setup();choose();route();persist();
})();
