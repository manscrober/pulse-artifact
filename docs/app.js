/* PULSE project page. Every plotted series is exported from an allowlisted source. */
'use strict';
const D=window.PULSE_DATA;
const C={teal:'#137d78',mint:'#a5efcf',rose:'#d9567c',ink:'#142a34',muted:'#61757b',purple:'#8d78cb',blue:'#487eae',gold:'#ca922e'};
const colors={'B-spline':C.teal,'Continuous flow':C.purple,'Two-Gaussian mixture':C.gold,'G-Transformer':C.blue,'Recorded measurements':C.rose,'Gaussian':'#93a84d'};
const $=id=>document.getElementById(id);
const config={responsive:true,displayModeBar:false,scrollZoom:false,displaylogo:false};
const threeDConfig={...config,scrollZoom:true};
const state={variable:'hr',hour:13,population:'hr',origin:'6',synthetic:'map',opacity:.45,transform:100,models:new Set(Object.keys(colors))};
const initialized=new Set();let playing=null;
const font={family:'-apple-system, BlinkMacSystemFont, Segoe UI, sans-serif',size:11,color:C.muted};
function axis(title){return {title:{text:title,font:{size:11},standoff:12},showline:false,zeroline:false,gridcolor:'#e7ece9',color:C.muted,tickfont:{size:10},automargin:true};}
function layout(extra={}){return {paper_bgcolor:'rgba(0,0,0,0)',plot_bgcolor:'rgba(0,0,0,0)',font,margin:{l:58,r:20,t:18,b:50},showlegend:false,hovermode:'closest',...extra};}
function plot(id,traces,opts={}){$(id).querySelector('.loading')?.remove();initialized.add(id);return Plotly.react($(id),traces,layout(opts),(id==='heroPlot'||id==='spline3d')?threeDConfig:config);}
function line(x,y,color,width=2,extra={}){return {type:'scatter',mode:'lines',x,y,line:{color,width},hovertemplate:'%{x:.2f}<br>%{y:.4f}<extra></extra>',...extra};}
function band(x,low,high,color,name){return [line(x,low,color,0,{hoverinfo:'skip'}),line(x,high,color,0,{fill:'tonexty',fillcolor:color,hoverinfo:'skip',name})];}
function sceneAxis(title){return {...axis(title),showbackground:false,showspikes:false,title:{text:title,font:{size:10}},gridcolor:'#dce4de',tickfont:{size:9},zeroline:false};}
function camera(){return {eye:{x:1.3,y:-1.35,z:.9},center:{x:0,y:0,z:-.05},up:{x:0,y:0,z:1}};}
function hero(){
 const v=D.public[state.variable],zmax=Math.max(...v.density.flat());
 const traces=[{type:'surface',x:v.x,y:v.hours,z:v.density,surfacecolor:v.hours.map((_,i)=>v.x.map(()=>i)),colorscale:[[0,'#418f86'],[1,'#418f86']],cmin:0,cmax:18,showscale:false,opacity:state.opacity,lighting:{ambient:1,diffuse:0,specular:0},hovertemplate:'Hour %{y}<br>Value %{x:.1f}<br>Density %{z:.4f}<extra>B-spline</extra>'}];
 v.hours.forEach((hour,i)=>traces.push({type:'scatter3d',mode:'lines',x:v.x,y:v.x.map(()=>hour),z:v.density[i],line:{color:'#246f69',width:2},opacity:.58,hoverinfo:'skip',showlegend:false}));
 const measured={x:[],y:[],z:[]};v.hours.forEach((h,i)=>{const value=v.recorded[h-1];if(value!==null){let nearest=v.x.reduce((a,b,j)=>Math.abs(b-value)<Math.abs(v.x[a]-value)?j:a,0);measured.x.push(value);measured.y.push(h);measured.z.push(v.density[i][nearest]+zmax*.015);}});
 traces.push({type:'scatter3d',mode:'lines+markers',...measured,line:{color:'#bc4564',width:6},marker:{color:'#bc4564',size:3,line:{color:'#fff',width:1}},name:'Recorded public-demo values',hovertemplate:'Hour %{y}<br>Recorded: %{x:.1f}<extra>Public MIMIC-IV demo</extra>'});
 plot('heroPlot',traces,{margin:{l:0,r:0,t:10,b:0},uirevision:'hero-camera',scene:{xaxis:sceneAxis(v.name+' ('+v.unit+')'),yaxis:{...sceneAxis('ICU hour'),tickvals:[6,12,18,24]},zaxis:{...sceneAxis('Density'),nticks:3},camera:camera(),aspectratio:{x:1.3,y:1.25,z:.65},bgcolor:'rgba(0,0,0,0)'}});
}
function patient(){
 const v=D.public[state.variable],hours=Array.from({length:24},(_,i)=>i+1),x=v.hours;
 const traces=[...band(x,v.quantiles[0].slice(5),v.quantiles[2].slice(5),'rgba(19,125,120,.13)','90% range')];
 if($('showPaths').checked)v.paths.slice(0,12).forEach(y=>traces.push(line(x,y.slice(5),'rgba(19,125,120,.22)',.8,{hoverinfo:'skip'})));
 traces.push(line(x,v.quantiles[1].slice(5),C.teal,2.6,{name:'Median',hovertemplate:'Hour %{x}<br>Median %{y:.1f}<extra></extra>'}));
 traces.push({type:'scatter',x:hours,y:v.recorded,mode:'markers',marker:{color:C.rose,size:6,line:{color:'#fff',width:1}},name:'Recorded',hovertemplate:'Hour %{x}<br>Recorded %{y:.1f}<extra>Public demo</extra>'});
 plot('trajectoryPlot',traces,{xaxis:{...axis('ICU hour'),range:[.5,24.5],tickvals:[1,6,12,18,24]},yaxis:axis(v.name+' ('+v.unit+')'),shapes:[{type:'line',x0:5.5,x1:5.5,y0:0,y1:1,yref:'paper',line:{color:'#b5c4bc',dash:'dot',width:1}},{type:'line',x0:state.hour,x1:state.hour,y0:0,y1:1,yref:'paper',line:{color:C.teal,width:1.2,dash:'dash'}}]});
 slice();
}
function slice(){
 const v=D.public[state.variable],i=state.hour-6,y=v.density[i],obs=v.recorded[state.hour-1];
 const traces=[line(v.x,y,C.teal,2.5,{fill:'tozeroy',fillcolor:'rgba(19,125,120,.13)',name:'B-spline density'})];
 const shapes=obs===null?[]:[{type:'line',x0:obs,x1:obs,y0:0,y1:1,yref:'paper',line:{color:C.rose,width:1.8,dash:'dot'}}];
 plot('slicePlot',traces,{xaxis:axis(v.name+' ('+v.unit+')'),yaxis:axis('Density'),shapes,annotations:[{x:1,y:1,xref:'paper',yref:'paper',xanchor:'right',text:v.activePaths[i]+' active paths',showarrow:false,font:{size:10,color:C.muted}}]});
 $('hourHeading').textContent='Hour '+state.hour;$('hourValue').value=state.hour;
}
function updateHour(value){state.hour=Number(value);$('hour').value=state.hour;slice();if(initialized.has('trajectoryPlot'))Plotly.relayout($('trajectoryPlot'),{'shapes[1].x0':state.hour,'shapes[1].x1':state.hour});}
function setVariable(value){state.variable=value;$('heroVariable').value=value;document.querySelectorAll('#patientVariables button').forEach(b=>{b.classList.toggle('active',b.dataset.variable===value);b.setAttribute('aria-pressed',b.dataset.variable===value)});hero();if(initialized.has('trajectoryPlot'))patient();}
function spline3d(){
 const {z,transformed:t,derivative:j,normal:n}=D.spline;
 const stages=Array.from({length:21},(_,i)=>i/20),traces=stages.map(a=>({type:'scatter3d',mode:'lines',x:z.map((v,i)=>(1-a)*v+a*t[i]),y:z.map(()=>a),z:n.map((v,i)=>v/((1-a)+a*j[i])),line:{color:a===1?C.teal:'#8b9c97',width:a===0||a===1?5:2},opacity:.8,hoverinfo:'skip'}));
 const a=state.transform/100;
 traces.push({type:'scatter3d',mode:'lines',x:z.map((v,i)=>(1-a)*v+a*t[i]),y:z.map(()=>a),z:n.map((v,i)=>v/((1-a)+a*j[i])),line:{color:C.teal,width:7},hovertemplate:'Residual %{x:.2f}<br>Density %{z:.3f}<extra>Selected map</extra>'});
 plot('spline3d',traces,{margin:{l:0,r:0,t:0,b:0},uirevision:'spline',scene:{xaxis:sceneAxis('Normalized residual'),yaxis:{...sceneAxis('Transformation'),tickvals:[0,1],ticktext:['Normal input','Spline output']},zaxis:{...sceneAxis('Density'),nticks:3},camera:{eye:{x:1.45,y:-1.65,z:.85}},aspectratio:{x:1.3,y:1,z:.7},bgcolor:'rgba(0,0,0,0)'}});
 splineSlice();
}
function splineSlice(){
 const {z,transformed:t,derivative:j,normal:n}=D.spline,a=state.transform/100;
 plot('splineSlice',[line(z,n,'#9eaca9',1.6,{name:'Normal input',line:{color:'#9eaca9',width:1.6,dash:'dot'}}),line(z.map((v,i)=>(1-a)*v+a*t[i]),n.map((v,i)=>v/((1-a)+a*j[i])),C.teal,2.6,{fill:'tozeroy',fillcolor:'rgba(19,125,120,.1)',name:'Transformed density'})],{margin:{l:43,r:12,t:10,b:38},xaxis:axis('Normalized residual'),yaxis:{...axis('Density'),nticks:3}});
 $('transformValue').value=state.transform+'%';
}
function mixture(){const m=D.mixture;plot('mixturePlot',[...m.components.map(y=>line(m.x,y,'rgba(141,120,203,.28)',1,{hoverinfo:'skip'})),line(m.x,m.average,C.teal,3,{fill:'tozeroy',fillcolor:'rgba(19,125,120,.08)',name:'Equal-weight mean'})],{xaxis:{...axis('Heart rate (beats/min)'),range:[40,145]},yaxis:axis('Density')});}
function population(){
 const d=D.population[state.population],v=D.public[state.population];
 ['first','pooled'].forEach((period,i)=>{const p=d[period];const traces=Object.entries(p.curves).filter(([model])=>state.models.has(model)).map(([model,y])=>line(p.x,y,colors[model],model==='Recorded measurements'?2.8:model==='B-spline'?2.7:1.8,{name:model,hovertemplate:'%{x:.1f}<br>Density %{y:.4f}<extra>'+model+'</extra>',fill:model==='B-spline'?'tozeroy':'none',fillcolor:'rgba(19,125,120,.06)'}));plot(i?'populationPooled':'populationFirst',traces,{xaxis:axis(v.name+' ('+v.unit+')'),yaxis:axis('Density'),hovermode:'x unified'});});
 const insights={hr:'Heart rate: the two-Gaussian mixture shifts toward lower values as forecasts unfold. B-spline and continuous-flow forecasts retain a closer cohort-level centre in this comparison.',map:'Blood pressure: matching the centre still leaves differences in skew and tails. The full shapes help reveal discrepancies that a single error value can conceal.',rr:'Respiratory rate: B-spline and continuous-flow forecasts shift low across later hours. The two-Gaussian mixture follows the recorded centre more closely here. This is a useful case for investigating distribution drift.'};
 $('populationInsight').textContent=insights[state.population];
 $('populationNote').textContent=`${d.first.patients.toLocaleString()} patients contribute to the first-hour panel; ${d.pooled.patientHours.toLocaleString()} recorded patient-hours contribute to the pooled panel. Each patient-hour has equal weight, with active paths averaged within it. The same eligible observations are used for all models. Curves are smoothed aggregate histograms. This recorded-target comparison differs from the filled and padded main-table scores.`;
}
function results(){
 const origin=state.origin;const names=D.metrics;
 $('resultsTable').querySelector('tbody').innerHTML=names.map(r=>{const s=r[origin],v=s.values;return `<tr class="${r.name.includes('B-spline')?'spline-row':''}"><td>${r.name}${r.name==='G-Transformer'?' <small>reimplementation</small>':''}</td><td><span class="${s.tiers[0]}">${v[0].toFixed(3)}</span><small>[${v[1].toFixed(2)}, ${v[2].toFixed(2)}]</small></td><td><span class="${s.tiers[1]}">${v[3].toFixed(4)}</span><small>[${v[4].toFixed(3)}, ${v[5].toFixed(3)}]</small></td><td class="${s.tiers[2]}">${v[6].toFixed(3)}</td></tr>`}).join('');
 $('patientCount').textContent=(origin==='6'?'891':'892')+' held-out patients';
 const a=origin==='6'?['−0.472 [−0.584, −0.364]','−0.0795 [−0.0880, −0.0724]']:['−0.289 [−0.366, −0.205]','−0.0566 [−0.0611, −0.0522]'];
 $('pairedDifference').innerHTML=`<span>PULSE B-spline<br>minus G-Transformer</span><span><small>Δ vector RMSE · paired 95% interval</small><b>${a[0]}</b></span><span><small>Δ CRPS · paired 95% interval</small><b>${a[1]}</b></span>`;
}
function convergence(){const d=D.convergence['6'];plot('convergencePlot',Object.entries(d).map(([name,values])=>{const x=Object.keys(values).map(Number).sort((a,b)=>a-b);return line(x,x.map(k=>values[k]),colors[name],name==='B-spline'?2.8:1.8,{mode:'lines+markers',marker:{size:name==='B-spline'?6:4},name,hovertemplate:'%{x} paths<br>VRMSE %{y:.3f}<extra>'+name+'</extra>'});}),{margin:{l:55,r:24,t:30,b:75},xaxis:{...axis('Sampled trajectories'),type:'log',tickvals:[1,2,4,8,16,32,64,100],ticktext:['1','2','4','8','16','32','64','100']},yaxis:axis('Vector RMSE ↓'),showlegend:true,legend:{orientation:'h',x:0,y:-.25,font:{size:10},traceorder:'normal'},hovermode:'x unified'});}
function synthetic(){
 const s=D.synthetic[state.synthetic],x=s.reference.map((_,i)=>i),show=$('showReference').checked,traces=[];
 for(const [enabled,key,mean,color,label] of [[show,'reference','referenceModel','#637780','Reference treatment'],[true,'escalation','escalationModel','#b87736','Escalated treatment']]){
  if(!enabled)continue;const p=s[mean],alpha=key==='reference'?'rgba(99,119,128,.12)':'rgba(184,119,54,.12)';traces.push(...band(x,p.low,p.high,alpha,label+' 90%'));
  traces.push(line(x,s[key],color,2.2,{name:label+' · simulator',hovertemplate:'Step %{x}<br>%{y:.2f}<extra>'+label+' · simulator</extra>'}));
  traces.push(line(x,p.mean,color,2.1,{line:{color,width:2.1,dash:'dash'},name:label+' · PULSE',hovertemplate:'Step %{x}<br>%{y:.2f}<extra>'+label+' · PULSE</extra>'}));
 }
 plot('syntheticPlot',traces,{margin:{l:58,r:15,t:25,b:55},xaxis:axis('Simulation step'),yaxis:axis(s.name+' ('+s.unit+')'),shapes:[{type:'line',x0:33.5,x1:33.5,y0:0,y1:1,yref:'paper',line:{color:'#8badaf',dash:'dot',width:1}}],annotations:[{x:34,y:1.07,xref:'x',yref:'paper',text:'Treatment escalation',showarrow:false,xanchor:'left',font:{size:10,color:'#b87736'}}],hovermode:'x unified'});
 const effects={map:['5.34','5.47','mmHg','97.4%'],cvp:['7.16','7.26','mmHg','100%'],hr:['−0.77','−0.64','beats/min','69.2%']},e=effects[state.synthetic];
 $('effectComparison').innerHTML=`<p>Mean response across 16 held-out synthetic pairs</p><div class="effect-values"><strong>${e[0]}<small>PULSE · ${e[2]}</small></strong><strong>${e[1]}<small>Simulator · ${e[2]}</small></strong></div><p>Response-direction agreement: ${e[3]} of scored patient–time points.</p>`;
}
function segmented(id,callback){$(id).addEventListener('click',e=>{const b=e.target.closest('button');if(!b)return;$(id).querySelectorAll('button').forEach(x=>{x.classList.toggle('active',x===b);x.setAttribute('aria-pressed',x===b)});callback(b)});}
function wire(){
 $('heroVariable').addEventListener('change',e=>setVariable(e.target.value));
 $('opacity').addEventListener('input',e=>{state.opacity=Number(e.target.value);Plotly.restyle($('heroPlot'),{opacity:state.opacity},[0]);});
 $('resetView').addEventListener('click',()=>Plotly.relayout($('heroPlot'),{'scene.camera':camera()}));
 segmented('patientVariables',b=>setVariable(b.dataset.variable));
 $('hour').addEventListener('input',e=>updateHour(e.target.value));$('showPaths').addEventListener('change',patient);
 $('playTime').addEventListener('click',()=>{if(playing){clearInterval(playing);playing=null;$('playTime').textContent='▶';$('playTime').setAttribute('aria-label','Animate forecast hours');}else{patient();playing=setInterval(()=>updateHour(state.hour===24?6:state.hour+1),700);$('playTime').textContent='Ⅱ';$('playTime').setAttribute('aria-label','Pause forecast animation');}});
 document.addEventListener('visibilitychange',()=>{if(document.hidden&&playing)$('playTime').click();});
 let transformFrame; $('transform').addEventListener('input',e=>{state.transform=+e.target.value;cancelAnimationFrame(transformFrame);transformFrame=requestAnimationFrame(()=>{$('transformValue').value=state.transform+'%';if(!$('spline3d').data){spline3d();return;}const d=D.spline,a=state.transform/100;Plotly.restyle($('spline3d'),{x:[d.z.map((v,i)=>(1-a)*v+a*d.transformed[i])],y:[d.z.map(()=>a)],z:[d.normal.map((v,i)=>v/((1-a)+a*d.derivative[i]))]},[21]);splineSlice()})});
 document.querySelectorAll('details').forEach(el=>el.addEventListener('toggle',()=>{if(el.open){if(el.contains($('mixturePlot')))mixture();el.querySelectorAll('.js-plotly-plot').forEach(p=>Plotly.Plots.resize(p));}}));
 segmented('populationVariables',b=>{state.population=b.dataset.variable;population()});
 ['Recorded measurements','B-spline','Two-Gaussian mixture','G-Transformer','Continuous flow'].forEach(name=>{const b=document.createElement('button');b.setAttribute('aria-pressed','true');b.innerHTML=`<i style="background:${colors[name]}"></i>${name}`;b.addEventListener('click',()=>{if(state.models.has(name))state.models.delete(name);else state.models.add(name);b.setAttribute('aria-pressed',state.models.has(name));population()});$('modelToggles').appendChild(b)});
 segmented('origins',b=>{state.origin=b.dataset.origin;results()});
 segmented('syntheticVariables',b=>{state.synthetic=b.dataset.variable;synthetic()});$('showReference').addEventListener('change',synthetic);
 $('copyCitation').addEventListener('click',async()=>{const text=$('bibtex').textContent;try{await navigator.clipboard.writeText(text);$('copyStatus').textContent='Copied';}catch{const selection=window.getSelection(),range=document.createRange();range.selectNodeContents($('bibtex'));selection.removeAllRanges();selection.addRange(range);$('copyStatus').textContent='Selected — press ⌘C or Ctrl+C';}});
}
function lazy(id,fn){const observer=new IntersectionObserver(entries=>{if(entries.some(e=>e.isIntersecting)){fn();observer.disconnect();}},{rootMargin:'350px'});observer.observe($(id));}
if(!D||!window.Plotly){document.querySelectorAll('.loading').forEach(p=>p.textContent='Interactive figures could not load. Open the paper or poster below.');}else{
 wire();hero();results();
 lazy('trajectoryPlot',patient);lazy('spline3d',spline3d);lazy('populationFirst',population);lazy('convergencePlot',convergence);lazy('syntheticPlot',synthetic);
}

// Play an excerpt once when it comes into view. Native controls allow replay.
const reducedMotion = matchMedia('(prefers-reduced-motion: reduce)');
const excerpts = document.querySelectorAll('.film-scene video');
if ('IntersectionObserver' in window) {
  const started = new WeakSet();
  const observer = new IntersectionObserver(entries => {
    for (const entry of entries) {
      const video = entry.target;
      if (!entry.isIntersecting) {
        video.pause();
      } else if (entry.intersectionRatio >= 0.6 && !document.hidden &&
                 !reducedMotion.matches && !navigator.connection?.saveData && !started.has(video)) {
        started.add(video);
        video.play().catch(() => {}); // Manual playback remains available.
      }
    }
  }, {threshold: [0, 0.6]});
  for (const video of excerpts) {
    video.addEventListener('play', () => started.add(video), {once: true});
    observer.observe(video);
  }
  reducedMotion.addEventListener('change', () => {
    if (reducedMotion.matches) excerpts.forEach(video => video.pause());
  });
}
