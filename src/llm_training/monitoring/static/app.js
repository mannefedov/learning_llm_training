import {groups, tensorNames, summarizeTensors, sampleColumns, clipScaleIntervals} from './parameters.mjs';
import {branchRuns, continuationPoints} from './branches.mjs';
const $ = id => document.getElementById(id);
const chartIDs=['loss','speed','lr','gradient','clipping','tensor-chart','diagnostic','parameter-summary-chart','parameter-heatmap'];
let fullscreenChart=null;
function closeFullscreen(){
  if(!fullscreenChart)return;
  const id=fullscreenChart;fullscreenChart=null;
  $(`${id}-shell`).classList.remove('is-fullscreen');$(`${id}-shell`).style.height='';
  $(`${id}-stage`).removeAttribute('role');$(`${id}-stage`).removeAttribute('aria-modal');
  $(`${id}-stage`).removeAttribute('aria-labelledby');
  $(id).hideHover?.();
  document.body.classList.remove('graph-fullscreen-open');
  const button=$(`${id}-fullscreen`);button.textContent='⛶ Full screen';
  button.setAttribute('aria-expanded','false');button.setAttribute('aria-label','Expand '+$(`${id}-fullscreen-title`).textContent);
  button.focus();
  requestAnimationFrame(()=>Plotly.Plots.resize($(id)));
}
function openFullscreen(id){
  if(fullscreenChart===id){closeFullscreen();return;}
  closeFullscreen();fullscreenChart=id;
  const shell=$(`${id}-shell`),stage=$(`${id}-stage`),button=$(`${id}-fullscreen`);
  // Keep the dashboard's original space so opening/closing preserves scroll position.
  shell.style.height=`${shell.getBoundingClientRect().height}px`;shell.classList.add('is-fullscreen');
  document.body.classList.add('graph-fullscreen-open');
  stage.setAttribute('role','dialog');stage.setAttribute('aria-modal','true');stage.setAttribute('aria-labelledby',`${id}-fullscreen-title`);
  button.textContent='⛶ Exit full screen';button.setAttribute('aria-expanded','true');button.setAttribute('aria-label','Exit full screen');
  button.focus();$(id).hideHover?.();
  requestAnimationFrame(()=>Plotly.Plots.resize($(id)));
}
for(const id of chartIDs)$(`${id}-fullscreen`).onclick=()=>openFullscreen(id);
document.addEventListener('keydown',event=>{
  if(!fullscreenChart)return;
  if(event.key==='Escape'){event.preventDefault();closeFullscreen();}
  else if(event.key==='Tab'){
    const controls=[...$(`${fullscreenChart}-stage`).querySelectorAll('button, a[href], input, select, [tabindex]:not([tabindex="-1"])')];
    const first=controls[0],last=controls.at(-1);
    if(event.shiftKey&&document.activeElement===first){event.preventDefault();last?.focus();}
    else if(!event.shiftKey&&document.activeElement===last){event.preventDefault();first?.focus();}
  }
});
// Up to four runs × six parameter groups, each with a separate solid-line color.
const colors = ['#70d6b2','#8ab4ff','#f4bd7b','#d8a4ec','#f28ea8','#b9ce7a',
  '#ef8354','#00b8d9','#e8d25a','#b48cff','#ff78be','#5ebd67',
  '#c6a77d','#53e0dc','#ff6565','#7995e8','#bbd64d','#de9cce',
  '#f6dfb4','#67b9ee','#d7ad45','#b4c6ff','#cde9c0','#a4a4b9'];
let selected = [], runs = [], data = [], paused = false, busy = false, revision = 0, drawing = false, discovered = false;
let syncingProgress = false;
let plotData = [];
const curveColor = (run,index) => run.ancestor?'#a4a4b9':colors[index];
const initial = new URLSearchParams(location.search).getAll('run');
selected = initial;
const number = (v, digits=2) => v == null || !Number.isFinite(Number(v)) ? '—' : Number(v).toLocaleString(undefined,{maximumFractionDigits:digits});
const finite = v => typeof v === 'number' && Number.isFinite(v);
const esc = s => String(s).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;');
async function api(url){const response=await fetch(url);if(!response.ok)throw Error(`${response.status} ${response.statusText}`);return response.json();}
function runList(){
  const query=$('search').value.toLowerCase(),scroll=$('runs').scrollTop;$('runs').replaceChildren();
  for(const run of runs.filter(r=>r.id.toLowerCase().includes(query))){
    const label=document.createElement('label');label.className='run';
    const input=document.createElement('input');input.type='checkbox';input.checked=selected.includes(run.id);
    input.onchange=()=>{if(input.checked&&selected.length>=4){input.checked=false;return;}
      selected=input.checked?[...selected,run.id]:selected.filter(id=>id!==run.id);revision++;updateURL();poll();};
    const text=document.createElement('span');text.textContent=run.id;
    const small=document.createElement('small');small.textContent=`${run.status} · ${run.parameters==null?'parameters unknown':number(run.parameters/1e6)+'M params'}${run.lineage?' · ↳ '+run.lineage.parent_id+' @ step '+number(run.lineage.fork_step,0):''}`;
    text.append(small);label.append(input,text);$('runs').append(label);
  }
  $('runs').scrollTop=scroll;
}
function updateURL(){const q=new URLSearchParams();selected.forEach(id=>q.append('run',id));history.replaceState(null,'','?'+q);}
async function discover(){runs=await api('/api/runs');const valid=new Set(runs.map(r=>r.id));selected=selected.filter(id=>valid.has(id));if(!discovered&&!selected.length&&runs.length){selected=[runs[0].id];updateURL();}discovered=true;runList();}
const x = r => $('axis').value==='tokens' ? r.total_tokens/1e6 : r.step;
function smooth(values){const alpha=+$('smooth').value;let ema=null;return values.map(v=>{ema=ema==null?v:alpha*v+(1-alpha)*ema;return ema;});}
function trace(run, records, key, label, index, options={}){
  const continuation=$('branches').checked?continuationPoints(run,records,key,plotData):{rows:records,history:[]};
  const rows=continuation.rows.filter(r=>(options.gaps||finite(r[key]))&&finite(x(r)));
  const values=rows.map(r=>finite(r[key])?r[key]:null);
  const prefix=options.smooth?continuation.history.map(r=>r[key]):[];
  const y=options.smooth?smooth([...prefix,...values]).slice(prefix.length):values;
  return {x:rows.map(x),y,type:'scattergl',mode:rows.length===1?'markers':rows.length<30?'lines+markers':'lines',
    name:esc(`${run.ancestor?'parent · ':''}${run.id.replace('gpt-mlx-','').replace('-qwen-multilingual-2b','')} · ${label.split('.').slice(-2).join('.')}`),line:{color:curveColor(run,index),width:run.ancestor?1.2:1.6,dash:'solid'},
    customdata:rows.map(r=>r.step),yaxis:options.yaxis||'y',hoverinfo:'none',
    // Keep plain text for the DOM tooltip; Plotly names above use HTML escaping.
    meta:{run:run.id,label:label+(options.smooth&&+$('smooth').value<1?` (EMA α=${$('smooth').value})`:'')}};
}
function bindHover(element){
  const point=document.createElement('div'),tooltip=document.createElement('div');
  point.className='hover-point';tooltip.className='chart-tooltip';
  const hide=()=>{point.hidden=true;tooltip.hidden=true;};
  hide();element.append(point,tooltip);
  element.on('plotly_hover',event=>{
    const p=event.points[0],details=p.data.meta;
    if(!details){hide();return;} // Shaded percentile bands have no measurement tooltip.
    const left=p.xaxis._offset+p.xaxis.d2p(p.x),top=p.yaxis._offset+p.yaxis.d2p(p.y);
    point.style.left=`${left}px`;point.style.top=`${top}px`;
    point.style.background=p.data.line.color;
    const progress=$('axis').value==='tokens'?`Targets: ${number(p.x,6)}M`:`Optimizer step: ${number(p.x,0)}`;
    const step=p.data.customdata[p.pointNumber];
    tooltip.textContent=`${details.run}\n${details.label}: ${Number(p.y).toPrecision(6)}\n${progress}${$('axis').value==='tokens'?' · Step '+number(step,0):''}${p.data.text?.[p.pointNumber]?'\n'+p.data.text[p.pointNumber]:''}`;
    point.hidden=false;tooltip.hidden=false;
    // Prefer the right of the point and keep the label inside the chart.
    const width=tooltip.offsetWidth,height=tooltip.offsetHeight;
    tooltip.style.left=`${Math.max(4,Math.min(left+16,element.clientWidth-width-4))}px`;
    tooltip.style.top=`${Math.max(4,Math.min(top-height-16,element.clientHeight-height-4))}px`;
  });
  element.on('plotly_unhover',hide);
  element.on('plotly_relayout',e=>{
    hide();
    if(!drawing&&(Object.hasOwn(e,'xaxis.range[0]')||Object.hasOwn(e,'yaxis.range[0]'))) $('follow').checked=false;
    if(!drawing&&!syncingProgress&&['gradient','clipping'].includes(element.id)){
      const update={};
      for(const key of ['xaxis.range[0]','xaxis.range[1]','xaxis.autorange'])if(Object.hasOwn(e,key))update[key]=e[key];
      if(Object.keys(update).length){
        syncingProgress=true;
        Promise.resolve(Plotly.relayout(element.id==='gradient'?'clipping':'gradient',update))
          .finally(()=>{syncingProgress=false;});
      }
    }
  });
  return hide;
}
function progressRange(){
  const values=plotData.flatMap(run=>Object.values(run.records).flatMap(rows=>rows.map(x))).filter(finite);
  if(!values.length)return [0,1];
  const low=Math.min(...values),high=Math.max(...values),span=high-low;
  const pad=span?span*.04:Math.max(Math.abs(high)*.1,$('axis').value==='tokens'?1e-6:1);
  return [Math.max(0,low-pad),high+pad];
}
function forkMarkers(){
  const forks=new Map();
  if($('branches').checked)for(const run of plotData){
    const fork=run.lineage;if(!fork)continue;
    const position=$('axis').value==='tokens'?fork.fork_tokens/1e6:fork.fork_step;
    if(!finite(position))continue;
    const key=String(position),entry=forks.get(key)||{position,step:fork.fork_step,names:[]};
    entry.names.push(run.id);forks.set(key,entry);
  }
  return [...forks.values()];
}
function branchStatus(){
  const messages=[];
  if($('branches').checked)for(const run of plotData){
    const fork=run.lineage;if(!fork)continue;
    const parent=plotData.find(r=>r.id===fork.parent_id);
    messages.push(`${fork.parent_id} → ${run.id} · step ${number(fork.fork_step,0)} · ${number(fork.fork_tokens/1e6,3)}M targets`+
      (!parent?' · parent logs unavailable':!Object.values(parent.records).some(rows=>rows.some(r=>r.step<=fork.fork_step))?' · fork predates retained parent history':'')+(run.lineage_warning?' · '+run.lineage_warning:''));
  }
  $('branch-status').textContent=messages.join('\n');
}
function measurementStatus(key){
  return data.map(run=>{
    const measured=run.records.stats.filter(row=>finite(row[key]));
    const last=measured.at(-1),settings=run.metadata.statistics_config||{},noise=key.startsWith('gradient_noise.');
    const every=noise?settings.gradient_noise_every:settings.every;
    const prefix=measured.length===0?'No measurements':measured.length===1?'1 measurement; waiting for a second point':`${measured.length} measurements`;
    let next='';
    if(['completed','interrupted','failed'].includes(run.metadata.status))next=` Run marked ${run.metadata.status}.`;
    else if(every&&last){const step=last.step===0&&!(run.metadata.start_step>0)?1:(Math.floor(last.step/every)+1)*every;next=` Next scheduled ${noise?'noise probe':'statistics'}: step ${number(step,0)}.`;}
    return `${data.length>1?run.id+': ':''}${prefix}${last?' (latest: step '+number(last.step,0)+', value '+last[key].toPrecision(4)+')':''}.${every?' '+(noise?'Noise probes':'Statistics')+' every '+number(every,0)+' steps.':''}${next}`;
  }).join(' ');
}
async function chart(id,traces,{log=false,yRange=null,shapes=[],yTitle='Value'}={}){
  const forks=forkMarkers();
  const layout={paper_bgcolor:'#181e26',plot_bgcolor:'#181e26',font:{color:'#b8c5d5',size:11},
    margin:{t:24,r:16,b:85,l:75},hovermode:'closest',dragmode:'pan',
    shapes:[...forks.map(f=>({type:'line',xref:'x',x0:f.position,x1:f.position,yref:'paper',y0:0,y1:1,line:{color:'#65758b',width:1}})),...shapes],
    annotations:forks.map(f=>({xref:'x',x:f.position,yref:'paper',y:1,showarrow:false,yanchor:'bottom',
      text:'Fork · '+number(f.step,0),hovertext:esc(f.names.join(', ')),font:{size:9,color:'#9baabc'}})),
    uirevision:String(revision),
    xaxis:{title:{text:$('axis').value==='tokens'?'Training progress · targets (millions)':'Training progress · optimizer step'},gridcolor:'#293340',zeroline:false},
    yaxis:{title:{text:yTitle},tickformat:'.3g',type:log?'log':'linear',gridcolor:'#293340',zeroline:false},
    legend:{orientation:'h',y:-.25,font:{size:9}},showlegend:true};
  if($('follow').checked){
    layout.xaxis.range=progressRange();layout.xaxis.autorange=false;
    layout.yaxis.autorange=true;
    const ys=traces.filter(t=>t.yaxis!=='y2').flatMap(t=>t.y).filter(finite);
    if(ys.length&&ys.every(v=>v===ys[0])){
      const value=ys[0],pad=Math.abs(value)*.15||1;
      if(!log){layout.yaxis.range=[value-pad,value+pad];layout.yaxis.autorange=false;}
      else if(value>0){layout.yaxis.range=[Math.log10(value)-.15,Math.log10(value)+.15];layout.yaxis.autorange=false;}
    }
  }
  if(yRange){layout.yaxis.range=yRange;layout.yaxis.autorange=false;}
  const points=traces.reduce((sum,t)=>sum+t.y.length,0);
  if(points<2)layout.annotations.push({xref:'paper',yref:'paper',x:.5,y:.98,showarrow:false,
    text:points?'One recorded point · waiting for more measurements':'No measurements recorded for this channel',font:{size:11,color:'#9baabc'}});
  await Plotly.react(id,traces,layout,{responsive:true,scrollZoom:true,displaylogo:false,
    modeBarButtonsToRemove:['select2d','lasso2d'],toImageButtonOptions:{format:'svg',filename:id}});
  const element=$(id);
  if(!element.hideHover)element.hideHover=bindHover(element);
  element.hideHover();
}
async function parameterOverview(){
  const metric=$('parameter-metric').value,filter=$('parameter-filter').value;
  const log=$('parameter-log').checked,pooled=$('parameter-summary').value==='pooled',traces=[];
  plotData.forEach(run=>{
    const runIndex=run.colorIndex;
    const names=tensorNames(run.channels,metric,filter);
    for(const {group,rows} of summarizeTensors(run.records.stats,names,metric)){
      const color=runIndex*groups.length+groups.indexOf(group),visible=rows.filter(r=>finite(r[pooled?'pooled':'median']));
      if(!visible.length)continue;
      if(!pooled){
        // Keep the band pair adjacent for Plotly's tonexty fill. Preserve gaps.
        for(const [key,fill] of [['low',false],['high',true]])traces.push({
          x:rows.map(x),y:rows.map(r=>log&&!(r[key]>0)?null:r[key]),type:'scatter',mode:'lines',
          line:{width:0},fill:fill?'tonexty':'none',fillcolor:`rgba(${curveColor(run,color).slice(1).match(/../g).map(c=>parseInt(c,16)).join(',')},0.14)`,
          legendgroup:run.id+group,showlegend:false,hoverinfo:'skip'});
      }
      const displayRows=rows.map(r=>({...r,value:log&&!(r[pooled?'pooled':'median']>0)?null:r[pooled?'pooled':'median']}));
      const line=trace(run,displayRows,'value',group,color);
      // Retain missing measurements as gaps rather than joining across them.
      line.x=displayRows.map(x);line.y=displayRows.map(r=>r.value);line.customdata=displayRows.map(r=>r.step);
      line.meta.label=`${group} · ${metric} · ${pooled?'pooled RMS':'median'}`;
      line.legendgroup=run.id+group;traces.push(line);
    }
  });
  $('parameter-description').textContent=(pooled?
    (metric==='relative_update'?'Group update RMS / group weight RMS, pooling squared values by element count.':'Group RMS, pooling squared tensor RMS values by element count.'):
    'Lines show the median tensor; shading covers the 10th–90th percentiles across tensors in each group.')+
    (metric==='relative_update'?' Relative update = update RMS / weight RMS.':'')+
    (log?' Zero and undefined values are omitted on the log scale.':' Undefined values appear as gaps.')+
    ' Groups include matching recorded weights and biases; the filter applies to both views.';
  $('parameter-summary-chart').style.height=`${Math.max(360,250+Math.ceil(traces.filter(t=>t.showlegend!==false).length/3)*24)}px`;
  await chart('parameter-summary-chart',traces,{log,yTitle:metric});
  chooseOptions('parameter-run',data.map(run=>run.id),data[0]?.id);
  await parameterHeatmap(data.find(run=>run.id===$('parameter-run').value),metric,filter,log);
}
async function parameterHeatmap(run,metric,filter,log){
  const names=tensorNames(run.channels,metric,filter);
  const records=run.records.stats.filter(row=>names.some(name=>finite(row[`tensors.${name}.${metric}`])));
  const columns=sampleColumns(records),values=names.map(name=>columns.map(row=>row[`tensors.${name}.${metric}`]??null));
  const z=values.map(row=>row.map(v=>!finite(v)||log&&v<=0?null:log?Math.log10(v):v));
  // Share exact color stops between the heatmap and its compact HTML legend.
  const palette=log?['#440154','#482878','#3e4989','#31688e','#26828e','#1f9e89','#35b779','#6ece58','#b5de2b','#fde725']:
    ['#00224e','#123570','#3b496c','#575d6d','#707173','#8a8678','#a59c74','#c3b369','#e1cc55','#fee838'];
  const colorscale=palette.map((color,i)=>[i/(palette.length-1),color]);
  const id='parameter-heatmap',element=$(id);
  element.style.height=`${Math.max(300,names.length*20+110)}px`;
  const populated=z.flat().filter(finite);
  const low=populated.length?populated.reduce((a,b)=>Math.min(a,b)):0,high=populated.length?populated.reduce((a,b)=>Math.max(a,b)):1;
  const zmin=low===high?low-.5:low,zmax=low===high?high+.5:high;
  $('heatmap-scale').hidden=!populated.length;
  $('heatmap-scale-title').textContent=metric+(log?' · logarithmic color scale':' · linear color scale');
  $('heatmap-scale-gradient').style.background=`linear-gradient(to right,${palette.join(',')})`;
  $('heatmap-scale-ticks').replaceChildren(...Array.from({length:5},(_,i)=>{
    const tick=document.createElement('span'),value=zmin+(zmax-zmin)*i/4;
    tick.textContent=(log?10**value:value).toExponential(1);return tick;
  }));
  const layout={paper_bgcolor:'#181e26',plot_bgcolor:'#181e26',font:{color:'#b8c5d5',size:10},
    margin:{t:12,r:16,b:65,l:Math.min(360,Math.max(160,...names.map(n=>n.length*6)))},
    uirevision:String(revision)+run.id+metric+filter+log,dragmode:'pan',
    xaxis:{title:{text:$('axis').value==='tokens'?'Targets (millions)':'Optimizer step'},zeroline:false},
    yaxis:{autorange:'reversed',type:'category',tickmode:'array',tickvals:names,ticktext:names.map(esc)},
    annotations:populated.length?[]:[{xref:'paper',yref:'paper',x:.5,y:.5,showarrow:false,
      text:log&&columns.length?'No positive matching measurements · try linear scale':'No matching tensor measurements'}]};
  if($('follow').checked)layout.xaxis.range=progressRange();
  // Preserve numeric progress spacing; each column represents one recorded step.
  const heat={type:'heatmap',x:columns.map(x),y:names,z,colorscale,showscale:false,
    zmin,zmax,hoverongaps:false,
    customdata:values.map(row=>row.map((v,j)=>[v,columns[j].step])),
    hovertemplate:'%{y}<br>'+esc(metric)+': %{customdata[0]:.6g}<br>Step %{customdata[1]}<br>'+($('axis').value==='tokens'?'Targets (millions)':'Optimizer step')+': %{x:.6g}<extra></extra>'};
  await Plotly.react(id,[heat],layout,{responsive:true,scrollZoom:true,displaylogo:false,modeBarButtonsToRemove:['select2d','lasso2d']});
  $('parameter-heatmap-status').textContent=`${run.id} · ${names.length} tensors · ${records.length} recorded steps`+
    (columns.length<records.length?` · showing ${columns.length} evenly sampled steps (summary uses all records)`:'')+'.';
  if(!element.dataset.bound){
    element.on('plotly_click',event=>{
      const name=event.points[0]?.y;if(!name)return;
      if(fullscreenChart==='parameter-heatmap')closeFullscreen();
      $('tensor').value=name;$('tensor-metric').value=$('parameter-metric').value;
      revision++;poll();$('tensor-chart').scrollIntoView({behavior:'smooth',block:'center'});
    });
    element.on('plotly_relayout',e=>{if(!drawing&&Object.hasOwn(e,'xaxis.range[0]'))$('follow').checked=false;});
    element.dataset.bound='yes';
  }
}
function chooseOptions(id,values,preferred){
  const element=$(id),old=element.value,signature=values.join('\u0000');
  if(element.dataset.optionsSignature===signature)return;
  element.dataset.optionsSignature=signature;
  element.replaceChildren(...values.map(value=>{const option=document.createElement('option');option.value=value;option.textContent=value;return option;}));
  element.value=values.includes(old)?old:values.includes(preferred)?preferred:values[0]||'';
}
function diagnosticOptions(){
  const keys=[...new Set(data.flatMap(run=>run.channels))]
    .filter(k=>!['step','total_tokens','schema_version'].includes(k)).sort();
  const query=$('metric-filter').value.toLowerCase();
  chooseOptions('metric',keys.filter(k=>k.toLowerCase().includes(query)),'gradient_noise.noise_scale_tokens');
  const tensors=[...new Set(keys.filter(k=>k.startsWith('tensors.')).map(k=>k.slice(8,k.lastIndexOf('.'))))];
  chooseOptions('tensor',tensors,'token_embedding.weight');
  const key=$('metric').value;
  const explanations=[
    ['noise_scale_tokens','Estimated gradient-noise scale in tokens; available only when noise probes run.'],
    ['mean_pairwise_cosine','Gradient alignment across independent probe batches. Larger values mean more agreement.'],
    ['relative_update','Update RMS divided by weight RMS; near-zero weights may have no defined ratio.'],
    ['update_rms','RMS parameter change in the measured optimizer update.'],
    ['gradient_rms','RMS gradient for the selected parameter tensor.'],
    ['weight_rms','RMS parameter value at the statistics measurement.'],
    ['clipped_fraction','Fraction of optimizer updates clipped during the statistics interval.'],
    ['gradient_norm_max','Maximum pre-clipping gradient L2 norm since the preceding statistics record.'],
    ['gradient_norm_mean','Mean pre-clipping gradient L2 norm since the preceding statistics record.']
  ];
  $('metric-description').textContent=explanations.find(([suffix])=>key.endsWith(suffix))?.[1]||'A sampled diagnostic scalar. Its full path identifies the probe, component and measurement.';
}
function summary(){
  const run=data[0];if(!run)return;
  const combined=[...run.records.eval,...run.records.live].sort((a,b)=>a.step-b.step);
  const last=combined.at(-1)||{},evals=run.records.eval.filter(r=>finite(r.val_loss));
  const latestEval=evals.at(-1)||{},age=run.last_update?Math.max(0,run.now-run.last_update):null;
  const cards=[['Recorded step',number(last.step,0)],['Total targets',finite(last.total_tokens)?number(last.total_tokens/1e6)+'M':'—'],
    ['Wall tok/s',number(last.tokens_per_second,0)],['Latest validation',number(latestEval.val_loss,4)],
    ['Best retained validation',evals.length?number(Math.min(...evals.map(r=>r.val_loss)),4):'—'],
    ['Last metric write',age==null?'No rows yet':age<60?`${Math.floor(age)}s ago`:`${Math.floor(age/60)}m ago`]];
  $('summary').replaceChildren(...cards.map(([label,value])=>{const div=document.createElement('div');div.className='card';const small=document.createElement('small'),strong=document.createElement('strong');small.textContent=label;strong.textContent=value;div.append(small,strong);return div;}));
  $('description').textContent=run.metadata.description||'No recorded experiment description.';
  $('samples').textContent=run.samples||'No samples written yet.';
  $('metadata').textContent=JSON.stringify(run.metadata,null,2);
  const train=run.metadata.training_config||{};
  $('cadence').textContent=`Live scalars: ${run.records.live.length?'available': 'not yet available'}${run.live_every!=null?' · every '+run.live_every+' steps':''}. Evaluation every ${train.eval_every||'?'} steps. Diagnostics and validation appear only when measured. Recent records retained per file: ${run.retained_points}.`;
  const keys=new Set(data.map(r=>r.metadata.tokenizer_sha256));
  const caches=new Set(data.map(r=>JSON.stringify([r.metadata.data_config,r.metadata.token_cache?.val])));
  const warn=data.length>1&&(keys.size>1||caches.size>1);
  $('comparison-note').hidden=!warn;
  $('comparison-note').textContent='Selected runs have different tokenizer or data settings. Their loss values describe different evaluation setups.';
}
async function render(){
  plotData=branchRuns(data,$('branches').checked);branchStatus();
  $('content').hidden=!data.length;$('empty').hidden=!!data.length;if(!data.length)return;
  summary();diagnosticOptions();
  const tensorKey=`tensors.${$('tensor').value}.${$('tensor-metric').value}`;
  $('tensor').title=$('tensor').value;
  $('tensor-status').textContent=measurementStatus(tensorKey);
  $('diagnostic-status').textContent=measurementStatus($('metric').value);
  const losses=[],speeds=[],rates=[],gradients=[],clipping=[],thresholds=[],tensors=[],diagnostics=[];
  plotData.forEach(run=>{
    const i=run.colorIndex;
    const live=run.records.live,evals=run.records.eval,stats=run.records.stats,scalar=live.length?live:evals;
    losses.push(trace(run,scalar,'train_loss','train',i*2,{smooth:true}),trace(run,evals,'val_loss','validation',i*2+1));
    const interval=[];for(let j=1;j<scalar.length;j++){const a=scalar[j-1],b=scalar[j],dt=b.elapsed_seconds-a.elapsed_seconds,dn=b.total_tokens-a.total_tokens;if(dt>0&&dn>0)interval.push({...b,interval_tps:dn/dt});}
    speeds.push(trace(run,interval,'interval_tps','interval',i*2),trace(run,scalar,'tokens_per_second','wall average',i*2+1));
    rates.push(trace(run,scalar.filter(r=>r.learning_rate>0),'learning_rate','LR',i));
    gradients.push(trace(run,live,'gradient_norm','pre-clip norm',i*3),trace(run,stats,'interval.gradient_norm_mean','interval mean norm',i*3+1));
    const clipRows=clipScaleIntervals(live,stats,run.metadata.statistics_config?.every||500,run.metadata.start_step||0);
    const clipColor=curveColor(run,i*3+2);
    for(const [key,fill] of [['low',false],['high',true]])clipping.push({
      x:clipRows.map(x),y:clipRows.map(r=>r[key]),type:'scatter',mode:'lines',line:{width:0},
      fill:fill?'tonexty':'none',fillcolor:`rgba(${clipColor.slice(1).match(/../g).map(c=>parseInt(c,16)).join(',')},0.18)`,
      legendgroup:run.id+'clip-scale',showlegend:false,hoverinfo:'skip'});
    const median=trace(run,clipRows,'median','median clip scale',i*3+2,{gaps:true});
    median.line.width=2.4;median.legendgroup=run.id+'clip-scale';
    median.text=clipRows.map(r=>`${r.count} logged sample${r.count===1?'':'s'} in steps (${r.start}, ${r.step}]${r.partial?' · partial interval':''}\nBand: 10–90% of logged clip scales`);
    const raw=trace(run,live,'clip_scale','raw sampled clip scale',16+i);
    raw.visible='legendonly';
    clipping.push(median,trace(run,stats,'interval.clipped_fraction','fraction clipped',i*3+1),raw);
    const threshold=run.metadata.training_config?.grad_clip;
    if(finite(threshold)&&threshold>0){
      const positions=Object.values(run.records).flatMap(rows=>rows.map(x)).filter(finite);
      const span=$('branches').checked&&positions.length?{xref:'x',x0:Math.min(...positions),x1:Math.max(...positions)}:{xref:'paper',x0:0,x1:1};
      thresholds.push({type:'line',...span,yref:'y',y0:threshold,y1:threshold,
        line:{color:curveColor(run,i*3+2),width:1.5},showlegend:true,
        name:esc(`${run.id.replace('gpt-mlx-','').replace('-qwen-multilingual-2b','')} · clipping threshold (${threshold})`)});
    }
    tensors.push(trace(run,stats,`tensors.${$('tensor').value}.${$('tensor-metric').value}`,$('tensor-metric').value,i));
    diagnostics.push(trace(run,stats,$('metric').value,$('metric').value,i));
  });
  drawing=true;
  try{await Promise.all([parameterOverview(),chart('loss',losses,{log:$('logloss').checked,yTitle:'Loss'}),chart('speed',speeds,{yTitle:'Target tokens / second'}),chart('lr',rates,{log:true,yTitle:'Learning rate'}),chart('gradient',gradients,{shapes:thresholds,yTitle:'Pre-clip gradient L2 norm'}),chart('clipping',clipping,{yRange:[0,1.05],yTitle:'Clip scale / fraction clipped'}),chart('tensor-chart',tensors,{yTitle:$('tensor-metric').value}),chart('diagnostic',diagnostics,{yTitle:$('metric').value.split('.').at(-1)})]);}
  finally{drawing=false;}
}
async function poll(){
  if(busy||paused)return;busy=true;
  try{if(!window.Plotly)throw Error('Plotly unavailable; install the monitoring extra');
    const channels=[$('metric').value,`tensors.${$('tensor').value}.${$('tensor-metric').value}`].filter(Boolean);
    const result=await Promise.all(selected.map(id=>{const q=new URLSearchParams({id,tensor_metric:$('parameter-metric').value,ancestors:$('branches').checked?'1':'0'});channels.forEach(c=>q.append('channel',c));return api('/api/run?'+q);}));
    data=result;await render();$('connection').textContent='Watching · refreshed '+new Date().toLocaleTimeString();$('connection').style.color='';
  }catch(error){$('connection').textContent=error.message;$('connection').style.color='#f4bd7b';}
  finally{busy=false;}
}
$('search').oninput=runList;
$('refresh').onclick=()=>discover().then(poll).catch(e=>$('connection').textContent=e.message);
$('pause').onclick=()=>{paused=!paused;$('pause').textContent=paused?'Resume':'Pause';if(paused)$('connection').textContent='Paused';else poll();};
for(const id of ['axis','smooth','logloss'])$(id).onchange=()=>{revision++;render();};
for(const id of ['tensor','tensor-metric','metric'])$(id).onchange=()=>{revision++;poll();};
$('parameter-metric').onchange=()=>{revision++;poll();};
$('branches').onchange=()=>{revision++;poll();};
for(const id of ['parameter-summary','parameter-log','parameter-run'])$(id).onchange=()=>{revision++;render();};
$('parameter-filter').oninput=()=>{revision++;render();};
$('metric-filter').oninput=()=>{diagnosticOptions();render();};
$('reset').onclick=()=>{revision++;$('follow').checked=true;render();};
$('follow').onchange=()=>{revision++;render();};
$('export').onclick=()=>{const blob=new Blob([JSON.stringify(data,null,2)],{type:'application/json'}),url=URL.createObjectURL(blob),a=document.createElement('a');a.href=url;a.download='training-monitor.json';a.click();URL.revokeObjectURL(url);};
new ResizeObserver(()=>{for(const id of chartIDs)if($(id).data)Plotly.Plots.resize($(id));}).observe(document.querySelector('main'));
await discover().then(poll).catch(e=>$('connection').textContent=e.message);
setInterval(poll,2000);setInterval(()=>discover().catch(()=>{}),15000);
