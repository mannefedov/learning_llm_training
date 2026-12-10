import fs from 'node:fs';
import assert from 'node:assert/strict';
class Element {
 constructor(tag='div'){this.tag=tag;this.value='';this.checked=false;this.dataset={};this.style={};this.children=[];this.attributes={};
  const classes=new Set();this.classList={add:name=>classes.add(name),remove:name=>classes.delete(name),contains:name=>classes.has(name)};}
 replaceChildren(...children){this.children=children;if(this.tag==='select'&&!children.some(c=>c.value===this.value))this.value=children[0]?.value||'';}
 append(...children){this.children.push(...children);}
 on(event,callback){this[event]=callback;}
 scrollIntoView(){this.scrolled=true;}
 getBoundingClientRect(){return {height:348};}
 setAttribute(key,value){this.attributes[key]=value;}
 removeAttribute(key){delete this.attributes[key];}
 focus(){document.activeElement=this;}
 querySelectorAll(){return this.id?.endsWith('-stage')?[el(this.id.replace('-stage','-fullscreen'))]:[];}
}
const selectIDs=['axis','smooth','tensor','tensor-metric','metric','parameter-metric','parameter-summary','parameter-run'];
const ids=new Map();
const el=id=>{if(!ids.has(id)){const element=new Element(selectIDs.includes(id)?'select':'div');element.id=id;ids.set(id,element);}return ids.get(id);};
el('branches').checked=true;el('tensor').value='embedding';el('axis').value='tokens';el('smooth').value='0.1';el('tensor-metric').value='update_rms';el('follow').checked=true;
el('parameter-metric').value='relative_update';el('parameter-summary').value='median';el('parameter-log').checked=true;
const documentEvents={};
globalThis.document={getElementById:el,createElement:tag=>new Element(tag),querySelector:()=>el('main'),body:new Element(),
 addEventListener:(name,fn)=>{documentEvents[name]=fn;}};
globalThis.requestAnimationFrame=fn=>fn();
globalThis.location={search:''};globalThis.history={replaceState(){}};
globalThis.window=globalThis;
globalThis.ResizeObserver=class{observe(){}};
const timers=[];globalThis.setInterval=fn=>timers.push(fn);
let requests=0;
let branchFixture=false;
const statsRows=[{step:10,total_tokens:1000000,'interval.gradient_norm_mean':1,'interval.clipped_fraction':.75,'tensors.embedding.update_rms':9.56e-7,
 'tensors.embedding.relative_update':.01,'tensors.embedding.weight_rms':.0000956,'tensors.embedding.elements':100,
 'tensors.blocks.0.attention.qkv.weight.relative_update':.02,'tensors.blocks.0.attention.qkv.weight.elements':100,
 'tensors.blocks.0.attention.qkv.weight.weight_rms':.1,'tensors.blocks.0.attention.qkv.weight.update_rms':.002}];
globalThis.fetch=async url=>({ok:true,json:async()=>{
 if(url==='/api/runs')return [{id:'fixture',status:'running',started_at:'today',parameters:100}];
 requests++;const result={id:'fixture',metadata:{description:'fixture intent',training_config:{eval_every:10,grad_clip:1},statistics_config:{every:500}},
  channels:Object.keys(statsRows[0]).filter(k=>k!=='total_tokens'),last_update:1,now:2,retained_points:100,
  records:{eval:[{step:10,total_tokens:1000000,val_loss:4}],live:[{step:1,total_tokens:100000,train_loss:5,elapsed_seconds:1,tokens_per_second:100000,gradient_norm:2,clip_scale:.5},{step:10,total_tokens:1000000,train_loss:4,elapsed_seconds:10,tokens_per_second:100000}],
   stats:statsRows},samples:'literal sample'};
 if(branchFixture){
  result.lineage={parent_id:'parent',parent_available:true,fork_step:1,fork_tokens:100000};
  result.ancestors=[{id:'parent',metadata:{training_config:{grad_clip:1}},channels:result.channels,
    records:{eval:[{step:1,total_tokens:100000,val_loss:5}],stats:[],
      live:[{step:0,total_tokens:0,train_loss:6},{step:1,total_tokens:100000,train_loss:5}]}}];
 }
 return result;
}});
const plots=new Map();
const relayouts=[];
const resized=[];
globalThis.Plotly={react:async(id,traces,layout)=>{plots.set(id,{traces,layout});el(id).data=traces;},
 relayout:async(id,update)=>{relayouts.push({id,update});},Plots:{resize:element=>resized.push(element.id)}};
const moduleURL='data:text/javascript;base64,'+Buffer.from(fs.readFileSync('src/llm_training/monitoring/static/parameters.mjs')).toString('base64');
const branchURL='data:text/javascript;base64,'+Buffer.from(fs.readFileSync('src/llm_training/monitoring/static/branches.mjs')).toString('base64');
const source=fs.readFileSync('src/llm_training/monitoring/static/app.js','utf8').replace("'./parameters.mjs'",JSON.stringify(moduleURL)).replace("'./branches.mjs'",JSON.stringify(branchURL));
await import('data:text/javascript;base64,'+Buffer.from(source).toString('base64'));
assert.equal(plots.size,9);
const gradientRevision=plots.get('gradient').layout.uirevision;
el('gradient-fullscreen').onclick();
assert.equal(el('gradient-shell').classList.contains('is-fullscreen'),true);
assert.equal(el('gradient-shell').style.height,'348px');
assert.equal(el('gradient-stage').attributes.role,'dialog');
assert.equal(document.body.classList.contains('graph-fullscreen-open'),true);
assert.equal(resized.at(-1),'gradient');
assert.equal(el('gradient-fullscreen').attributes['aria-expanded'],'true');
let trapped=false;
documentEvents.keydown({key:'Tab',shiftKey:true,preventDefault(){trapped=true;}});
assert.equal(trapped,true);
await timers[0](); // Refresh must keep expanded state and existing zoom revision.
assert.equal(el('gradient-shell').classList.contains('is-fullscreen'),true);
assert.equal(plots.get('gradient').layout.uirevision,gradientRevision);
let prevented=false;
documentEvents.keydown({key:'Escape',preventDefault(){prevented=true;}});
assert.equal(prevented,true);
assert.equal(el('gradient-shell').classList.contains('is-fullscreen'),false);
assert.equal(el('gradient-shell').style.height,'');
assert.equal(el('gradient-stage').attributes.role,undefined);
assert.equal(el('gradient-fullscreen').attributes['aria-expanded'],'false');
assert.equal(document.body.classList.contains('graph-fullscreen-open'),false);
el('parameter-heatmap-fullscreen').onclick();
assert.equal(el('parameter-heatmap-shell').classList.contains('is-fullscreen'),true);
assert.equal(resized.at(-1),'parameter-heatmap');
el('parameter-heatmap-fullscreen').onclick();
assert.equal(el('parameter-heatmap-shell').classList.contains('is-fullscreen'),false);
assert.equal(plots.get('gradient').layout.yaxis2,undefined);
assert.equal(plots.get('gradient').traces.length,2);
assert.equal(plots.get('gradient').layout.shapes[0].y0,1);
const clippingLines=plots.get('clipping').traces.filter(t=>t.showlegend!==false);
assert.equal(clippingLines.find(t=>t.meta.label==='median clip scale').y[0],.5);
assert.match(clippingLines.find(t=>t.meta.label==='median clip scale').text[0],/1 logged sample/);
assert.equal(clippingLines.find(t=>t.meta.label==='fraction clipped').y[0],.75);
assert.equal(clippingLines.find(t=>t.meta.label==='raw sampled clip scale').visible,'legendonly');
assert.ok(plots.get('clipping').traces.some(t=>t.fill==='tonexty'));
assert.deepEqual(plots.get('clipping').layout.yaxis.range,[0,1.05]);
assert.deepEqual(plots.get('clipping').layout.xaxis.range,plots.get('gradient').layout.xaxis.range);
el('gradient').plotly_relayout({'xaxis.range[0]':.2,'xaxis.range[1]':.8});
await new Promise(resolve=>setImmediate(resolve));
assert.deepEqual(relayouts.at(-1),{id:'clipping',update:{'xaxis.range[0]':.2,'xaxis.range[1]':.8}});
el('clipping').plotly_relayout({'xaxis.autorange':true});
await new Promise(resolve=>setImmediate(resolve));
assert.deepEqual(relayouts.at(-1),{id:'gradient',update:{'xaxis.autorange':true}});
el('follow').checked=true;
for(const id of ['loss','speed','gradient','clipping','parameter-summary-chart']){
 const lines=plots.get(id).traces.filter(t=>t.showlegend!==false);
 assert.ok(lines.every(t=>t.line.dash==='solid'));
 assert.equal(new Set(lines.map(t=>t.line.color)).size,lines.length);
}
const html=fs.readFileSync('src/llm_training/monitoring/static/index.html','utf8');
assert.equal([...html.matchAll(/class="fullscreen-button"/g)].length,9);
const helpIDs=[...html.matchAll(/aria-describedby="(help-[^"]+)"/g)].map(m=>m[1]);
assert.equal(helpIDs.length,9);
assert.equal(new Set(helpIDs).size,9);
for(const id of helpIDs)assert.ok(html.includes(`id="${id}" class="graph-help" role="tooltip"`));
const {tensorGroup,quantile,tensorNames,summarizeTensors,sampleColumns,clipScaleIntervals}=await import(moduleURL);
const {branchRuns,continuationPoints}=await import(branchURL);
const ancestor={id:'p',records:{eval:[{step:0,total_tokens:0,val_loss:6},{step:10,total_tokens:100,val_loss:5}],live:[],stats:[]}};
const first={id:'a',lineage:{parent_id:'p',fork_step:10},ancestors:[ancestor],records:{eval:[],live:[],stats:[]}};
const second={id:'b',lineage:{parent_id:'p',fork_step:20},ancestors:[{...ancestor,records:{...ancestor.records,eval:[...ancestor.records.eval,{step:20,total_tokens:200,val_loss:4}]}}],records:{eval:[],live:[],stats:[]}};
const assembled=branchRuns([first,second],true);
assert.equal(assembled.filter(r=>r.id==='p').length,1);
assert.deepEqual(assembled[0].records.eval.map(r=>r.step),[0,10,20]);
assert.equal(assembled[0].ancestor,true);
assert.equal(branchRuns([ancestor,first],true).find(r=>r.id==='p').ancestor,false);
assert.equal(continuationPoints(first,[{step:11,val_loss:4.9}], 'val_loss',assembled).rows[0].step,10);
assert.equal(continuationPoints({...first,lineage:{parent_id:'p',fork_step:15}},[{step:16,val_loss:4.9}], 'val_loss',assembled).rows.length,1);
assert.equal(continuationPoints(first,[{step:10,val_loss:5.1}], 'val_loss',assembled).rows[0].val_loss,5.1);
const clipSummary=clipScaleIntervals([
 {step:1,total_tokens:10,clip_scale:.8},{step:5,total_tokens:50,clip_scale:.4},
 {step:10,total_tokens:100,clip_scale:.6},{step:15,total_tokens:150,clip_scale:.2},
 {step:25,total_tokens:250,clip_scale:1}],
 [0,1,10,12,20].map(step=>({step,total_tokens:step*10})));
assert.deepEqual(clipSummary.map(r=>r.count),[1,2,0,1,1]);
assert.equal(clipSummary[1].median,.5);
assert.ok(Math.abs(clipSummary[1].low-.42)<1e-12);
assert.ok(Math.abs(clipSummary[1].high-.58)<1e-12);
assert.equal(clipSummary[2].median,null);
assert.equal(clipSummary.at(-1).partial,true);
assert.equal(clipSummary.at(-1).total_tokens,250);
assert.equal(clipScaleIntervals([{step:20,clip_scale:.1},{step:25,clip_scale:.8}],[],500,20)[0].median,.8);
assert.deepEqual(clipScaleIntervals([{step:1,clip_scale:null}],[]),[]);
assert.equal(tensorGroup('blocks.0.attention_norm.weight'),'Normalization');
assert.equal(tensorGroup('blocks.0.mlp.layers.0.weight'),'MLP / experts');
assert.equal(tensorGroup('blocks.0.moe.router.weight'),'Router');
assert.equal(quantile([1,3],.5),2);
assert.equal(quantile([],.5),null);
assert.deepEqual(tensorNames(['tensors.blocks.10.weight.update_rms','tensors.blocks.2.weight.update_rms'],'update_rms'),['blocks.2.weight','blocks.10.weight']);
const pooling=[{step:1,total_tokens:1,'tensors.a.update_rms':2,'tensors.a.weight_rms':4,'tensors.a.elements':1,'tensors.a.relative_update':.5,
 'tensors.b.update_rms':4,'tensors.b.weight_rms':2,'tensors.b.elements':3,'tensors.b.relative_update':2}];
const pooled=summarizeTensors(pooling,['a','b'],'relative_update')[0].rows[0];
assert.equal(pooled.median,1.25);
assert.equal(pooled.pooled,Math.sqrt(52/28));
assert.equal(summarizeTensors(pooling,['a','b'],'update_rms')[0].rows[0].pooled,Math.sqrt(13));
assert.equal(summarizeTensors([{}],['a'],'relative_update')[0].rows[0].pooled,null);
assert.deepEqual(sampleColumns([0,1,2,3,4],3),[0,2,4]);
const heatmap=plots.get('parameter-heatmap').traces[0];
assert.equal(heatmap.z[0][0],Math.log10(.02));
assert.equal(heatmap.customdata[0][0][0],.02);
assert.equal(heatmap.showscale,false);
assert.equal(el('heatmap-scale').hidden,false);
assert.match(el('heatmap-scale-title').textContent,/logarithmic/);
assert.equal(el('heatmap-scale-ticks').children.length,5);
assert.equal(Number(el('heatmap-scale-ticks').children[0].textContent),.01);
assert.equal(Number(el('heatmap-scale-ticks').children[4].textContent),.02);
assert.ok(el('heatmap-scale-gradient').style.background.includes(heatmap.colorscale[0][1]));
assert.ok(plots.get('parameter-summary-chart').traces.some(t=>t.fill==='tonexty'));
assert.equal(plots.get('parameter-summary-chart').layout.yaxis.type,'log');
assert.equal(el('description').textContent,'fixture intent');
assert.equal(plots.get('loss').traces[1].y[0],4);
assert.equal(plots.get('speed').traces[0].y[0],100000);
assert.equal(plots.get('loss').traces[0].x.at(-1),1);
const lossTrace=plots.get('loss').traces[0];
assert.equal(lossTrace.hoverinfo,'none');
el('loss').clientWidth=800;el('loss').clientHeight=310;
el('loss').plotly_hover({points:[{data:lossTrace,pointNumber:1,x:1,y:4.9,
 xaxis:{_offset:75,d2p:()=>300},yaxis:{_offset:24,d2p:()=>120}}]});
const [hoverPoint,tooltip]=el('loss').children.slice(-2);
assert.equal(hoverPoint.hidden,false);
assert.equal(hoverPoint.style.left,'375px');
assert.equal(hoverPoint.style.top,'144px');
assert.match(tooltip.textContent,/train \(EMA α=0.1\): 4.90000/);
assert.match(tooltip.textContent,/Targets: 1M · Step 10/);
el('loss').plotly_unhover();
assert.equal(hoverPoint.hidden,true);assert.equal(tooltip.hidden,true);
assert.match(plots.get('tensor-chart').layout.xaxis.title.text,/Training progress/);
assert.ok(plots.get('tensor-chart').layout.xaxis.range[0]>=0);
assert.ok(plots.get('tensor-chart').layout.yaxis.range[1]<2e-6);
assert.equal(plots.get('tensor-chart').layout.yaxis.tickformat,'.3g');
assert.match(el('tensor-status').textContent,/1 measurement; waiting for a second point/);
assert.match(el('tensor-status').textContent,/step 500/);
statsRows.push({step:500,total_tokens:10000000,'interval.gradient_norm_mean':2,'tensors.embedding.update_rms':1.2e-6});
await timers[0]();
assert.match(el('tensor-status').textContent,/2 measurements/);
assert.equal(plots.get('tensor-chart').traces[0].mode,'lines+markers');
const uiRevision=plots.get('loss').layout.uirevision;
el('loss').plotly_relayout({'xaxis.range[0]':.1});
assert.equal(el('follow').checked,false);
await timers[0]();
assert.equal(plots.get('loss').layout.uirevision,uiRevision);
assert.equal(plots.get('loss').layout.xaxis.autorange,undefined);
el('parameter-heatmap-fullscreen').onclick();
el('parameter-heatmap').plotly_click({points:[{y:'blocks.0.attention.qkv.weight'}]});
// Click starts an asynchronous poll; wait for its rendering to finish.
await new Promise(resolve=>setImmediate(resolve));
assert.equal(el('tensor').value,'blocks.0.attention.qkv.weight');
assert.equal(el('tensor-metric').value,'relative_update');
assert.equal(el('tensor-chart').scrolled,true);
assert.equal(el('parameter-heatmap-shell').classList.contains('is-fullscreen'),false);
assert.equal(plots.get('tensor-chart').traces[0].y[0],.02);
el('parameter-summary').value='pooled';el('parameter-summary').onchange();
await new Promise(resolve=>setImmediate(resolve));
assert.ok(plots.get('parameter-summary-chart').traces.every(t=>!t.fill));
assert.ok(Math.abs(plots.get('parameter-summary-chart').traces.find(t=>t.meta.label.startsWith('Attention')).y[0]-.02)<1e-12);
el('parameter-filter').value='no-such-tensor';el('parameter-filter').oninput();
await new Promise(resolve=>setImmediate(resolve));
assert.deepEqual(plots.get('parameter-heatmap').traces[0].y,[]);
assert.match(plots.get('parameter-heatmap').layout.annotations[0].text,/No matching/);
assert.equal(el('heatmap-scale').hidden,true);
el('parameter-filter').value='';el('parameter-filter').oninput();
await new Promise(resolve=>setImmediate(resolve));
branchFixture=true;await timers[0]();
const branchLosses=plots.get('loss').traces;
assert.equal(branchLosses.length,4);
assert.equal(branchLosses[0].line.color,'#a4a4b9');
assert.equal(branchLosses[2].y[0],branchLosses[0].y.at(-1));
assert.equal(branchLosses[3].x[0],.1); // Actual parent validation measurement at fork.
assert.equal(plots.get('loss').layout.shapes[0].x0,.1);
assert.match(el('branch-status').textContent,/parent → fixture/);
el('branches').checked=false;el('branches').onchange();
await new Promise(resolve=>setImmediate(resolve));
assert.equal(plots.get('loss').traces.length,2);
assert.equal(plots.get('loss').layout.shapes.length,0);
const before=requests;el('pause').onclick();await timers[0]();assert.equal(requests,before);
console.log('Client checks passed: nine plots, separate clipping, thresholds, linked progress axes, aggregation, hover, zoom/follow, and pause.');
