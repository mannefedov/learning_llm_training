// Pure reductions over recorded scalars; no model weights are loaded.
export const groups = ['Embeddings', 'Attention', 'MLP / experts', 'Normalization', 'Router', 'Other'];
export function tensorGroup(name) {
  if (/norm/i.test(name)) return 'Normalization';
  if (/embedding|embed_tokens|\bwte\b|\bwpe\b/.test(name)) return 'Embeddings';
  if (/router|routing/.test(name)) return 'Router';
  if (/attention|\battn\b/.test(name)) return 'Attention';
  if (/mlp|feed_forward|experts/.test(name)) return 'MLP / experts';
  return 'Other';
}
export function tensorNames(channels, metric, filter='') {
  const suffix='.'+metric, query=filter.toLowerCase();
  return channels.filter(k=>k.startsWith('tensors.')&&k.endsWith(suffix))
    .map(k=>k.slice(8,-suffix.length)).filter(k=>k.toLowerCase().includes(query))
    .sort((a,b)=>a.localeCompare(b,undefined,{numeric:true}));
}
export function quantile(sorted, q) {
  if(!sorted.length)return null;
  const position=(sorted.length-1)*q,low=Math.floor(position),fraction=position-low;
  return sorted[low]+fraction*(sorted[Math.min(low+1,sorted.length-1)]-sorted[low]);
}
export function clipScaleIntervals(live, stats, every=500, startStep=0) {
  const samples=live.filter(r=>Number.isFinite(r.clip_scale)&&Number.isFinite(r.step)).sort((a,b)=>a.step-b.step);
  if(!samples.length)return [];
  const last=samples.at(-1),byStep=new Map(stats.filter(r=>r.step>startStep&&r.step<=last.step).map(r=>[r.step,r]));
  // Prefer actual statistics boundaries. Runs without statistics use fixed windows.
  if(!byStep.size){
    for(let step=startStep+every;step<=last.step;step+=every){
      const sample=samples.find(r=>r.step>=step);
      if(sample)byStep.set(sample.step,sample);
    }
  }
  if(!byStep.has(last.step))byStep.set(last.step,{...last,partial:true});
  let cursor=0,previous=startStep;
  return [...byStep.values()].sort((a,b)=>a.step-b.step).map(end=>{
    const values=[];
    while(cursor<samples.length&&samples[cursor].step<=end.step){
      if(samples[cursor].step>previous)values.push(samples[cursor].clip_scale);
      cursor++;
    }
    values.sort((a,b)=>a-b);
    const result={step:end.step,total_tokens:end.total_tokens,start:previous,partial:!!end.partial,
      count:values.length,median:quantile(values,.5),low:quantile(values,.1),high:quantile(values,.9)};
    previous=end.step;return result;
  });
}
export function summarizeTensors(records, names, metric) {
  const byGroup=new Map(groups.map(group=>[group,names.filter(name=>tensorGroup(name)===group)]));
  return [...byGroup].filter(([,names])=>names.length).map(([group,names])=>({group,rows:records.map(row=>{
    const values=names.map(name=>row[`tensors.${name}.${metric}`]).filter(Number.isFinite).sort((a,b)=>a-b);
    // Pool sums of squares by element count, rather than averaging tensor RMSs.
    let numerator=0,denominator=0;
    for(const name of names){
      const prefix=`tensors.${name}.`,n=row[prefix+'elements'];
      const value=row[prefix+(metric==='relative_update'?'update_rms':metric)];
      const weight=row[prefix+'weight_rms'];
      if(!(n>0)||!Number.isFinite(value))continue;
      if(metric==='relative_update'&&(!Number.isFinite(weight)||weight<=0))continue;
      numerator+=n*value**2;
      denominator+=metric==='relative_update'?n*weight**2:n;
    }
    return {step:row.step,total_tokens:row.total_tokens,median:quantile(values,.5),low:quantile(values,.1),high:quantile(values,.9),
      pooled:denominator>0?Math.sqrt(numerator/denominator):null,count:values.length};
  })}));
}
export function sampleColumns(records, limit=250) {
  if(records.length<=limit)return records;
  return Array.from({length:limit},(_,i)=>records[Math.round(i*(records.length-1)/(limit-1))]);
}
