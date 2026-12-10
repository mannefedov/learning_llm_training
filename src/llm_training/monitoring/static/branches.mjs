// Assemble shared history once; selected runs always retain their own full data.
export function branchRuns(selected, enabled) {
  const runs=new Map(selected.map((run,i)=>[run.id,{...run,ancestor:false,colorIndex:i}]));
  if(enabled)for(const child of selected)for(const parent of child.ancestors||[]){
    const existing=runs.get(parent.id);
    if(existing&&!existing.ancestor)continue;
    if(!existing){runs.set(parent.id,{...parent,ancestor:true,colorIndex:0});continue;}
    for(const channel of Object.keys(parent.records)){
      const rows=new Map(existing.records[channel].map(row=>[row.step,row]));
      for(const row of parent.records[channel])rows.set(row.step,row);
      existing.records={...existing.records,[channel]:[...rows.values()].sort((a,b)=>a.step-b.step)};
    }
  }
  return [...runs.values()].sort((a,b)=>Number(b.ancestor)-Number(a.ancestor));
}
export function parentMeasurements(run, allRuns, key, visited=new Set()) {
  if(visited.has(run.id))return [];
  visited.add(run.id);
  const relation=run.lineage,parent=relation&&allRuns.find(r=>r.id===relation.parent_id);
  if(!parent)return [];
  const prefix=parentMeasurements(parent,allRuns,key,visited).filter(r=>r.step<=relation.fork_step);
  const channels=['train_loss','learning_rate','tokens_per_second'].includes(key)?
    [parent.records.live.length?parent.records.live:parent.records.eval]:key==='val_loss'?[parent.records.eval]:Object.values(parent.records);
  const own=channels.flat().filter(r=>r.step<=relation.fork_step&&Number.isFinite(r[key]));
  const rows=new Map([...prefix,...own].map(r=>[r.step,r]));
  return [...rows.values()].sort((a,b)=>a.step-b.step);
}
export function continuationPoints(run, records, key, allRuns) {
  const history=parentMeasurements(run,allRuns,key),fork=run.lineage?.fork_step;
  // Connect using a measured value at the exact fork. Never invent or interpolate
  // a missing checkpoint measurement. Preserve a child's own initial measurement.
  const anchor=history.find(r=>r.step===fork);
  const rows=anchor&&!records.some(r=>r.step<=fork&&Number.isFinite(r[key]))?[anchor,...records]:records;
  const measured=new Set(rows.filter(r=>Number.isFinite(r[key])).map(r=>r.step));
  return {rows,history:history.filter(r=>!measured.has(r.step))};
}
