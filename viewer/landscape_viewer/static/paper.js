'use strict';

// Paper-specific controls are persisted as part of the existing saved view.
// Everything scientific comes from the prepared catalogue, including pair IDs.
const paperAxes=['m1','m2'];
const paperAxisName={m1:'m₁',m2:'m₂'};
function paperFamilyKey(axis,row){return axis+':'+row.id;}
function paperSelection(field,item,visible,defaultsForList){
  const opts=view.paper;
  const current=new Set(opts[field]??defaultsForList);
  if(visible)current.add(item);else current.delete(item);
  opts[field]=[...current];
}
function paperChanged(){if(!$('paperPreviewImage').hidden)$('paperStale').hidden=false;}
function paperChecked(text,checked,onchange){
  const label=document.createElement('label');label.className='check';
  const input=document.createElement('input');input.type='checkbox';input.checked=checked;
  input.onchange=()=>onchange(input.checked);
  label.append(input,document.createTextNode(' '+text));return label;
}
function paperNote(box,message){
  const p=document.createElement('p');p.className='help';p.textContent=message;box.append(p);
}
function paperGroup(box,title){
  const section=document.createElement('div'),h=document.createElement('h4');
  h.textContent=title;section.append(h);box.append(section);return section;
}
function paperLists(){
  const cap=dataset?.paper||{}, families=[],pairs=[];
  paperAxes.forEach(axis=>{
    (cap.marginals?.[axis]||[]).forEach(r=>families.push({...r,axis,key:paperFamilyKey(axis,r)}));
    (cap.pairs?.[axis]||[]).forEach(r=>pairs.push({...r,axis}));
  });
  return {families,pairs,projectionKeys:Object.keys(cap.projections||{}).filter(k=>paperAxes.some(a=>cap.projections[k]?.[a]))};
}
function paperControls(){
  const opts=view?.paper;
  const cap=dataset?.paper;
  const available=Boolean(opts&&cap&&!cap.unavailable&&!cap.error);
  $('paperControls').disabled=!available;
  $('paperHint').hidden=available;
  $('paperHint').textContent=dataset?(cap?.unavailable||cap?.error||'No paper catalogue is available for these results.'):'Open a catalogue to make a paper figure.';
  if(!available)return;
  const lists=paperLists(),anyAxis=opts.m1||opts.m2;
  const enabledFamilies=lists.families.filter(r=>opts[r.axis]);
  const fieldDisabled={
    marginal_band:!anyAxis, markers:!enabledFamilies.length,
    marker_intervals:!enabledFamilies.length||!opts.markers,
    projections:!anyAxis||!lists.projectionKeys.length,
    projection_band:!anyAxis||!opts.projections||!lists.projectionKeys.length,
    extents:!anyAxis||!lists.pairs.length, metrics:!anyAxis||!lists.pairs.length,
    metric_intervals:!anyAxis||!opts.metrics||!lists.pairs.length,
  };
  all('[data-paper]').forEach(el=>{
    el.checked=!!opts[el.dataset.paper];el.disabled=!!fieldDisabled[el.dataset.paper];
  });
  paperFamilyControls(lists);
  paperProfileControls(lists);
  paperPairControls(lists);
  paperOffsetTargets(lists);
}
function paperFamilyControls(lists){
  const box=$('paperFamilies'),opts=view.paper;box.replaceChildren();
  for(const axis of paperAxes){
    const section=paperGroup(box,paperAxisName[axis]);
    if(!opts[axis]){paperNote(section,'Marginal panel hidden.');continue;}
    const local=lists.families.filter(r=>r.axis===axis);
    if(!local.length){paperNote(section,'No independent catalogue supplied for this axis.');continue;}
    for(const r of local){
      const row=document.createElement('div');row.className='paper-family';
      const label=paperChecked(r.id+(r.kind?' · '+r.kind:''),opts.families===null||opts.families===undefined||opts.families.includes(r.key),on=>{
        paperSelection('families',r.key,on,lists.families.map(f=>f.key));
        paperPairControls(lists);paperOffsetTargets(lists);paperChanged();
      });
      const input=document.createElement('input');input.type='text';input.maxLength=200;input.placeholder=r.id;
      input.setAttribute('aria-label','Plot label for '+paperAxisName[axis]+' '+r.id);
      input.value=opts.family_labels?.[r.key]||'';
      input.oninput=()=>{
        opts.family_labels??={};
        if(input.value.trim())opts.family_labels[r.key]=input.value.trim();else delete opts.family_labels[r.key];
        paperPairControls(lists);paperOffsetTargets(lists);paperChanged();
      };
      row.append(label,input);section.append(row);
    }
  }
}
function paperProfileControls(lists){
  const box=$('paperProfiles'),opts=view.paper;box.replaceChildren();
  const cap=dataset.paper.projections||{};
  const rows=dataset.rows.filter(r=>view.selected.includes(r.key));
  if(!rows.length){paperNote(box,'Pin a joint feature in the sidebar.');return;}
  for(const row of rows){
    const available=paperAxes.filter(a=>opts[a]&&cap[row.key]?.[a]);
    const name=named(view.features[row.key],row.label);
    const text=name+' · '+(available.length?available.map(a=>paperAxisName[a]).join(', '):'no profile on visible axes');
    const label=paperChecked(text,available.length>0 && (opts.projection_features==null||opts.projection_features.includes(row.key)),on=>{
      paperSelection('projection_features',row.key,on,lists.projectionKeys);paperChanged();
    });
    label.querySelector('input').disabled=!available.length||!opts.projections;
    label.title=available.map(a=>paperAxisName[a]+': '+cap[row.key][a]).join('; ');
    box.append(label);
  }
}
function paperPairControls(lists){
  const opts=view.paper,select=$('paperPairMode'),box=$('paperPairs');box.replaceChildren();
  const custom=Array.isArray(opts.pairs);
  select.value=custom?'custom':'primary';
  const enabled=opts.metrics||opts.extents;
  select.disabled=!enabled||!lists.pairs.length;
  const selectedFamilies=opts.families==null?null:new Set(opts.families);
  const rowMap=new Map(dataset.rows.map(r=>[r.key,r]));
  for(const axis of paperAxes){
    const section=paperGroup(box,paperAxisName[axis]);
    if(!opts[axis]){paperNote(section,'Marginal panel hidden.');continue;}
    const eligible=lists.pairs.filter(r=>r.axis===axis&&view.selected.includes(r.feature_key)&&(!selectedFamilies||selectedFamilies.has(axis+':'+r.one_id)));
    const visible=custom?eligible:eligible.filter(r=>r.primary);
    if(!visible.length){paperNote(section,eligible.length?'No primary matches. Choose individual matches to see alternatives.':'No saved comparisons for the current selection.');continue;}
    for(const r of visible){
      const joint=rowMap.get(r.feature_key);
      const jointName=named(view.features[r.feature_key],joint?.label||r.feature_key);
      const config=r.two_id && r.two_id!==joint?.ID?' ['+r.two_id+']':'';
      const name=(opts.family_labels?.[axis+':'+r.one_id]||r.one_id)+' ↔ '+jointName+config;
      const label=paperChecked(name,custom?opts.pairs.includes(r.id):r.primary,on=>{
        paperSelection('pairs',r.id,on,lists.pairs.filter(p=>p.primary).map(p=>p.id));paperChanged();
      });
      const cb=label.querySelector('input');cb.disabled=!custom||!enabled;
      const values=document.createElement('small');
      values.textContent='J '+number(r.J)+'  ·  C '+number(r.C);
      values.title='Medians on common valid draws'+(r.common_draws!=null?' (n = '+r.common_draws+')':'');
      const row=document.createElement('div');row.className='paper-pair';row.append(label,values);section.append(row);
    }
  }
}
function paperOffsetTargets(lists){
  const select=$('paperOffsetTarget'),previous=select.value,opts=view.paper;select.replaceChildren();
  const choices=[];
  for(const r of dataset.rows.filter(x=>view.selected.includes(x.key))){
    choices.push([r.key,'Joint · '+named(view.features[r.key],r.label)]);
  }
  for(const r of lists.families.filter(x=>opts[x.axis]&&(opts.families==null||opts.families.includes(x.key)))){
    choices.push([r.key,paperAxisName[r.axis]+' · '+(opts.family_labels?.[r.key]||r.id)]);
  }
  choices.forEach(([key,name])=>select.add(new Option(name,key)));
  if(choices.some(([k])=>k===previous))select.value=previous;
  $('paperOffsetForm').querySelectorAll('button,input,select').forEach(el=>el.disabled=!choices.length);
  paperReadOffset();
}
function paperReadOffset(){
  const offset=view?.paper?.offsets?.[$('paperOffsetTarget').value];
  $('paperDx').value=offset?.[0]??'';$('paperDy').value=offset?.[1]??'';
}
function paperSync(){
  if(view&&!view.paper&&defaults?.view?.paper)view.paper=clone(defaults.view.paper);
  for(const axis of paperAxes){
    const limits=view?.paper?.[axis+'_limits'];
    if($('paper'+axis+'Low')){
      $('paper'+axis+'Low').value=limits?.[0]??'';$('paper'+axis+'High').value=limits?.[1]??'';
    }
  }
  paperControls();
}
function paperReset(){
  $('paperPreviewImage').removeAttribute('src');$('paperPreviewImage').hidden=true;
  $('paperEmpty').hidden=false;$('paperStale').hidden=true;$('paperRenderNotes').textContent='';
  ['paperFamilies','paperProfiles','paperPairs','paperOffsetTarget'].forEach(id=>$(id).replaceChildren());
  paperSync();
}
function paperInit(){
  for(const axis of paperAxes){
    const group=paperGroup($('paperRanges'),paperAxisName[axis]);
    const div=document.createElement('div');div.className='form-grid';
    for(const [part,display] of [['Low','Minimum'],['High','Maximum']]){
      const label=document.createElement('label');label.textContent=display;
      const input=document.createElement('input');input.id='paper'+axis+part;
      input.type='number';input.min='0';input.step='any';input.placeholder='Automatic';
      label.append(input);div.append(label);
    }
    group.append(div);
  }
  all('[data-paper]').forEach(el=>el.onchange=()=>{
    view.paper[el.dataset.paper]=el.checked;paperControls();paperChanged();
  });
  $('paperPairMode').onchange=()=>{
    const lists=paperLists();view.paper.pairs=$('paperPairMode').value==='primary'?null:lists.pairs.filter(r=>r.primary).map(r=>r.id);
    paperPairControls(lists);paperChanged();
  };
  $('paperOffsetTarget').onchange=paperReadOffset;
  $('paperOffsetForm').onsubmit=act(event=>{
    event.preventDefault();const key=$('paperOffsetTarget').value;
    if(!key)return;
    const fields=[$('paperDx'),$('paperDy')];
    if(fields.some(x=>x.value===''||!Number.isFinite(x.valueAsNumber)))throw Error('Enter both paper offset values, or reset to automatic.');
    view.paper.offsets??={};view.paper.offsets[key]=fields.map(x=>x.valueAsNumber);notice('');paperChanged();
  });
  $('resetPaperOffset').onclick=()=>{if(view.paper.offsets)delete view.paper.offsets[$('paperOffsetTarget').value];paperReadOffset();paperChanged();};
  $('paperRangeForm').onsubmit=act(event=>{
    event.preventDefault();const ranges={};
    for(const axis of paperAxes){
      const lo=$('paper'+axis+'Low'),hi=$('paper'+axis+'High');
      if(lo.value===''&&hi.value===''){ranges[axis+'_limits']=null;continue;}
      if(!(lo.valueAsNumber>0&&hi.valueAsNumber>lo.valueAsNumber))throw Error('For '+paperAxisName[axis]+', enter a positive minimum and a larger maximum, or leave both blank.');
      ranges[axis+'_limits']=[lo.valueAsNumber,hi.valueAsNumber];
    }
    Object.assign(view.paper,ranges);notice('');paperChanged();
  });
  $('previewPaper').onclick=act(()=>runJob('paper_preview'));
  $('exportPaper').onclick=act(()=>runJob('paper'));
}
