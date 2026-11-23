'use strict';
const $ = id => document.getElementById(id);
const all = selector => [...document.querySelectorAll(selector)];
const esc = value => String(value ?? '').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const clone = value => structuredClone(value);
const percent = x => x == null ? '—' : `${(100*x).toFixed(1)}%`;
const number = x => x == null ? '—' : Number(x.toPrecision(3)).toString();
const interval = q => !q || q.some(x=>x==null) ? '—' : `${number(q[1])} (+${number(q[2]-q[1])}/−${number(q[1]-q[0])})`;
const named = (options, fallback) => options?.name || (options?.label&&!options.label.includes('$')?options.label:'') || fallback;
const classNames={peak:'Peaks (concentrations)',valley:'Valleys',shoulder:'Shoulders (slope changes)',pit:'Pits',ridge:'Ridges',plateau:'Plateaus'};
let defaults, view, movie, dataset=null, projectId=null, inventory=null, activeJob=null, saved=[];
let movieConfiguration={}, renderedView=null;
const tabId=sessionStorage.getItem('landscapeTab')||Array.from(crypto.getRandomValues(new Uint8Array(16)),x=>x.toString(16).padStart(2,'0')).join('');
sessionStorage.setItem('landscapeTab',tabId);
let endingSession=false,heartbeatTimer=null,referenceCatalogues=[];

async function api(path, body) {
  const response=await fetch(path,body===undefined?{}:{method:'POST',headers:{'Content-Type':'application/json','X-Landscape-Request':'1'},body:JSON.stringify(body)});
  const data=await response.json();
  if(!response.ok) throw new Error(typeof data.detail==='string'?data.detail:JSON.stringify(data.detail || data));
  return data;
}
function notice(message) { $('notice').textContent=message; $('notice').hidden=!message; }
function act(fn) { return async event=>{try{await fn(event);}catch(error){notice(error.message);}}; }
function path(suffix='') { return `/api/projects/${projectId}${suffix}`; }
function dirty() { $('stale').hidden=!dataset; $('hotspots').replaceChildren();paperChanged(); }
function synchronize() {
  all('[data-view]').forEach(input=>{const v=view[input.dataset.view];if(input.type==='checkbox')input.checked=v;else input.value=v;});
  all('[data-movie]').forEach(input=>{const v=movie[input.dataset.movie];if(input.type==='checkbox')input.checked=v;else input.value=v;});
  all('[data-prob]').forEach(input=>input.checked=view.probabilities.includes(input.dataset.prob));
  $('contourColorMode').value=view.contour_color?'custom':'feature';
  $('contourColor').disabled=!view.contour_color;
  $('contourColor').value=view.contour_color||'#739cff';
  all('output[data-for]').forEach(output=>{const k=output.dataset.for;output.value=k==='azimuth'||k==='elevation'?`${view[k]}°`:view[k].toFixed(2);});
  $('smoothnessValue').value=movie.smoothness.toFixed(2);
  $('drawIndices').value=(movie.indices || []).join(', ');
  $('densityCeiling').value=movie.density_ceiling ?? '';
  $('extraWeb').value=movie.extra_web_width ?? '';
  parameterList();
  classLabelControls();paperSync();
}
function globalLabelChoices(){
  return {labels:true,show_name:view.show_name??true,position:view.position,
    probabilities:clone(view.probabilities),strength:view.strength};
}
function classLabelControls(){
  const box=$('classLabelControls');
  const open=new Set([...box.querySelectorAll('details[open]')].map(d=>d.dataset.kind));
  box.replaceChildren();
  if(!dataset){box.innerHTML='<p class="help">Load a dataset to see its feature classes.</p>';return;}
  [...new Set(dataset.rows.map(r=>r.type))].forEach(kind=>{
    const custom=Object.hasOwn(view.class_labels||{},kind);
    const opts=custom?view.class_labels[kind]:globalLabelChoices();
    const details=document.createElement('details');details.className='class-label-settings';details.dataset.kind=kind;details.open=open.has(kind);
    details.innerHTML=`<summary>${esc(classNames[kind]||kind)} <span class="subtle">${custom?'Custom':'Global'}</span></summary>
      <div class="class-label-body">
      <label>Label choices<select data-class-mode><option value="global" ${custom?'':'selected'}>Use global choices</option><option value="custom" ${custom?'selected':''}>Customize this class</option></select></label>
      <fieldset ${custom?'':'disabled'}>
      <label class="check"><input type="checkbox" data-class-field="labels" ${opts.labels?'checked':''}> Show labels for this class</label>
      <label class="check"><input type="checkbox" data-class-field="show_name" ${opts.show_name?'checked':''}> Include feature name</label>
      <label>Position<select data-class-field="position">${[['off','Hidden'],['median','Median only'],['interval','Median and 90% interval']].map(([value,label])=>`<option value="${value}" ${opts.position===value?'selected':''}>${label}</option>`).join('')}</select></label>
      <label>Probabilities</label><div class="inline-checks">${['P_morph','P_loc','P_reg'].map(k=>`<label class="check"><input type="checkbox" data-class-prob="${k}" ${opts.probabilities.includes(k)?'checked':''}>P<sub>${k.slice(2)}</sub></label>`).join('')}</div>
      <label>Strength<select data-class-field="strength">${[['off','Hidden'],['median','Posterior median'],['interval','Median and 68.3% interval']].map(([value,label])=>`<option value="${value}" ${opts.strength===value?'selected':''}>${label}</option>`).join('')}</select></label>
      </fieldset></div>`;
    details.querySelector('[data-class-mode]').onchange=event=>{
      if(event.target.value==='custom')view.class_labels={...(view.class_labels||{}),[kind]:globalLabelChoices()};
      else delete view.class_labels[kind];
      classLabelControls();dirty();
    };
    details.querySelectorAll('[data-class-field]').forEach(input=>input.onchange=()=>{
      view.class_labels[kind][input.dataset.classField]=input.type==='checkbox'?input.checked:input.value;dirty();
    });
    details.querySelectorAll('[data-class-prob]').forEach(input=>input.onchange=()=>{
      view.class_labels[kind].probabilities=[...details.querySelectorAll('[data-class-prob]:checked')].map(x=>x.dataset.classProb);dirty();
    });
    box.append(details);
  });
}
function parameterList(){
  const box=$('parameterList');box.replaceChildren();
  if(!dataset?.parameters?.length){const note=document.createElement('p');note.className='help';note.textContent='No scalar external parameters found in these files.';box.append(note);return;}
  dataset.parameters.forEach(parameter=>{
    const row=document.createElement('div');row.className='feature-row';const input=document.createElement('input');input.type='checkbox';
    const name=named(view.parameter_options?.[parameter.key],parameter.name||parameter.label);
    input.setAttribute('aria-label',`Show ${name}`);
    input.checked=(view.parameters||[]).includes(parameter.key);
    input.onchange=()=>{
      const next=(view.parameters||[]).filter(key=>key!==parameter.key);if(input.checked)next.push(parameter.key);
      if(next.length>4){input.checked=false;notice('Select at most four parameters so the corner plot stays readable.');return;}
      view.parameters=next;dirty();
    };
    const button=document.createElement('button');button.className='feature-name';button.textContent=name;
    button.title='Edit name and mathematical label';button.onclick=()=>parameterDetails(parameter.key);
    row.append(input,button);box.append(row);
  });
}
function parameterDetails(key){
  const parameter=dataset.parameters.find(p=>p.key===key);if(!parameter)return;
  const opts=view.parameter_options?.[key]||{};
  $('parameterDetails').innerHTML=`<h2>${esc(named(opts,parameter.name||parameter.label))}</h2>
    <p class="detail-description">${esc(parameter.key)} · ${parameter.finite_draws.toLocaleString()} finite posterior draws</p>
    <form id="parameterForm">
      <label>Menu name<input name="name" maxlength="200" value="${esc(opts.name||'')}" placeholder="${esc(parameter.name||parameter.label)}"></label>
      <label>Plot label <span class="subtle">optional</span><input name="label" maxlength="200" value="${esc(opts.label||'')}" placeholder="${esc(parameter.label)}"></label>
      <p class="help">Use ordinary text or mathematical notation, e.g. $H_0$ or $\\Omega_m$. Leave blank to use the menu name or the file's label. The plot title, axes and movie values use this label.</p>
      <button class="button primary" type="submit">Apply to view</button>
    </form>`;
  $('parameterForm').onsubmit=event=>{
    event.preventDefault();const f=event.target.elements;
    view.parameter_options??={};view.parameter_options[key]={name:f.namedItem('name').value.trim(),label:f.namedItem('label').value.trim()};
    $('parameterDialog').close();parameterList();dirty();
  };
  $('parameterDialog').showModal();
}
function available() {
  const ready=!!dataset, busy=!!activeJob;
  $('controls').classList.toggle('disabled-controls',!ready);
  $('controls').setAttribute('aria-disabled',String(!ready));
  ['updatePreview','exportFigure','saveView','exportTable','exportBundle'].forEach(id=>$(id).disabled=!ready||busy);
  ['previewMovie','renderMovie'].forEach(id=>$(id).disabled=!ready||!dataset.movie_available||busy);
  $('movieUnavailable').hidden=ready&&dataset.movie_available;
  ['previewPaper','exportPaper'].forEach(id=>$(id).disabled=!ready||busy||!dataset.paper||!!dataset.paper.error||!!dataset.paper.unavailable);
}

async function uploadFiles(files) {
  if(!files.length)return;
  if(activeJob)throw new Error('Wait for the current render, or cancel it, before adding files.');
  notice('');$('uploadPanel').open=true;
  if(!projectId){const p=await api('/api/projects',{});projectId=p.id;location.hash=projectId;}
  $('uploadProgress').hidden=false;
  for(let i=0;i<files.length;i++){
    const file=files[i];$('uploadMessage').textContent=`Uploading ${file.name} (${i+1}/${files.length})`;
    await new Promise((resolve,reject)=>{
      const xhr=new XMLHttpRequest();xhr.open('POST',path(`/files?name=${encodeURIComponent(file.name)}`));xhr.setRequestHeader('X-Landscape-Request','1');
      xhr.upload.onprogress=event=>{if(event.lengthComputable)$('uploadProgress').value=100*(i+event.loaded/event.total)/files.length;};
      xhr.onload=()=>{let r;try{r=JSON.parse(xhr.responseText);}catch{r={detail:'Upload failed.'};}xhr.status<300?resolve(r):reject(new Error(r.detail));};
      xhr.onerror=()=>reject(new Error('The upload was interrupted. Please try again.'));xhr.send(file);
    });
  }
  $('uploadMessage').textContent='Identifying the uploaded products…';
  inventory=await api(path('/inspect'),{});
  $('uploadProgress').hidden=true;
  if(!inventory.results.length)throw new Error('No results.h5 product was found. Add the posterior-landscape results file.');
  function choices(select,items,optional=false){select.replaceChildren();if(optional)select.add(new Option('Not supplied',''));items.forEach(item=>select.add(new Option(item.label,item.value)));if(items.length===1)select.value=items[0].value;}
  choices($('resultsChoice'),inventory.results.map(x=>({value:x,label:x.split('/').slice(2).join('/')})));
  choices($('densityChoice'),inventory.densities.map(x=>({value:x.path,label:x.path.split('/').slice(2).join('/')})),true);
  choices($('poolChoice'),inventory.pools.map(x=>({value:x,label:x.split('/').slice(2).join('/')})),true);
  $('poolChoiceLabel').hidden=!inventory.pools.length;
  $('fileChoices').hidden=false;$('uploadMessage').textContent=`${inventory.files.length} data files identified. Choose the results to open.`;
  if(inventory.results.length===1&&inventory.densities.length<=1&&inventory.pools.length<=1)await openLandscape();
}
function clearDatasetDisplay(){
  dataset=null;saved=[];renderedView=null;paperReset();
  classLabelControls();
  $('surfacePreview').hidden=true;$('surfacePreview').removeAttribute('src');$('emptyScene').hidden=false;
  $('hotspots').replaceChildren();$('featureList').replaceChildren();$('downloads').replaceChildren();
  $('catalogueTable').tHead.replaceChildren();
  $('catalogueTable').tBodies[0].innerHTML='<tr><td>Load a dataset to inspect its feature catalogue.</td></tr>';
  $('catalogueCount').textContent='';$('selectionCount').textContent='0 selected';
  $('datasetTag').textContent='No dataset loaded';$('fileStatus').textContent='Upload';
  $('sceneNote').textContent='Native density grid · same rendering as the notebook';
  $('savedViews').replaceChildren(new Option('Saved views',''));$('jobPanel').hidden=true;$('stale').hidden=true;
  $('moviePlayer').hidden=true;$('moviePlayer').removeAttribute('src');$('moviePlayer').removeAttribute('poster');$('emptyMovie').hidden=false;
}
async function openLandscape(){
  clearDatasetDisplay();available();
  await api(path('/configure'),{results:$('resultsChoice').value,density:$('densityChoice').value,pool:$('poolChoice').value});
  await runJob('prepare');
}
async function loadDataset(){
  const data=await api(path());if(!data.ready)return false;
  dataset=data;
  $('datasetTag').textContent=`${data.posterior_draws.toLocaleString()} draws · ${data.grid.join(' × ')} grid`;
  $('fileStatus').textContent='Loaded';$('catalogueCount').textContent=`${data.rows.length} features`;
  $('outerLabel').textContent=`${(100*data.outer_level).toFixed(0)}%`;
  $('sceneNote').textContent=`Posterior median · native ${data.grid.join(' × ')} grid · logarithmic height`;
  const max=data.movie_pool_count??data.posterior_draws;
  movie.draws=Math.min(movie.draws,max);$('bundleDraws').max=Math.min(max,2000);$('bundleDraws').value=Math.min(20,max);
  all('[data-movie="draws"]').forEach(input=>input.max=Math.min(max,2000));
  view.selected=view.selected.filter(k=>data.rows.some(r=>r.key===k));
  $('uploadPanel').open=false;
  featureList();table();available();synchronize();await refreshViews();
  return true;
}
function featureList(){
  if(!dataset)return;
  const container=$('featureList');container.replaceChildren();
  const kinds=[...new Set(dataset.rows.map(r=>r.type))];
  kinds.forEach(kind=>{
    const rows=dataset.rows.filter(r=>r.type===kind);
    const heading=document.createElement('div');heading.className='feature-group-header';
    const name=document.createElement('span');name.textContent={peak:'Concentrations',valley:'Valleys',shoulder:'Slope changes',pit:'Pits',ridge:'Ridges',plateau:'Plateaus'}[kind]||kind;
    const toggle=document.createElement('button');toggle.className='text-button';toggle.textContent=rows.every(r=>view.selected.includes(r.key))?'Clear':'Pin all';
    toggle.onclick=()=>{const remove=rows.every(r=>view.selected.includes(r.key));view.selected=view.selected.filter(k=>!rows.some(r=>r.key===k));if(!remove)view.selected.push(...rows.map(r=>r.key));featureList();table();dirty();};
    heading.append(name,toggle);container.append(heading);
    rows.forEach(row=>{
      const item=document.createElement('div');item.className='feature-row'+(view.selected.includes(row.key)?' pinned':'');item.style.setProperty('--feature-color',view.features[row.key]?.color||row.color);
      const check=document.createElement('input');check.type='checkbox';check.checked=view.selected.includes(row.key);check.setAttribute('aria-label',`Pin ${named(view.features[row.key],row.label)}, morphology recovery ${percent(row.P_morph)}`);
      check.onchange=()=>{view.selected=view.selected.filter(k=>k!==row.key);if(check.checked)view.selected.push(row.key);featureList();table();dirty();};
      const button=document.createElement('button');button.className='feature-name';button.textContent=named(view.features[row.key],row.label);button.title=`${row.ID} · ${row.position_definition}`;button.onclick=()=>featureDetails(row.key);
      const probability=document.createElement('span');probability.className='feature-prob';probability.textContent=percent(row.P_morph);probability.title='P_morph: recovery across the full posterior';
      item.append(check,button,probability);container.append(item);
    });
  });
  $('selectionCount').textContent=`${view.selected.length} selected`;
  if(!$('paperProduct').hidden)paperControls();
}
function featureDetails(key){
  const row=dataset.rows.find(r=>r.key===key);if(!row)return;
  const opts={geometry:true,labels:'inherit',show_name:null,uncertainty:true,level50:true,levelouter:true,shade:true,name:'',label:'',color:row.color,contour_color:null,offset:row.offset,probabilities:null,strength:null,position:null,...view.features[key]};
  if(typeof opts.labels==='boolean')opts.labels=opts.labels?'inherit':'hide';
  const inherited=Object.hasOwn(view.class_labels||{},row.type)?view.class_labels[row.type]:globalLabelChoices();
  const body=$('featureDetails');body.innerHTML=`<div class="detail-head"><h2>${esc(named(opts,row.label))}</h2><span class="subtle">${esc(row.ID)} · ${esc(row.type)}</span></div>
  <div class="detail-probabilities">${['P_morph','P_loc','P_reg'].map(name=>`<div title="${esc(dataset.definitions[name])}"><span>${esc(name)}</span><strong>${percent(row[name])}</strong></div>`).join('')}</div>
  <p class="detail-description">${esc(row.position_definition)}<br>${esc(row.uncertainty)}</p>
  <p class="detail-description">${row.N_recovered.toLocaleString()} / ${row.N_total.toLocaleString()} draws recovered${row.strength?` · ${esc(row.strength_symbol)} = ${interval(row.strength)}`:''}</p>
  <form id="featureForm"><h3>Display this feature</h3><label class="check"><input type="checkbox" name="pinned" ${view.selected.includes(key)?'checked':''}> Pin feature</label>
  <div class="inline-checks">${[['geometry','Marker / trajectory'],['uncertainty','Uncertainty'],['shade','Shading']].map(([k,label])=>`<label class="check"><input type="checkbox" name="${k}" ${opts[k]?'checked':''}>${label}</label>`).join('')}</div>
  <div class="inline-checks"><label class="check"><input name="level50" type="checkbox" ${opts.level50?'checked':''}>50%</label><label class="check"><input name="levelouter" type="checkbox" ${opts.levelouter?'checked':''}>${100*dataset.outer_level}%</label></div>
  <label>Menu name<input name="name" value="${esc(opts.name)}" placeholder="${esc(row.label)}" maxlength="200"></label>
  <label>Plot label <span class="subtle">optional</span><input name="label" value="${esc(opts.label)}" placeholder="${esc(row.latex_label||row.label)}" maxlength="200"></label>
  <p class="help">Use text or mathematical notation, e.g. $\\mathcal{C}_{20}$. Leave blank to use the menu name or original label. Figures, movies and the LaTeX census use this label.</p>
  <div class="form-grid"><label>Surface label<select name="labels">${[['inherit','Use class / global choice'],['show','Show'],['hide','Hide']].map(([value,label])=>`<option value="${value}" ${opts.labels===value?'selected':''}>${label}</option>`).join('')}</select></label><label>Feature name in label<select name="showName">${[['','Use class / global choice'],['true','Show'],['false','Hide']].map(([value,label])=>`<option value="${value}" ${(opts.show_name===null?'':String(opts.show_name))===value?'selected':''}>${label}</option>`).join('')}</select></label></div>
  <p class="help">Individual choices override ${esc(classNames[row.type]||row.type)} settings. The main Feature labels switch still turns all surface labels off.</p>
  <div class="form-grid"><label>Colour<input name="color" type="color" value="${esc(opts.color)}"></label><label>Probability labels<select name="probabilityMode"><option value="global" ${opts.probabilities===null?'selected':''}>Use class / global choice</option><option value="custom" ${opts.probabilities!==null?'selected':''}>Choose for this feature</option></select></label></div>
  <div class="inline-checks">${['P_morph','P_loc','P_reg'].map(k=>`<label class="check"><input name="${k}" type="checkbox" ${(opts.probabilities??inherited.probabilities).includes(k)?'checked':''} ${opts.probabilities===null?'disabled':''}>${k}</label>`).join('')}</div>
  <label>Position beside name<select name="position">${[['','Use class / global choice'],['off','Hidden'],['median','Median only'],['interval','Median and 90% interval']].map(([value,label])=>`<option value="${value}" ${(opts.position||'')===value?'selected':''}>${label}</option>`).join('')}</select></label>
  <p class="help">${row.geometry?'Uses the table’s position, in M☉, with 90% intervals where available. Curve features show their endpoints. Stays fixed during movies.':'No position summary is available for this feature.'}</p>
  <label>Strength in label<select name="strength">${[['','Use class / global choice'],['off','Hidden'],['median','Posterior median'],['interval','Median and 68.3% interval']].map(([value,label])=>`<option value="${value}" ${(opts.strength||'')===value?'selected':''}>${label}</option>`).join('')}</select></label>
  <p class="help">${row.strength?'Uses the table’s posterior summary; stays fixed during movies.':'No valid strength summary is available for this feature.'}</p>
  <div class="form-grid"><label>Contour colour<select name="contourMode"><option value="global" ${opts.contour_color===null?'selected':''}>Use global choice</option><option value="feature" ${opts.contour_color===''?'selected':''}>Match feature colour</option><option value="custom" ${opts.contour_color?'selected':''}>Custom colour</option></select></label><label>Line colour<input name="contourColor" type="color" value="${esc(opts.contour_color||view.contour_color||opts.color||row.color)}" ${opts.contour_color?'':'disabled'}></label></div>
  <div class="form-grid"><label>Label offset right (pt)<input name="dx" type="number" value="${opts.offset[0]}" min="-500" max="500"></label><label>Label offset up (pt)<input name="dy" type="number" value="${opts.offset[1]}" min="-500" max="500"></label></div>
  <button class="button primary" type="submit">Apply to view</button></form>`;
  $('featureForm').elements.contourMode.onchange=()=>{
    const f=$('featureForm').elements;f.contourColor.disabled=f.contourMode.value!=='custom';
  };
  $('featureForm').elements.probabilityMode.onchange=()=>{
    const f=$('featureForm').elements;['P_morph','P_loc','P_reg'].forEach(k=>f[k].disabled=f.probabilityMode.value==='global');
  };
  $('featureForm').onsubmit=event=>{
    event.preventDefault();const f=event.target.elements;
    const value={};['geometry','uncertainty','level50','levelouter','shade'].forEach(k=>value[k]=f[k].checked);
    value.labels=f.labels.value;value.show_name=f.showName.value===''?null:f.showName.value==='true';
    value.name=f.namedItem('name').value.trim();value.label=f.label.value.trim();value.color=f.color.value;value.offset=[Number(f.dx.value),Number(f.dy.value)];
    value.probabilities=f.probabilityMode.value==='global'?null:['P_morph','P_loc','P_reg'].filter(k=>f[k].checked);
    value.strength=f.strength.value||null;
    value.position=f.position.value||null;
    value.contour_color=f.contourMode.value==='global'?null:f.contourMode.value==='feature'?'':f.contourColor.value;
    view.features[key]=value;view.selected=view.selected.filter(k=>k!==key);if(f.pinned.checked)view.selected.push(key);
    $('featureDialog').close();featureList();table();dirty();
  };
  $('featureDialog').showModal();
}
function geometry(row){
  if(!row.geometry)return '—';const isPoint=typeof row.geometry[0]==='number';const points=isPoint?[row.geometry]:row.geometry;
  return points.map((p,i)=>'('+p.map((x,j)=>$('tableIntervals').checked&&row.geometry_90?interval(row.geometry_90.map(q=>isPoint?q[j]:q[i][j])):number(x)).join(', ')+')').join(' → ');
}
function manifestation(row,axis){
  if(!row[axis+'_available'])return '1D products not supplied';
  const matches=row[axis+'_manifestations'];if(!matches.length)return 'No saved primary match';
  return matches.map(m=>`${m.ID}: ${interval(m.mass)} (${percent(m.recovery)}); `+Object.entries(m.classification).filter(([k,v])=>v>0).map(([k,v])=>`${percent(v)} ${k}`).join(', ')+(m.relationship&&m.relationship!=='direct'?`; ${m.relationship}`:'')).join('; ');
}
function table(){
  if(!dataset)return;
  const headers=['Feature','Type','Reference geometry [M☉]','P_morph','Strength'];
  if($('tableProb').checked)headers.push('P_loc','P_reg');if($('table1D').checked)headers.push('m₁ manifestation','m₂ manifestation');
  $('catalogueTable').tHead.innerHTML='<tr>'+headers.map(x=>`<th scope="col">${esc(x)}</th>`).join('')+'</tr>';
  const body=$('catalogueTable').tBodies[0];body.replaceChildren();
  dataset.rows.filter(r=>$('tableAll').checked||view.selected.includes(r.key)).forEach(row=>{
    const tr=document.createElement('tr');const td=document.createElement('td');const button=document.createElement('button');button.className='table-button';button.textContent=named(view.features[row.key],row.label);button.onclick=()=>featureDetails(row.key);td.append(button);tr.append(td);
    const values=[row.type,geometry(row),percent(row.P_morph),row.strength?`${row.strength_symbol} = ${interval(row.strength)}`:'—'];
    if($('tableProb').checked)values.push(percent(row.P_loc),percent(row.P_reg));if($('table1D').checked)values.push(manifestation(row,'m1'),manifestation(row,'m2'));
    values.forEach((value,i)=>{const cell=document.createElement('td');cell.textContent=value;if($('table1D').checked&&i>=values.length-2)cell.className='manifestation';tr.append(cell);});body.append(tr);
  });
}
function requestBody(kind){
  if(['movie','movie_preview','bundle'].includes(kind)&&movie.indices!==null&&movie.indices.some(x=>!Number.isInteger(x)||x<0))throw new Error('Draw indices must be nonnegative integers, separated by commas.');
  if(['figure','preview','movie','movie_preview'].includes(kind)&&view.parameter_panel&&!view.parameters.length)throw new Error('Select at least one parameter, or turn off its panel.');
  return {kind,view:clone(view),movie:clone(movie),datasets:clone(defaults.datasets),table_all:$('tableAll').checked,table_1d:$('table1D').checked,table_probabilities:$('tableProb').checked,table_intervals:$('tableIntervals').checked};
}
const jobNames={prepare:'Opening landscape',preview:'Updating preview',figure:'Exporting figure',paper:'Exporting paper figure',paper_preview:'Updating paper preview',movie_preview:'Rendering movie preview',movie:'Rendering movie',table:'Exporting catalogue',bundle:'Building viewer bundle'};
async function runJob(kind,overrides={}){
  if(activeJob)throw new Error('A job is already running. Wait for it to finish or cancel it.');
  notice('');let req=requestBody(kind);Object.assign(req,overrides);const snapshot=JSON.stringify(req.view);
  const started=await api(path('/jobs'),req);activeJob=started.id;available();
  $('jobTitle').textContent=jobNames[kind];$('jobPanel').hidden=false;$('jobProgress').value=0;$('cancelJob').hidden=false;
  if(['prepare','preview'].includes(kind))$('scene').classList.add('busy');
  try{
    let status;
    do{
      await new Promise(resolve=>setTimeout(resolve,900));
      status=await api(path(`/jobs/${started.id}`));$('jobProgress').value=status.progress;$('jobMessage').textContent=status.message;
    }while(['queued','running'].includes(status.status));
    if(status.status==='error')throw new Error(status.message);
    if(status.status==='cancelled')return;
    const fileURL=(file,inline=false)=>path(`/jobs/${started.id}/files/${encodeURIComponent(file)}${inline?'?inline=true':['landscape.png','landscape.pdf','landscape.mp4','export.zip','paper.png','paper.pdf'].includes(file)?'?download_as='+encodeURIComponent(req.view.export_name+(['paper','paper_preview'].includes(kind)?'_paper':'')+(file==='export.zip'?'_outputs.zip':file.slice(file.lastIndexOf('.')))):''}`);
    if(kind==='prepare'){
      await loadDataset();view=clone(dataset.initial_view||view);featureList();table();synchronize();
      const savedDefaults=clone(view);savedDefaults.features={};renderedView=JSON.stringify(savedDefaults);
    }else renderedView=snapshot;
    if(['prepare','preview','figure'].includes(kind)){
      $('surfacePreview').src=fileURL('landscape.png',true);$('surfacePreview').hidden=false;$('emptyScene').hidden=true;
      $('stale').hidden=kind==='prepare'||snapshot===JSON.stringify(view);
      if(status.files.includes('pick_points.json')){
        const points=await(await fetch(fileURL('pick_points.json',true))).json();showHotspots(points);
      }
    }
    if(['paper_preview','paper'].includes(kind)){
      $('paperPreviewImage').src=fileURL('paper.png',true);$('paperPreviewImage').hidden=false;
      $('paperEmpty').hidden=true;$('paperStale').hidden=snapshot===JSON.stringify(view);
      $('paperRenderNotes').textContent='';
      if(status.files.includes('paper_report.json')){
        const report=await(await fetch(fileURL('paper_report.json',true))).json();
        $('paperRenderNotes').textContent=(report.notes||[]).filter(x=>typeof x==='string').join(' ');
      }
    }
    if(['movie','movie_preview'].includes(kind)){
      $('moviePlayer').src=fileURL('landscape.mp4',true);$('moviePlayer').poster=fileURL('poster.png',true);$('moviePlayer').hidden=false;$('emptyMovie').hidden=true;
      if(kind==='movie_preview')$('jobMessage').textContent='Preview ready: up to 3 draws, 5 seconds at 640 px. Final settings remain unchanged.';
    }
    if(!['prepare','preview','paper_preview'].includes(kind))addDownloads(jobNames[kind],status.files,fileURL);
  }finally{activeJob=null;available();$('scene').classList.remove('busy');$('cancelJob').hidden=true;}
}
function showHotspots(points){
  $('hotspots').replaceChildren();if(!$('stale').hidden)return;
  points.forEach(p=>{if(p.x<0||p.x>1||p.y<0||p.y>1)return;const button=document.createElement('button');button.className='hotspot';button.style.left=100*p.x+'%';button.style.top=100*p.y+'%';button.title=p.label;button.setAttribute('aria-label','Inspect '+p.label);button.onclick=()=>featureDetails(p.key);$('hotspots').append(button);});
}
function addDownloads(title,files,url){
  const group=document.createElement('div');group.className='download-set';const name=document.createElement('strong');name.textContent=title.replace('Exporting','').replace('Rendering','').replace('Building','')+' · '+new Date().toLocaleTimeString([],{hour:'2-digit',minute:'2-digit'});group.append(name);
  const names={'paper.png':'Paper PNG','paper.pdf':'Paper PDF','paper_report.json':'Paper report','landscape.png':'PNG','landscape.pdf':'PDF','landscape.mp4':'MP4','landscape_web.mp4':'Web MP4','poster.png':'Poster PNG','feature_census.csv':'CSV','feature_census.tex':'LaTeX','viewer_bundle.zip':'Viewer ZIP','export.zip':'All outputs','settings.json':'Settings'};
  files.filter(f=>names[f]).forEach(file=>{const link=document.createElement('a');link.href=url(file);link.className='button small';link.textContent=names[file];link.setAttribute('download','');group.append(link);});$('downloads').prepend(group);
}
async function refreshViews(){saved=await api(path('/views'));$('savedViews').replaceChildren(new Option('Saved views',''));saved.forEach(v=>$('savedViews').add(new Option(v.name,v.id)));}
function switchTab(product){
  for(const id of ['figure','paper','movie']){
    const active=id===product,tab=$(id+'Tab');
    $(id+'Product').hidden=!active;tab.classList.toggle('active',active);tab.setAttribute('aria-selected',String(active));
  }
  $('parameterOptions').hidden=product==='paper';$('resetCamera').closest('details').hidden=product==='paper';
  all('[data-surface-only]').forEach(el=>el.hidden=product==='paper');
  if(product==='paper')paperSync();
}


async function init(){
  paperInit();
  await api('/api/session/start',{tab:tabId});
  heartbeatTimer=setInterval(()=>{if(!endingSession)api('/api/session/heartbeat',{tab:tabId}).catch(error=>{clearInterval(heartbeatTimer);notice(error.message);});},25000);
  addEventListener('pagehide',()=>{if(!endingSession)navigator.sendBeacon('/api/session/leave',JSON.stringify({tab:tabId}));});
  addEventListener('pageshow',event=>{if(event.persisted)location.reload();});
  $('endSession').onclick=act(async()=>{endingSession=true;clearInterval(heartbeatTimer);await api('/api/session/end',{});sessionStorage.removeItem('landscapeTab');location.replace('/');});
  referenceCatalogues=await api('/api/examples');
  referenceCatalogues.forEach(item=>$('referenceChoice').add(new Option(item.name,item.id)));
  $('referenceChoice').onchange=()=>{const item=referenceCatalogues.find(r=>r.id===$('referenceChoice').value);$('openReference').disabled=!item;$('referenceDescription').textContent=item?[item.description,item.citation].filter(Boolean).join(' · '):'Choose an installed reference catalogue.';};
  $('openReference').onclick=act(async()=>{
    if(activeJob)throw new Error('Finish or cancel the current render first.');
    const item=await api(`/api/examples/${encodeURIComponent($('referenceChoice').value)}/open`,{});
    projectId=item.id;location.hash=projectId;view=clone(defaults.view);movie=clone(defaults.movie);
    clearDatasetDisplay();available();await runJob('prepare');
  });
  defaults=await api('/api/defaults');view=clone(defaults.view);movie=clone(defaults.movie);synchronize();
  $('fileInput').onchange=act(event=>uploadFiles([...event.target.files]));
  ['openUpload','emptyUpload'].forEach(id=>$(id).onclick=()=>{$('uploadPanel').open=true;$('fileInput').click();});
  const drop=$('dropzone');['dragenter','dragover'].forEach(type=>drop.addEventListener(type,event=>{event.preventDefault();drop.classList.add('dragover');}));['dragleave','drop'].forEach(type=>drop.addEventListener(type,event=>{event.preventDefault();drop.classList.remove('dragover');}));drop.addEventListener('drop',act(event=>uploadFiles([...event.dataTransfer.files])));
  $('loadData').onclick=act(openLandscape);
  $('newDataset').onclick=()=>{
    if(activeJob){notice('Finish or cancel the current job first.');return;}
    projectId=null;location.hash='';view=clone(defaults.view);movie=clone(defaults.movie);inventory=null;
    clearDatasetDisplay();$('fileChoices').hidden=true;$('fileInput').value='';$('uploadMessage').textContent='';
    $('uploadProgress').hidden=true;notice('');available();synchronize();switchTab('figure');
  };
  all('[data-view]').forEach(input=>input.addEventListener('input',()=>{let value=input.type==='checkbox'?input.checked:['number','range'].includes(input.type)||input.dataset.view==='width'?Number(input.value):input.value;view[input.dataset.view]=value;all(`[data-view="${input.dataset.view}"]`).filter(x=>x!==input).forEach(x=>{if(x.type==='checkbox')x.checked=value;else x.value=value;});all(`output[data-for="${input.dataset.view}"]`).forEach(o=>o.value=['azimuth','elevation'].includes(input.dataset.view)?value+'°':Number(value).toFixed(2));if(['position','strength','show_name'].includes(input.dataset.view))classLabelControls();dirty();}));
  all('[data-movie]').forEach(input=>input.addEventListener('input',()=>{movie[input.dataset.movie]=input.type==='checkbox'?input.checked:['interpolation','preset'].includes(input.dataset.movie)?input.value:Number(input.value);$('smoothnessValue').value=movie.smoothness.toFixed(2);}));
  all('[data-prob]').forEach(input=>input.onchange=()=>{view.probabilities=all('[data-prob]').filter(x=>x.checked).map(x=>x.dataset.prob);classLabelControls();dirty();});
  $('contourColorMode').onchange=()=>{
    const custom=$('contourColorMode').value==='custom';$('contourColor').disabled=!custom;
    view.contour_color=custom?$('contourColor').value:'';dirty();
  };
  $('contourColor').oninput=()=>{view.contour_color=$('contourColor').value;dirty();};
  all('[data-dataset]').forEach(input=>input.onchange=()=>{defaults.datasets[input.dataset.dataset]=input.value.trim();});
  $('drawIndices').onchange=()=>{movie.indices=$('drawIndices').value.trim()?$('drawIndices').value.split(',').map(s=>Number(s.trim())):null;};
  $('densityCeiling').onchange=()=>movie.density_ceiling=$('densityCeiling').value?Number($('densityCeiling').value):null;
  $('extraWeb').onchange=()=>movie.extra_web_width=$('extraWeb').value?Number($('extraWeb').value):null;
  $('selectAll').onclick=()=>{view.selected=dataset.rows.map(r=>r.key);featureList();table();dirty();};$('selectNone').onclick=()=>{view.selected=[];featureList();table();dirty();};
  function camera(name){Object.assign(view,name==='overhead'?{elevation:78,azimuth:-90,zoom:1.2}:name==='low'?{elevation:18,azimuth:-62,zoom:1.3}:{elevation:32,azimuth:-62,zoom:1.3,height:.62});synchronize();dirty();}
  $('resetCamera').onclick=event=>{event.preventDefault();camera('default');};all('[data-camera]').forEach(b=>b.onclick=()=>camera(b.dataset.camera));
  $('paperTab').onclick=()=>switchTab('paper');
  $('figureTab').onclick=()=>switchTab('figure');$('movieTab').onclick=()=>switchTab('movie');
  [['updatePreview','preview'],['exportFigure','figure'],['previewMovie','movie_preview'],['renderMovie','movie'],['exportTable','table']].forEach(([id,kind])=>$(id).onclick=act(()=>runJob(kind)));
  $('cancelJob').onclick=act(async()=>{if(activeJob)await api(path(`/jobs/${activeJob}/cancel`),{});});
  ['tableAll','tableProb','tableIntervals','table1D'].forEach(id=>$(id).onchange=table);
  $('saveView').onclick=()=>{$('versionName').value='';$('saveDialog').showModal();};
  $('saveForm').onsubmit=act(async event=>{event.preventDefault();await api(path('/views'),{name:$('versionName').value,view});$('saveDialog').close();await refreshViews();});
  $('savedViews').onchange=()=>{const item=saved.find(v=>v.id===$('savedViews').value);if(!item)return;view=clone(item.view);synchronize();featureList();table();dirty();};
  all('[data-close]').forEach(button=>button.onclick=()=>$(button.dataset.close).close());
  $('exportBundle').onclick=()=>{$('bundleInclude').checked=dataset.movie_available;$('bundleInclude').disabled=!dataset.movie_available;$('bundleDraws').disabled=!dataset.movie_available;$('bundleDialog').showModal();};
  $('bundleInclude').onchange=()=>$('bundleDraws').disabled=!$('bundleInclude').checked;
  $('bundleForm').onsubmit=act(async event=>{event.preventDefault();const params={...movie,draws:Number($('bundleDraws').value),indices:null};$('bundleDialog').close();await runJob('bundle',{movie:params,bundle_include_draws:$('bundleInclude').checked});});
  $('showDefinitions').onclick=()=>{const defs=dataset?.definitions||{overview:'Peaks use local maxima, valleys use trajectories, and shoulders use front points. Upload results to view the complete definitions.'};$('definitionsBody').innerHTML=Object.entries(defs).map(([key,text])=>`<dl class="detail-definition"><dt>${esc(key)}</dt><dd>${esc(text)}</dd></dl>`).join('');$('definitionsDialog').showModal();};
  if(/^[0-9a-f]{32}$/.test(location.hash.slice(1))){projectId=location.hash.slice(1);try{if(await loadDataset()){view=clone(dataset.initial_view||view);if(!dataset.initial_view)view.selected=dataset.rows.filter(r=>r.default_selected).map(r=>r.key);synchronize();featureList();table();await runJob('preview');}}catch(error){notice(error.message);}}
}
init().catch(error=>notice(error.message));
