"use strict";
const names={qwen:"Qwen3.5-4B",intern:"Intern-Decision-4B",lfm:"LFM2.5-VL-3B",d1:"d1-3B"};
const targets={human:"Human choices",correct:"Correct labels",untrained:"Unadapted",unadapted:"Unadapted",class_average:"Class average",distillation:"Teacher",shuffled:"Shuffled"};
const protocolNames={"internal/low-pass":"Source holdout / low-pass","internal/uniform-noise":"Source holdout / uniform noise","internal/sketch":"Source holdout / sketch","history/low-pass":"Observer history / low-pass","history/uniform-noise":"Observer history / uniform noise","history/sketch":"Observer history / sketch","within16h/test":"Within ImageNet16H / held-out sources"};
let rows=[],visible=[],limit=50,sortKey="model",sortSign=1;
const el=id=>document.getElementById(id);
function label(p){return protocolNames[p]||p.replace("external/","External / ").replace("/source_nonoverlap"," / source-nonoverlap").replace("/full"," / full");}
function option(select,value,text){const o=document.createElement("option");o.value=value;o.textContent=text;select.append(o);}
function format(v,m,reported=true){if(!reported)return "NR";if(v===null||v===undefined)return "NA";return ["nll","kappa"].includes(m)?v.toFixed(3):(v*100).toFixed(1);}
function collect(){const p=el("protocol-filter").value,c=el("cohort-filter").value,m=el("model-filter").value,s=el("seed-filter").value,q=el("case-search").value.trim().toLowerCase();return rows.filter(r=>r.protocol===p&&(c==="all"||r.core||r.extension)&&(m==="all"||r.model===m)&&(s==="all"||(s==="none"&&r.seed===null)||String(r.seed)===s)&&(!q||[r.case_id,r.model,r.target,names[r.model]||""].join(" ").toLowerCase().includes(q)));}
function render(){
  visible=collect();visible.sort((a,b)=>{const x=a[sortKey],y=b[sortKey];if(x==null)return y==null?0:1;if(y==null)return -1;return sortSign*(typeof x==="number"&&typeof y==="number"?x-y:String(x).localeCompare(String(y)));});
  const body=el("results-body");body.replaceChildren();
  for(const r of visible.slice(0,limit)){const tr=document.createElement("tr"),model=document.createElement("td");model.append(document.createTextNode(names[r.model]||r.model));const id=document.createElement("span");id.className="case-id";id.textContent=r.case_id;id.title=r.case_id;model.append(id);tr.append(model);const target=document.createElement("td");target.className="target-"+r.target;target.textContent=targets[r.target]||r.target;tr.append(target);const seed=document.createElement("td");seed.textContent=r.seed===null?"Shared":String(r.seed);tr.append(seed);for(const m of ["nll","kappa","wrong_label","accuracy"]){const td=document.createElement("td");td.textContent=format(r[m],m,!(r.extension&&m==="kappa"));tr.append(td);}body.append(tr);}
  if(!visible.length){const tr=document.createElement("tr"),td=document.createElement("td");td.colSpan=7;td.style.textAlign="left";td.textContent="No cached cases match. Try All cached cases or another protocol.";tr.append(td);body.append(tr);}
  el("result-count").textContent=visible.length+" matching cases · "+Math.min(limit,visible.length)+" shown";el("show-more").hidden=visible.length<=limit;el("download-csv").disabled=!visible.length;el("cohort-filter").disabled=el("protocol-filter").value==="within16h/test";
  for(const b of document.querySelectorAll("[data-sort]"))b.closest("th").setAttribute("aria-sort",b.dataset.sort===sortKey?(sortSign===1?"ascending":"descending"):"none");
}
function download(){const cols=["case_id","protocol","model","target","seed","nll","kappa","wrong_label","accuracy"],csv=[cols.join(","),...visible.map(r=>cols.map(c=>JSON.stringify(r[c]??"")).join(","))].join("\n"),url=URL.createObjectURL(new Blob([csv],{type:"text/csv;charset=utf-8"})),a=document.createElement("a");a.href=url;a.download="hudec_"+el("protocol-filter").value.replaceAll("/","_")+".csv";a.click();URL.revokeObjectURL(url);}
async function init(){
  try{const response=await fetch("data/cases.json");if(!response.ok)throw new Error("HTTP "+response.status);const data=await response.json();rows=data.cases;for(const p of data.protocols)option(el("protocol-filter"),p,label(p));el("protocol-filter").value="external/low-pass/source_nonoverlap";for(const m of [...new Set(rows.map(r=>r.model))].sort())option(el("model-filter"),m,names[m]||m);
    for(const id of ["protocol-filter","cohort-filter","model-filter","seed-filter","case-search"])el(id).addEventListener(id==="case-search"?"input":"change",()=>{limit=50;render();});
    document.querySelectorAll("[data-sort]").forEach(b=>b.addEventListener("click",()=>{if(sortKey===b.dataset.sort)sortSign*=-1;else{sortKey=b.dataset.sort;sortSign=1;}render();}));
    el("show-more").addEventListener("click",()=>{limit+=50;render();});el("download-csv").addEventListener("click",download);
    el("view-within").addEventListener("click",()=>{el("protocol-filter").value="within16h/test";el("cohort-filter").value="all";el("model-filter").value="all";el("seed-filter").value="all";el("case-search").value="";limit=50;render();});
    el("copy-citation").addEventListener("click",async()=>{try{await navigator.clipboard.writeText(el("bibtex").textContent);el("copy-citation").textContent="Copied";}catch(e){el("copy-citation").textContent="Select and copy the citation below";}});render();
  }catch(e){el("result-count").textContent="Results could not load. Open this page through a local HTTP server or use the repository data files.";console.error(e);}
}
init();
