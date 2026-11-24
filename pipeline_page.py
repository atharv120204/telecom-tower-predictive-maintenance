"""The Pipeline page (/pipeline): how a photo goes through the model, the model versions, and training a
new version from your own labelled photos. Served by app.py; data comes from /api/pipeline and /api/train/*."""


def page(base_css, logo_html):
    return PAGE.replace("/*BASE_CSS*/", base_css).replace("<!--LOGO-->", logo_html)


PAGE = r"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Pipeline · Tower Fault Detection</title><style>/*BASE_CSS*/
.top{position:sticky;top:0;z-index:5;display:flex;align-items:center;gap:16px;padding:12px 28px;background:var(--panel);border-bottom:1px solid var(--line)}
.top .sep{width:1px;height:26px;background:var(--line)}
.top .prod{font-size:16px;font-weight:600;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;min-width:0}
.top .spacer{flex:1}.who{font-size:13.5px;color:var(--muted);white-space:nowrap}
a.btn{font:inherit;text-decoration:none;border-radius:8px;border:1px solid var(--line);background:var(--sunk);color:var(--text);padding:8px 14px;white-space:nowrap}
a.btn:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
main{padding:28px 28px 70px;max-width:1040px;margin:0 auto}
h1{font-size:26px;margin:0 0 4px}h2{font-size:20px;margin:0 0 4px}
.sub{color:var(--muted);margin:0 0 18px;font-size:14.5px;max-width:72ch}
section{margin-top:34px}
.flow{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:22px;margin-top:14px;counter-reset:st}
.stage{position:relative;background:var(--panel);border:1px solid var(--line);border-radius:var(--radius);padding:14px 14px 12px;display:flex;flex-direction:column;gap:6px}
.stage:not(:last-child)::after{content:"";position:absolute;right:-17px;top:50%;width:12px;height:12px;border-top:2px solid var(--muted);border-right:2px solid var(--muted);transform:translateY(-50%) rotate(45deg)}
.stage .n{counter-increment:st;font-size:11.5px;font-weight:700;letter-spacing:.05em;text-transform:uppercase;color:var(--accent)}
.stage .n::before{content:"Step " counter(st)}
.stage b{font-size:15.5px}.stage p{margin:0;font-size:13px;color:var(--muted)}
.metric{margin-top:auto;padding-top:8px;border-top:1px solid var(--line);font-size:12.5px;color:var(--muted)}
.metric strong{display:block;font-size:19px;color:var(--text)}
.tag{display:inline-block;font:600 11.5px/1.2 ui-monospace,Consolas,monospace;background:var(--sunk);border-radius:5px;padding:2px 6px;color:var(--text)}
.after{margin-top:14px;background:var(--accent-soft);border-radius:var(--radius);padding:12px 14px;font-size:14px}
.sevgrid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px;margin-top:12px}
.sevc{background:var(--panel);border:1px solid var(--line);border-left-width:4px;border-radius:var(--radius);padding:12px 14px;font-size:13.5px}
.sevc b{display:block;font-size:15px;margin-bottom:2px}.sevc span{color:var(--muted)}
.sevc.urgent{border-left-color:var(--bad)}.sevc.urgent b{color:var(--bad)}
.sevc.attention{border-left-color:var(--warn)}.sevc.attention b{color:var(--warn)}
.sevc.good{border-left-color:var(--ok)}.sevc.good b{color:var(--ok)}
.facts{display:grid;grid-template-columns:200px minmax(0,1fr);gap:10px 18px;background:var(--panel);border:1px solid var(--line);border-radius:var(--radius);padding:16px 18px;margin-top:12px;font-size:14px}
.facts dt{color:var(--muted)}.facts dd{margin:0}
.cbars{display:grid;grid-template-columns:140px minmax(0,1fr) 40px;gap:5px 10px;align-items:center;font-size:13px;margin-top:6px;max-width:520px}
.track{height:8px;background:var(--sunk);border-radius:4px;overflow:hidden}.fill{height:100%;background:var(--accent);border-radius:4px}
.cbars .num{text-align:right;color:var(--muted);font-variant-numeric:tabular-nums}
.tbl{width:100%;border-collapse:collapse;background:var(--panel);border:1px solid var(--line);border-radius:var(--radius);overflow:hidden;margin-top:12px;font-size:14px}
.tbl th,.tbl td{text-align:left;padding:10px 12px;border-bottom:1px solid var(--line);vertical-align:top}
.tbl th{font-size:12px;font-weight:600;letter-spacing:.04em;text-transform:uppercase;color:var(--muted);background:var(--sunk)}
.tbl tr:last-child td{border-bottom:0}.tbl td small{display:block;color:var(--muted);font-size:12.5px}
.tbl .num{font-variant-numeric:tabular-nums}
.pill{font-size:12px;font-weight:600;padding:2px 9px;border-radius:99px;background:var(--sunk);color:var(--muted);white-space:nowrap}
.pill.on{color:var(--ok);background:var(--ok-soft)}
.panel{background:var(--panel);border:1px solid var(--line);border-radius:var(--radius);padding:18px 20px;margin-top:12px}
.steps{margin:0;padding-left:20px;font-size:14px;display:grid;gap:6px}
.fchips{display:flex;flex-wrap:wrap;gap:6px;margin:8px 0 2px}
.fchip{display:inline-flex;align-items:center;gap:6px;font-size:13px;padding:4px 10px;border-radius:7px;background:var(--sunk)}
.fchip b{font-variant-numeric:tabular-nums}.fchip.zero{opacity:.6}
svg.ic{width:15px;height:15px;fill:var(--warn);flex:none}
.lbl2{display:block;font-size:13px;font-weight:600;margin:16px 0 6px}
.frow{display:flex;gap:8px}.frow input{flex:1}
input:not([type=checkbox]):not([type=radio]){font:inherit;font-size:14px;color:var(--text);background:var(--sunk);border:1px solid var(--line);border-radius:8px;padding:8px 10px;min-width:0}
input:focus-visible{outline:2px solid var(--accent);outline-offset:1px}
.chk{display:flex;align-items:flex-start;gap:8px;font-size:14px;margin:12px 0 0;cursor:pointer}.chk input{accent-color:var(--accent);width:16px;height:16px;margin-top:2px;flex:none}
.chk small{display:block;color:var(--muted);font-size:12.5px}
.opts{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:10px;margin-top:6px}
.opt{display:flex;gap:10px;align-items:flex-start;border:1px solid var(--line);border-radius:10px;padding:10px 12px;cursor:pointer}
.opt:has(input:checked){border-color:var(--accent);background:var(--accent-soft)}
.opt>input{margin-top:3px;accent-color:var(--accent);width:16px;height:16px;flex:none}
.opt b{display:block;font-size:14.5px}.opt small{display:block;color:var(--muted);font-size:12.5px}
.scan{margin-top:12px;font-size:13.5px}.scan .warn{color:var(--warn)}
.note{margin-top:16px;padding:10px 12px;border-radius:8px;background:var(--warn-soft);font-size:13.5px}
.go{display:flex;align-items:center;gap:12px;flex-wrap:wrap;margin-top:16px}.go .muted{font-size:13.5px}
.spin{display:inline-block;width:12px;height:12px;border:2px solid currentColor;border-right-color:transparent;border-radius:50%;animation:spin .8s linear infinite;vertical-align:-2px;margin-right:7px;flex:none}
@keyframes spin{to{transform:rotate(360deg)}}
.prog{height:8px;background:var(--sunk);border-radius:4px;overflow:hidden;margin:12px 0 10px}
.prog i{display:block;height:100%;background:var(--accent);border-radius:4px;transition:width .6s}
.prog.ind i{width:35%;animation:ind 1.3s ease-in-out infinite}
@keyframes ind{from{transform:translateX(-100%)}to{transform:translateX(290%)}}
@media (prefers-reduced-motion:reduce){.spin{animation-duration:2.5s}.prog.ind i{animation-duration:3s}}
.run-h{display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap}.run-h b{font-size:16px}
.meta{color:var(--muted);font-size:13px;display:grid;gap:3px}.meta code{word-break:break-all}
.cmp{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:12px;margin-top:12px}
.cmpc{border:1px solid var(--line);border-radius:10px;padding:12px 14px}
.cmpc h3{font-size:13.5px;margin:0 0 8px;color:var(--muted);font-weight:600}
.cmpc .row{display:grid;grid-template-columns:80px minmax(0,1fr) 92px;gap:8px;align-items:center;font-size:13.5px;margin:4px 0}
.cmpc .row .num{text-align:right;font-variant-numeric:tabular-nums}
.fill.old{background:var(--muted)}
.verdict-line{font-size:14px;margin-top:10px}
.toast{position:fixed;left:50%;bottom:24px;transform:translateX(-50%);z-index:60;background:var(--text);color:var(--bg);padding:11px 18px;border-radius:10px;font-size:14px;box-shadow:0 10px 30px rgba(0,0,0,.25);transition:opacity .4s;max-width:calc(100vw - 32px)}
.toast.out{opacity:0}
dialog.pkd{width:min(640px,calc(100vw - 24px));padding:0;border:1px solid var(--line);border-radius:16px;background:var(--panel);color:var(--text)}
dialog.pkd::backdrop{background:rgba(10,12,16,.55)}
.pkd .in{padding:18px 20px;display:flex;flex-direction:column;gap:10px}.pkd h3{margin:0;font-size:17px}
.pkhead{display:flex;gap:8px}.pkhead input{flex:1}
.pklist{border:1px solid var(--line);border-radius:10px;overflow:auto;height:min(340px,50vh);background:var(--bg)}
.pklist button{display:flex;align-items:center;gap:10px;width:100%;text-align:left;border:0;border-bottom:1px solid var(--line);border-radius:0;background:none;padding:9px 12px;font-size:14px}
.pklist button:hover{background:var(--accent-soft)}
.pkfoot{display:flex;gap:8px;align-items:center;flex-wrap:wrap}.pkfoot .hint{flex:1;margin:0;color:var(--muted);font-size:13px}
.empty{color:var(--muted);text-align:center;padding:24px 0;font-size:14px}
button.danger{color:var(--bad)}
@media (max-width:900px){.flow{grid-template-columns:1fr;gap:20px}.stage:not(:last-child)::after{right:auto;left:50%;top:auto;bottom:-15px;transform:translateX(-50%) rotate(135deg)}}
@media (max-width:820px){.top{padding:10px 16px;gap:10px;flex-wrap:wrap}.who,.top .sep{display:none}.top .prod{order:5;flex-basis:100%;font-size:14.5px}
main{padding:20px 16px 56px}.sevgrid,.cmp,.opts{grid-template-columns:1fr}.facts{grid-template-columns:1fr;gap:2px}.facts dd{margin-bottom:10px}
.tbl thead{display:none}.tbl tr{display:block;border-bottom:1px solid var(--line);padding:6px 0}.tbl td{display:block;border:0;padding:4px 12px}}
</style></head><body>
<header class="top"><!--LOGO--><span class="sep" aria-hidden="true"></span><span class="prod">Telecom Tower Fault Detection</span><span class="spacer"></span>
 <span class="who" id="who"></span><a class="btn" href="/">Sandbox</a><button id="logout">Sign out</button></header>
<main>
 <h1>Pipeline</h1>
 <p class="sub">How every photo is checked, in the Sandbox and in deployments, which model version is in use, and how to train a new version on your own photos.</p>

 <section aria-labelledby="h-flow"><h2 id="h-flow">How a photo is checked</h2>
  <div class="flow" id="flow"></div>
  <div class="after"><b>In a deployment</b>, each photo is then copied into its verdict folder, the report is written and the summary notification is sent. The original photo is never moved or changed.</div>
 </section>

 <section aria-labelledby="h-sev"><h2 id="h-sev">Verdicts and severity</h2>
  <p class="sub" style="margin-bottom:0">Notifications and reports group verdicts by how soon someone needs to act. Each verdict has its own output folder in a deployment.</p>
  <div class="sevgrid" id="sev"></div>
 </section>

 <section aria-labelledby="h-model"><h2 id="h-model">The model</h2><dl class="facts" id="facts"></dl></section>

 <section aria-labelledby="h-ver"><h2 id="h-ver">Versions</h2>
  <p class="sub" style="margin-bottom:0">Training never changes an existing version. It adds a new one, and you choose which version the Sandbox and deployments use.</p>
  <div id="vers"></div>
 </section>

 <section aria-labelledby="h-train"><h2 id="h-train">Train a new version</h2>
  <p class="sub" style="margin-bottom:0">Teach the fault model with your own labelled photos, for example the kinds of towers or faults it gets wrong.</p>
  <div id="train"></div>
 </section>
</main>
<dialog class="pkd" id="pk" aria-labelledby="pkt"><div class="in"><h3 id="pkt">Choose the training folder</h3>
 <div class="pkhead"><button type="button" id="pkup">&#8593; Up</button><input id="pkpath" spellcheck="false" aria-label="Folder path"><button type="button" id="pkgo">Go</button></div>
 <div class="pklist" id="pklist"></div>
 <div class="pkfoot"><span class="hint" id="pkinfo"></span><button type="button" id="pkcancel">Cancel</button><button type="button" class="primary" id="pkok">Use this folder</button></div></div></dialog>
<script>
const $=id=>document.getElementById(id);
const esc=s=>String(s==null?'':s).replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const pct=p=>Math.round(p*100)+'%';
const SPIN='<span class="spin" aria-hidden="true"></span>';
const FOLD='<svg class="ic" viewBox="0 0 24 24" aria-hidden="true"><path d="M10 4l2 2h8a2 2 0 0 1 2 2v10a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2V6a2 2 0 0 1 2-2z"/></svg>';
const CLASSES=['clean','coating_peeling','fire','rust_corrosion','structural_failure'];
const FOLDER={clean:'Clean',coating_peeling:'Coating peeling',fire:'Fire',rust_corrosion:'Rust and corrosion',structural_failure:'Structural failure'};
let P=null,T={folder:'',scan:null,include_base:true,epochs:2},tT=null,lastState=null;
async function api(u,o){const r=await fetch(u,o);if(r.status===401){location.replace('/login');throw new Error('Signed out')}return r}
const post=(u,b)=>api(u,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(b||{})}).then(r=>r.json());
function toast(t){const el=document.createElement('div');el.className='toast';el.setAttribute('role','status');el.textContent=t;document.body.appendChild(el);
 setTimeout(()=>el.classList.add('out'),4200);setTimeout(()=>el.remove(),4700)}
$('logout').onclick=async()=>{await fetch('/api/logout',{method:'POST'});location.replace('/login')};
const vlabel=n=>n?'v'+String(n).split('_v').pop():'';

async function load(){
 const me=await (await api('/api/me')).json();$('who').textContent=me.user;
 P=await (await api('/api/pipeline')).json();
 renderFlow();renderSev();renderFacts();renderVers();renderTrain(P.training)}

function renderFlow(){const m=P.model,g=P.gate_data,n=(g.tower||0)+(g.no_tower||0);
 const st=(t,body,metric)=>'<div class="stage"><span class="n"></span><b>'+t+'</b><p>'+body+'</p>'+(metric?'<div class="metric">'+metric+'</div>':'')+'</div>';
 $('flow').innerHTML=
  st('Photo in','From the Sandbox, or new photos in a deployment\'s watched folder. Scaled to 512 px on the long side before the model sees it.','<span>Runs on this computer. Photos are not sent anywhere.</span>')
 +st('Tower check','Is there a telecom tower, or a close-up of tower steel? Power pylons, utility poles, cranes and buildings do not count. Under 50% means <b>No telecom tower</b> and the photo stops here.',
    '<strong>'+(m.gate_acc!=null?pct(m.gate_acc):'n/a')+'</strong>right on unseen photos &middot; <span class="tag">qwen_gate_v1</span>')
 +st('Fault check','Picks one of 5 verdicts by scoring the answers A to E in a single pass, then writes one sentence about what it sees.',
    '<strong>'+(m.fault_acc!=null?pct(m.fault_acc):'n/a')+'</strong>'+esc(m.fault_note)+' &middot; <span class="tag">'+esc(m.version||'')+'</span>')
 +st('Confidence check','If the top verdict is under '+pct(P.low_conf)+', a deployment puts the photo in <b>Needs manual review</b> and the Sandbox flags it as low confidence.','')
 +st('Verdict','The verdict and its severity decide the output folder, the report row and what the notification says.','<span>Fire and structural failure need immediate action.</span>')}

function renderSev(){
 const c=(k,t,items,s)=>'<div class="sevc '+k+'"><b>'+t+'</b>'+items+'<br><span>'+s+'</span></div>';
 $('sev').innerHTML=c('urgent','Immediate action','Fire &middot; Structural failure','Folders: Fire, Structural failure')
  +c('attention','Attention soon','Rust / corrosion &middot; Coating peeling','Folders: Rust and corrosion, Coating peeling')
  +c('good','Good','Clean','Folder: Clean. Also: No telecom tower, Needs manual review')}

function bars(counts,order){const max=Math.max(1,...Object.values(counts));
 return '<div class="cbars">'+order.filter(k=>k in counts).map(k=>'<span>'+esc(P.classes[k]||(k==='tower'?'Telecom tower':k==='no_tower'?'No telecom tower':k))+'</span><div class="track"><div class="fill" style="width:'+(100*counts[k]/max).toFixed(1)+'%"></div></div><span class="num">'+counts[k]+'</span>').join('')+'</div>'}
function renderFacts(){const f=P.fault_data,g=P.gate_data,nf=Object.values(f).reduce((a,b)=>a+b,0),ng=Object.values(g).reduce((a,b)=>a+b,0);
 const dd=(t,v)=>'<dt>'+t+'</dt><dd>'+v+'</dd>';
 $('facts').innerHTML=dd('Base model','Qwen3.5-9B vision-language model, 4-bit, running on this computer\'s GPU')
  +dd('How it was taught','Small LoRA adapters (rank 16, about 100 MB each) trained on top of the frozen base model: one for the tower check, one for faults. Swapping versions only swaps the fault adapter.')
  +dd('Fault version in use','<span class="tag">'+esc(P.model.version||'none')+'</span>')
  +dd('Fault training photos (v1)',nf+' labelled photos from drones, inspections and the web'+bars(f,CLASSES))
  +dd('Tower check training photos',ng+' photos, including power pylons as "no tower"'+bars(g,['tower','no_tower']))
  +dd('How versions are compared','Every new version is scored on the same '+P.check_n+' unseen tower photos (user_tests), next to the version in use, plus on 20% of your own photos kept aside from training.')}

function score(e,k){const x=e&&e[k];if(!x||!x.n)return null;return x}
function renderVers(){const vs=P.versions;
 if(!vs.length){$('vers').innerHTML='<p class="empty">No versions found.</p>';return}
 $('vers').innerHTML='<table class="tbl"><thead><tr><th>Version</th><th>Trained</th><th>Photos</th><th>Score on check photos</th><th></th></tr></thead><tbody>'
 +vs.map(v=>{const c=score(v.eval,'check'),u=score(v.eval,'user');
  const sc=c?'<span class="num">'+c.new+' / '+c.n+' ('+pct(c.new/c.n)+')</span>'+(c.old!=null?'<small>'+esc(vlabel(v.eval.compared_with))+' scored '+c.old+' / '+c.n+' on the same photos</small>':'')
    +(u?'<small>Your photos kept aside: '+u.new+' / '+u.n+(u.old!=null?' (was '+u.old+')':'')+'</small>':'')
   :v.name==='qwen_lora_v1'&&P.model.version==='qwen_lora_v1'?'<span class="muted">'+pct(P.model.fault_acc)+' on 133 held-out photos</span>':'<span class="muted">n/a</span>';
  return '<tr><td><b>'+esc(v.label)+'</b> <span class="tag">'+esc(v.name)+'</span>'+(v.note?'<small>'+esc(v.note)+'</small>':'')
   +(v.source_folder?'<small>From <code>'+esc(v.source_folder)+'</code></small>':'')+'</td>'
   +'<td>'+esc(v.created)+(v.created_by?'<small>by '+esc(v.created_by)+'</small>':'')+(v.minutes?'<small>'+v.minutes+' min training</small>':'')+'</td>'
   +'<td class="num">'+(v.n_train||'')+(v.n_user_train?'<small>'+v.n_user_train+' of yours'+(v.include_base?' + the original 525':'')+'</small>':'')+'</td>'
   +'<td>'+sc+'</td><td>'+(v.active?'<span class="pill on">In use</span>':'<button type="button" data-use="'+esc(v.name)+'">Use this version</button>')+'</td></tr>'}).join('')
 +'</tbody></table>';
 $('vers').querySelectorAll('[data-use]').forEach(b=>b.onclick=()=>useVersion(b.dataset.use,b))}
async function useVersion(name,b){if(!confirm('Switch the Sandbox and deployments to '+vlabel(name)+'? The model reloads, which takes about a minute.'))return;
 if(b){b.disabled=true;b.innerHTML=SPIN+'Switching...'}
 const d=await post('/api/train/activate',{version:name});
 if(d.error){alert(d.error);if(b){b.disabled=false;b.textContent='Use this version'}return}
 toast('Switched to '+vlabel(name)+'. The model is reloading (about a minute).');await load()}

// ---------------- training ----------------
function renderTrain(s){clearTimeout(tT);lastState=s.state;
 const busy=s.state==='preparing'||s.state==='running';
 let top='';
 if(busy)top=runCard(s);
 else if(s.state==='done'&&s.result)top=doneCard(s);
 else if(s.state==='failed')top='<div class="panel"><b class="err">Training '+esc(vlabel(s.version))+' failed</b><p class="muted" style="margin:6px 0 0;font-size:13.5px">'+esc(s.error)+'</p><p class="muted" style="margin:6px 0 0;font-size:13px">The version in use did not change.</p></div>';
 else if(s.state==='cancelled')top='<div class="panel"><b>Training '+esc(vlabel(s.version))+' was cancelled.</b> <span class="muted">The version in use did not change.</span></div>';
 $('train').innerHTML=top+(busy?'':formHTML());
 if(busy){$('tcancel').onclick=cancelTrain;tT=setTimeout(pollTrain,2000)}
 else{bindForm();if(s.state==='done'&&s.result){const u=$('tuse');if(u)u.onclick=()=>useVersion(s.version,u)}}}
async function pollTrain(){try{const s=await (await api('/api/train/status')).json();
 if((s.state==='done'||s.state==='failed'||s.state==='cancelled')&&lastState!==s.state){P=await (await api('/api/pipeline')).json();renderFlow();renderFacts();renderVers();
  if(s.state==='done')toast(vlabel(s.version)+' is trained. Compare the scores, then choose whether to use it.')}
 if(s.state==='preparing'||s.state==='running'){const keep=$('train').querySelector('.runcard');if(keep){keep.outerHTML=runCard(s);$('tcancel').onclick=cancelTrain;lastState=s.state;tT=setTimeout(pollTrain,2000);return}}
 renderTrain(s)}catch(e){tT=setTimeout(pollTrain,4000)}}
function mins(sec){if(sec==null)return '';const m=Math.round(sec/60);return m<1?'under a minute':m===1?'about 1 minute':'about '+m+' minutes'}
function runCard(s){let bar='<div class="prog ind"><i></i></div>',line=esc(s.stage);
 if(s.stage==='Training'&&s.steps){bar='<div class="prog"><i style="width:'+Math.max(2,100*s.step/s.steps).toFixed(1)+'%"></i></div>';
  line='Training: step '+s.step+' of '+s.steps+(s.loss!=null?' &middot; loss '+s.loss:'')+(s.eta_s!=null?' &middot; '+mins(s.eta_s)+' left':'')}
 else if(s.total){bar='<div class="prog"><i style="width:'+Math.max(2,100*s.done/s.total).toFixed(1)+'%"></i></div>';line=esc(s.stage)+': '+s.done+' of '+s.total}
 const started=new Date(s.started*1000).toLocaleTimeString([],{hour:'2-digit',minute:'2-digit'});
 return '<div class="panel runcard"><div class="run-h"><b>'+SPIN+'Training '+esc(vlabel(s.version))+'</b><button type="button" class="danger" id="tcancel">Cancel training</button></div>'
  +bar+'<div style="font-size:14px">'+line+'</div><div class="meta" style="margin-top:8px">'
  +'<span>Started '+started+' by '+esc(s.user)+' &middot; usually about '+s.estimate_min+' minutes in total</span>'
  +'<span>From <code>'+esc(s.folder)+'</code> &middot; '+s.n_user+' of your photos'+(s.n_held?' ('+s.n_held+' kept aside for scoring)':'')+(s.include_base?' + the original 525':'')+'</span>'
  +'<span>The Sandbox and deployment checks are paused until it finishes. The version in use does not change unless you choose the new one.</span></div></div>'}
function cmpRow(lbl,a,n,old){return '<div class="row"><span>'+lbl+'</span><div class="track"><div class="fill'+(old?' old':'')+'" style="width:'+(100*a/n).toFixed(1)+'%"></div></div><span class="num">'+a+' / '+n+' ('+pct(a/n)+')</span></div>'}
function doneCard(s){const v=s.result,e=v.eval||{},c=score(e,'check'),u=score(e,'user'),old=vlabel(e.compared_with)||'current';
 const box=(t,x)=>x?'<div class="cmpc"><h3>'+t+'</h3>'+cmpRow(esc(v.label)+' (new)',x.new,x.n,false)+(x.old!=null?cmpRow(esc(old),x.old,x.n,true):'')+'</div>':'';
 let verdict='';
 if(c&&c.old!=null){verdict=c.new>c.old?'The new version got more check photos right.':c.new===c.old?'Both versions got the same number of check photos right.':'<span class="err">The new version got fewer check photos right.</span> Keeping '+esc(old)+' is safer unless it fixes the photos you care about.'}
 return '<div class="panel"><div class="run-h"><b>'+esc(v.label)+' is trained</b><span class="muted" style="font-size:13px">'+(v.minutes?v.minutes+' min training':'')+'</span></div>'
  +'<div class="cmp">'+box('The '+(c?c.n:'')+' check photos',c)+box('Your photos kept aside ('+(u?u.n:0)+')',u)+'</div>'
  +(u?'':'<p class="muted" style="font-size:13px;margin:10px 0 0">None of your photos were kept aside: a class needs 5 or more photos for some to be held back for scoring.</p>')
  +(verdict?'<div class="verdict-line">'+verdict+'</div>':'')
  +'<div class="go">'+(v.active?'<span class="pill on">In use</span>':'<button type="button" class="primary" id="tuse">Use '+esc(v.label)+' now</button><span class="muted">Or keep using '+esc(vlabel(P.model.version))+'. You can switch any time in Versions above.</span>')+'</div></div>'}
function formHTML(){return '<div class="panel"><ol class="steps">'
 +'<li>Put your photos in a folder with <b>one subfolder per verdict</b>. Name them like this (only the ones you have):<div class="fchips">'+CLASSES.map(k=>'<span class="fchip">'+FOLD+esc(FOLDER[k])+'</span>').join('')+'</div>'
 +'<span class="muted" style="font-size:13px">A deployment\'s output folder already has this layout. Move any photos the model sorted wrongly into the right folder, then pick it here. "No telecom tower" and "Needs manual review" are skipped.</span></li>'
 +'<li>Choose that folder, check what was found, and start.</li></ol>'
 +fixesHTML()
 +'<label class="lbl2" for="tf">Training folder</label><div class="frow"><input id="tf" placeholder="Browse, or paste a folder path" spellcheck="false" autocomplete="off"><button type="button" id="tbrowse">Browse...</button></div>'
 +'<div class="scan" id="tscan"></div>'
 +'<label class="chk"><input type="checkbox" id="tbase"'+(T.include_base?' checked':'')+'><span>Also train on the original 525 photos (recommended)<small>Keeps what the model already knows. Without them it learns only from your photos and may get worse on everything else.</small></span></label>'
 +'<div class="lbl2">Training length</div><div class="opts">'
 +'<label class="opt"><input type="radio" name="tep" value="2"'+(T.epochs===2?' checked':'')+'><span><b>Standard</b><small>Each photo is seen about twice. Same as v1.</small></span></label>'
 +'<label class="opt"><input type="radio" name="tep" value="1"'+(T.epochs===1?' checked':'')+'><span><b>Quick</b><small>Half the time, usually a little less accurate.</small></span></label></div>'
 +'<div class="note">While it trains, the Sandbox and deployment checks pause, because training needs the whole graphics card. Due checks run as soon as it finishes.</div>'
 +'<div class="go"><button type="button" class="primary" id="tstart" disabled>Start training</button><span class="muted" id="test"></span></div><div class="err" id="terr" role="alert" style="margin-top:8px;font-size:13.5px"></div></div>'}
// TRIAL FEATURE (2026-11-24): photos corrected with "Wrong? Fix it" in the Sandbox. revert_fixit.py removes this.
function fixesHTML(){const f=P.fixes,sp=(f&&f.spot_photos)||0;if(!f||(!f.total&&!sp))return '<div class="note" style="margin-top:0">Tip: photos you correct with "Wrong? Fix it", and fault areas you draw with "Draw it", are collected in one folder you can train from here.</div>';
 const tower=f.total-(f.by_class.no_tower||0)+sp,parts=[];
 if(f.total)parts.push(f.total+' corrected photo'+(f.total===1?'':'s')+' ('+Object.entries(f.by_class).map(([k,n])=>esc(k==='no_tower'?'No telecom tower':((P.classes||{})[k]||k))+' '+n).join(', ')+')');
 if(sp)parts.push(sp+' fault area'+(sp===1?'':'s')+' you drew');
 return '<div class="note" style="margin-top:0"><b>'+tower+' fix'+(tower===1?'':'es')+' ready to train:</b> '+parts.join(' and ')+'. '
  +'They already apply to photos that look almost the same; training a new version teaches them to the model itself.'
  +(f.by_class.no_tower?' "No telecom tower" fixes are not used for fault training.':'')
  +(tower<5?' Training needs at least 5 tower photos ('+tower+' so far).':'')
  +'<div style="margin-top:8px"><button type="button" id="tfix"'+(tower?'':' disabled')+'>Train now from my fixes</button></div></div>'}
function bindForm(){$('tf').value=T.folder;
 if($('tfix'))$('tfix').onclick=()=>{T.folder=P.fixes.folder;$('tf').value=T.folder;scan()};
 $('tf').oninput=()=>{T.folder=$('tf').value.trim().replace(/^"|"$/g,'');clearTimeout(T.t);T.t=setTimeout(scan,500)};
 $('tbrowse').onclick=()=>openPicker(T.folder);
 $('tbase').onchange=e=>{T.include_base=e.target.checked;est()};
 document.querySelectorAll('input[name=tep]').forEach(r=>r.onchange=()=>{T.epochs=+r.value;est()});
 $('tstart').onclick=startTrain;
 if(T.folder)scan()}
async function scan(){const el=$('tscan');if(!el)return;if(!T.folder){el.innerHTML='';T.scan=null;est();return}
 el.innerHTML='<span class="muted">'+SPIN+'Looking at the folder...</span>';
 const d=await post('/api/train/scan',{folder:T.folder});if(!$('tscan'))return;
 if(d.error){el.innerHTML='<span class="err">'+esc(d.error)+'</span>';T.scan=null;est();return}
 T.scan=d;
 el.innerHTML='<div class="fchips">'+CLASSES.map(k=>'<span class="fchip'+(d.counts[k]?'':' zero')+'">'+esc(FOLDER[k])+' <b>'+d.counts[k]+'</b></span>').join('')+'</div>'
  +'<div>'+d.total+' labelled photo'+(d.total===1?'':'s')+' found.'+(d.total>=5?' About 20% of each class with 5 or more photos is kept aside to score the new version.':'')+'</div>'
  +d.skipped.map(x=>'<div class="muted">Skipped "'+esc(x.name)+'" ('+x.n+'): '+esc(x.why)+'.</div>').join('')
  +d.unknown.map(x=>'<div class="warn">Skipped "'+esc(x.name)+'" ('+x.n+' photo'+(x.n===1?'':'s')+'): the folder name is not a verdict. Rename it to one of the names above to use it.</div>').join('')
  +(d.loose?'<div class="warn">'+d.loose+' photo'+(d.loose===1?' is':'s are')+' loose in the folder itself and will be skipped. Move '+(d.loose===1?'it':'them')+' into a verdict subfolder.</div>':'')
  +d.errors.map(x=>'<div class="err">'+esc(x)+'</div>').join('');
 est()}
function est(){const b=$('tstart');if(!b)return;const ok=T.scan&&!T.scan.errors.length;b.disabled=!ok;
 $('test').textContent=ok?'About '+T.scan.estimate_min[String(T.epochs)][T.include_base?'True':'False']+' minutes for '+(T.scan.total+(T.include_base?525:0))+' photos.':''}
async function startTrain(){const b=$('tstart');$('terr').textContent='';b.disabled=true;b.innerHTML=SPIN+'Starting...';
 const d=await post('/api/train/start',{folder:T.folder,include_base:T.include_base,epochs:T.epochs});
 if(d.error){b.disabled=false;b.textContent='Start training';$('terr').textContent=d.error;return}
 renderTrain(d);$('train').scrollIntoView({behavior:'smooth',block:'start'})}
async function cancelTrain(){if(!confirm('Cancel training? Nothing is saved and the version in use stays the same.'))return;
 $('tcancel').disabled=true;const d=await post('/api/train/cancel');if(d.error)alert(d.error);pollTrain()}

// ---------------- folder picker ----------------
let pkPath='',pkParent=null;
function openPicker(p){$('pk').showModal();pkLoad(p||'')}
async function pkLoad(p){const d=await (await api('/api/fs?path='+encodeURIComponent(p))).json();
 if(d.error){$('pkinfo').innerHTML='<span class="err">'+esc(d.error)+'</span>';return}
 pkPath=d.path;pkParent=d.parent;$('pkpath').value=d.path;$('pkup').disabled=d.parent===null;$('pkok').disabled=!d.path;
 $('pklist').innerHTML=d.dirs.length?d.dirs.map(x=>'<button type="button" data-p="'+esc(x.path)+'">'+FOLD+esc(x.name)+(x.drive?' <span class="muted">drive</span>':'')+'</button>').join(''):'<p class="empty">No folders in here.</p>';
 $('pklist').querySelectorAll('[data-p]').forEach(b=>b.onclick=()=>pkLoad(b.dataset.p));
 $('pkinfo').textContent=d.path?d.dirs.length+' subfolder'+(d.dirs.length===1?'':'s'):'Pick a place or a drive to start.'}
$('pkup').onclick=()=>pkLoad(pkParent==null?'':pkParent);
$('pkgo').onclick=()=>pkLoad($('pkpath').value.trim().replace(/^"|"$/g,''));
$('pkpath').onkeydown=e=>{if(e.key==='Enter'){e.preventDefault();$('pkgo').click()}};
$('pkcancel').onclick=()=>$('pk').close();
$('pkok').onclick=()=>{T.folder=pkPath;$('pk').close();$('tf').value=pkPath;scan()};
load();
</script></body></html>"""
