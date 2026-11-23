"""The labelling page, local: who spoke each phrase, and the text corrected where the recognition got it wrong.
The labels are the ground truth `chatnotes eval` measures against.

  chatnotes label notes/            -> http://127.0.0.1:8765

Per recording (notes/<name>.json from `chatnotes run`, its audio notes/<name>.wav) the labels go to
notes/<name>.labels.json, with the phrase cut they were made on. The page:
  - plays the recording and follows it (scrolls, highlights the phrase), every word tinted by the speaker the machine
    gave it; tapping a phrase while it plays stops there, tapping while stopped plays from there
  - keys 1-9 = which speaker, X = several in one phrase, 0 = unsure; "+ 添加说话人" for more people
  - 🖊️ = a phrase the LLM proofreading changed (the recognised text on hover); "编辑" (or E) corrects any phrase
  - Alt/Shift + click a word splits a phrase before it; everything saves itself
The page's own words are Chinese (the tool was made for Chinese recordings).
"""
import html, json, os, re, time
from aiohttp import web

SR = 16000
PAUSE, MAX_LEN = 0.35, 8.0
END = tuple("。？！?!.，,；;—…")
_PUNCT = re.compile(r"[\s，。？！、,.?!;；:：\"“”'‘’（）()…—\-]+")
NAME_RE = re.compile(r"^[\w\-. ]+$")
DIR = {"d": "."}

STYLE = """body{font-family:-apple-system,system-ui,sans-serif;margin:0 auto;max-width:1100px;padding:0 16px 40px;color:#222}
header{display:flex;gap:16px;align-items:center;padding:12px 0;border-bottom:1px solid #eee;margin-bottom:12px}
header b{margin-right:auto;font-size:19px}a{color:#1e78ff;text-decoration:none}a.on{color:#222;font-weight:600}
table{border-collapse:collapse;width:100%;font-size:14px}td,th{padding:6px 8px;border-bottom:1px solid #f0f0f0;text-align:left;
vertical-align:top}th{color:#666;font-weight:500}.n{color:#888;font-size:12px}.ok{color:#0a7d2c}.bad{color:#b11}.warn{color:#b60}
.dot{display:inline-block;width:8px;height:8px;border-radius:50%;margin-right:5px}.on{background:#2b2}.off{background:#bbb}
button{padding:8px 14px;border:0;border-radius:7px;background:#1e78ff;color:#fff;font-size:14px}button.grey{background:#ddd;color:#222}
select,input{padding:7px;font-size:14px;border:1px solid #ccc;border-radius:7px}.box{background:#f6f7f9;border-radius:10px;padding:12px;margin:12px 0}
.msg{padding:10px;border-radius:8px;background:#fdeaea;color:#a11;margin:10px 0}.okmsg{background:#e3f6e8;color:#0a7d2c}
code{font-size:13px}"""


def phrases(rec):
    """short phrases: [{"s", "e", "w": [[word, s, e, auto speaker]]}]"""
    rows = []
    for seg in rec.get("segments") or []:
        ws = seg.get("words") or []
        if not ws:
            t0 = float(seg.get("at", 0))
            rows.append({"s": t0, "e": round(t0 + float(seg.get("len", 0)), 2),
                         "w": [[seg.get("text", ""), t0, round(t0 + float(seg.get("len", 0)), 2), ""]]})
            continue
        cur = None
        for w in ws:
            word, s, e = w[0], float(w[1]), float(w[2])
            spk = w[3] if len(w) > 3 else ""
            if not word.strip(" -–—"):          # Whisper's "-" marks a change of speaker: cut, drop it
                if cur:
                    rows.append(cur); cur = None
                continue
            word = word.lstrip(" -–—") if not cur else word
            if cur and (s - cur["e"] >= PAUSE or cur["w"][-1][0].rstrip().endswith(END)
                        or spk != cur["w"][-1][3] or e - cur["s"] > MAX_LEN):
                rows.append(cur); cur = None
            if cur is None:
                cur = {"s": s, "e": e, "w": []}
            cur["w"].append([word, s, e, spk]); cur["e"] = e
        if cur:
            rows.append(cur)
    return rows


def suggestions(rec, rows):
    """the proofreading's changes put on the phrases: a piece whose text the LLM changed (its recognised text kept in
    "asr_text") is aligned to its recognised words, and every change goes to the phrase it falls in (r["sug"]).
    Phrases already decided (r["sd"]) or corrected by hand (r["t"]) are left alone."""
    import difflib
    for x in rec.get("segments") or []:
        if not x.get("asr_text"):
            continue
        s, e = x["at"], x["at"] + x.get("len", 0)
        mine = [r for r in rows if r["s"] >= s - 0.05 and r["e"] <= e + 0.05]
        if not mine:
            continue
        texts = ["".join(w[0] for w in r["w"]) for r in mine]
        raw = "".join(texts)
        if _PUNCT.sub("", raw) != _PUNCT.sub("", x["asr_text"]):
            continue
        bounds, k = [], 0
        for t in texts:
            bounds.append((k, k + len(t))); k += len(t)
        edits = [[] for _ in mine]
        for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, raw, x["text"], autojunk=False).get_opcodes():
            if op == "equal":
                continue
            q = next((q for q, (a, b) in enumerate(bounds) if a <= i1 < b), len(mine) - 1)
            edits[q].append((i1 - bounds[q][0], i2 - bounds[q][0], x["text"][j1:j2]))
        for r, t, ed in zip(mine, texts, edits):
            if not ed or r.get("sd") or r.get("t"):
                continue
            new = t
            for a, b, rep in sorted(ed, reverse=True):
                new = new[:a] + rep + new[min(b, len(t)):]
            if _PUNCT.sub("", new) != _PUNCT.sub("", t):
                r["sug"] = new.strip()


PAGE_JS = r"""
const NAME=%NAME%, ROWS=%ROWS%, NAMES=%NAMES%;
const ALL='ABCDEFGHI';                                                            // up to 9 people: keys 1..9
const COL={A:'#d9a400',B:'#2a9d4b',C:'#1e78ff',D:'#c2410c',E:'#0891b2',F:'#be185d',G:'#4d7c0f',H:'#7c3aed',I:'#57534e','混':'#8a5cd6','?':'#999'};
const BG={A:'#fff4c2',B:'#ddf5dd',C:'#dde9ff',D:'#ffe4d1',E:'#d4f4fa',F:'#fde2ef',G:'#e6f4d0',H:'#ede4ff',I:'#ebe9e7'};
// the people of this recording: the named ones, the used ones, at least A and B; "+ 添加说话人" adds the next letter
let SPK=[...new Set(['A','B',...Object.keys(NAMES),...ROWS.map(r=>r.l).filter(l=>ALL.includes(l||'-'))])].filter(k=>ALL.includes(k)).sort();
SPK=ALL.slice(0,ALL.indexOf(SPK[SPK.length-1])+1).split('');
function keyOf(e){if(e.key>='1'&&e.key<='9'){const k=ALL[+e.key-1]; return SPK.includes(k)?k:null} if(e.key==='x'||e.key==='X')return '混'; if(e.key==='0')return '?'; return null}
function names(){
  const box=document.getElementById('names'), keep={};
  box.querySelectorAll('input').forEach(el=>keep[el.dataset.k]=el.value);
  box.innerHTML=SPK.map((k,i)=>`<span class="lg" style="background:${BG[k]}">${i+1} ${k}</span> <input type="text" data-k="${k}" placeholder="名字">`).join(' ')+
    (SPK.length<9?' <button class="grey" type="button" onclick="addSpk()">+ 添加说话人</button>':'');
  box.querySelectorAll('input').forEach(el=>{el.value=(el.dataset.k in keep)?keep[el.dataset.k]:(NAMES[el.dataset.k]||''); el.addEventListener('change',autosave)});
}
function addSpk(){if(SPK.length<9){SPK.push(ALL[SPK.length]); names(); render(); mark(false); autosave()}}
const au=document.getElementById('au'), tb=document.getElementById('rows');
let cur=0, stopAt=null, dirty=false;
function fmt(t){const m=Math.floor(t/60),s=(t%60).toFixed(1);return m+':'+(s<10?'0':'')+s}
function esc(s){return String(s).replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]))}
function autoOf(r){const c={}; r.w.forEach(w=>{if(w[3])c[w[3]]=(c[w[3]]||0)+(w[2]-w[1])}); const k=Object.keys(c).sort((x,y)=>c[y]-c[x]); return k}
function render(){
  tb.innerHTML='';
  ROWS.forEach((r,i)=>{
    const tr=document.createElement('tr'); tr.id='r'+i; if(i===cur) tr.classList.add('cur');
    const ak=autoOf(r);
    // each word in the colour of the speaker the machine gave it: a phrase it split between two shows both
    // corrected by hand: the labeller's text (the recognised words stay underneath, for the timing and the comparison)
    // the AI's proofreading is the text (no accept / refuse step): marked 🖊️, the changed characters
    // tinted; a wrong one is fixed like any other phrase (pause, 编辑, or 还原识别结果)
    let words=(r.t!=null)?`<span class="fix">${esc(r.t)}</span> <span class="edtag" title="原识别：${esc(orig(r))}">已改</span>`:
      aiOn(r)?`<span class="pen" title="AI 整理修改过。原识别：${esc(orig(r))}">🖊️</span> <span class="aifix">${diffHL(orig(r),r.sug)}</span>`:
      r.w.map((w,j)=>`<span class="w" data-i="${i}" data-j="${j}" style="background:${BG[w[3]]||'transparent'}">${esc(w[0])}</span>`).join('');
    words+=` <button class="ed" data-i="${i}">编辑</button>`;
    if(r.sd==='no'&&r.t==null) words+=` <span class="sdtag" title="AI 的修改：${esc(r.sug||'')}">已还原识别结果</span>`;
    let btn=[...SPK,'混','?'].map(k=>`<button class="lb${r.l===k?' on':''}${r.l===k&&r.ai?' ai':''}" style="${r.l===k?'background:'+COL[k]:''}" data-i="${i}" data-k="${k}" title="${esc(NAMES[k]||'')}">${k}</button>`).join('');
    const mis=(r.l&&ALL.includes(r.l)&&ak.length&&MAP[ak[0]]&&MAP[ak[0]]!==r.l)?' <span class="bad" title="和自动判断不一致">≠</span>':'';
    if(r.ai) tr.classList.add('ai');
    tr.innerHTML=`<td class="n">${fmt(r.s)}${r.ai?'<br><span class="aitag">AI 预标</span>':''}</td><td><span class="ak" style="background:${BG[ak[0]]||'#eee'}">${esc(ak.join('/')||'–')}</span></td><td class="tx" data-i="${i}">${words}</td><td style="white-space:nowrap">${btn}${mis}</td>`;
    tb.appendChild(tr);
  });
  count();
}
let MAP={};
function count(){
  const ned=ROWS.filter(r=>r.t!=null).length, nsug=ROWS.filter(r=>aiOn(r)).length,
        nno=ROWS.filter(r=>r.sd==='no').length, ned2=ROWS.filter(r=>r.sd==='edit').length;
  const n=ROWS.filter(r=>r.l&&!r.ai).length, nai=ROWS.filter(r=>r.ai).length; let agree=0, both=0; MAP={};
  // auto vs hand: best one-to-one naming of the auto labels, counted on rows with one auto label and an A/B/C label
  const pairs={}; ROWS.forEach(r=>{const a=autoOf(r); if(a.length===1&&!r.ai&&ALL.includes(r.l||'-')){pairs[a[0]+r.l]=(pairs[a[0]+r.l]||0)+(r.e-r.s); both+=r.e-r.s}});
  const used=new Set(); Object.entries(pairs).sort((x,y)=>y[1]-x[1]).forEach(([k,v])=>{if(!(k[0] in MAP)&&!used.has(k[1])){MAP[k[0]]=k[1];used.add(k[1]);agree+=v}});
  document.getElementById('st').textContent=`已标 ${n}/${ROWS.length}`+(nai?`　AI 预标待确认 ${nai} 句（N 跳到下一句）`:'')+(ned?`　改过文字 ${ned} 句`:'')+(nsug||nno||ned2?`　🖊️ AI 修改 ${nsug} 句（S 跳到下一句），还原 ${nno}，再改 ${ned2}`:'')+(both?`　自动区分与你的标注一致（按时长）：${(100*agree/both).toFixed(1)}%`:'')+(dirty?'　（未保存）':'');
}
function mark(scroll){
  document.querySelectorAll('tr.cur').forEach(t=>t.classList.remove('cur'));
  const t=document.getElementById('r'+cur); if(!t) return; t.classList.add('cur');
  if(scroll!==false&&document.getElementById('follow').checked){
    const r=t.getBoundingClientRect(), top=document.getElementById('bar').getBoundingClientRect().bottom;
    const mid=top+(innerHeight-top)*0.35;
    if(r.top<top+10||r.bottom>innerHeight-10||Math.abs(r.top-mid)>(innerHeight-top)*0.3) window.scrollBy({top:r.top-mid,behavior:'smooth'});
  }
}
function play(i,toEnd){cur=i; au.currentTime=ROWS[i].s; stopAt=(toEnd||document.getElementById('stop').checked)?ROWS[i].e+0.15:null; au.play(); mark()}
function rowAt(t){let lo=0,hi=ROWS.length-1,k=-1; while(lo<=hi){const m=(lo+hi)>>1; if(ROWS[m].s<=t+0.05){k=m;lo=m+1}else hi=m-1} return k}
function follow(){
  if(!au.paused){const k=rowAt(au.currentTime); if(k>=0&&k!==cur){cur=k; mark()}}
  if(stopAt!==null&&au.currentTime>=stopAt){au.pause();stopAt=null}
  requestAnimationFrame(follow);
}
requestAnimationFrame(follow);
function setL(i,k){
  // an AI guess: the same key confirms it, another key corrects it; a hand label: the same key clears it
  if(ROWS[i].ai){ROWS[i].l=k; delete ROWS[i].ai} else ROWS[i].l=(ROWS[i].l===k?'':k);
  dirty=true; render(); mark(false); autosave();
  if(ROWS[i].l&&i+1<ROWS.length&&document.getElementById('adv').checked){play(i+1)}
}
function orig(r){return r.w.map(w=>w[0]).join('').trim()}
// the suggestion with what it changes marked (character LCS: the phrases are short)
function diffHL(a,b){
  const n=a.length,m=b.length,L=Array.from({length:n+1},()=>new Array(m+1).fill(0));
  for(let i=n-1;i>=0;i--)for(let j=m-1;j>=0;j--)L[i][j]=a[i]===b[j]?L[i+1][j+1]+1:Math.max(L[i+1][j],L[i][j+1]);
  let i=0,j=0,out='',run='';
  const flush=()=>{if(run){out+=`<mark>${esc(run)}</mark>`;run=''}};
  while(j<m){ if(i<n&&a[i]===b[j]){flush();out+=esc(b[j]);i++;j++} else if(i<n&&L[i+1][j]>=L[i][j+1]){i++} else {run+=b[j];j++} }
  flush(); return out;
}
function aiOn(r){return !!r.sug&&r.sd!=='no'&&r.t==null}
function shown(r){return r.t!=null?r.t:(aiOn(r)?r.sug:orig(r))}
let editing=-1;
function edit(i,start){
  editing=i; const td=document.querySelector(`#r${i} td.tx`), r=ROWS[i];
  td.innerHTML=`<div class="edbox"><textarea rows="2">${esc(start!=null?start:shown(r))}</textarea><br>`+
    `<button data-act="ok">保存</button> <button class="grey" data-act="cancel">取消</button>`+
    (r.t!=null||aiOn(r)?` <button class="grey" data-act="undo">还原识别结果</button>`:'')+
    ` <span class="n">回车保存，Esc 取消</span></div>`;
  const ta=td.querySelector('textarea'); ta.focus(); ta.setSelectionRange(ta.value.length,ta.value.length);
  ta.addEventListener('keydown',ev=>{if(ev.key==='Enter'&&!ev.shiftKey){ev.preventDefault();endEdit('ok')} else if(ev.key==='Escape'){ev.preventDefault();endEdit('cancel')}});
}
function endEdit(act){
  const i=editing; if(i<0) return; editing=-1; const r=ROWS[i];
  if(act==='ok'){const v=document.querySelector(`#r${i} textarea`).value.replace(/\s+/g,' ').trim();
    if(v&&v!==shown(r)){
      if(v===orig(r)){delete r.t; if(r.sug) r.sd='no'}          // back to what was recognised: the AI was wrong
      else if(r.sug&&v===r.sug){delete r.t; delete r.sd}          // back to the AI's text
      else {r.t=v; if(r.sug) r.sd='edit'}                         // the labeller's own text
      dirty=true; autosave()}}
  if(act==='undo'){delete r.t; if(r.sug) r.sd='no'; else delete r.sd; dirty=true; autosave()}
  render(); cur=i; mark(false);
}
tb.addEventListener('click',e=>{
  const bx=e.target.closest('.edbox'); if(bx){const a=e.target.closest('button[data-act]'); if(a) endEdit(a.dataset.act); return}
  const ed=e.target.closest('button.ed'); if(ed){if(!au.paused){au.pause();stopAt=null} cur=+ed.dataset.i; mark(false); edit(cur); return}
  const b=e.target.closest('button.lb'); if(b){setL(+b.dataset.i,b.dataset.k);return}
  const w=e.target.closest('span.w');
  if(w&&(e.altKey||e.shiftKey)){const i=+w.dataset.i,j=+w.dataset.j; if(j>0){const r=ROWS[i]; const a={s:r.s,e:r.w[j-1][2],w:r.w.slice(0,j),l:r.l}, c={s:r.w[j][1],e:r.e,w:r.w.slice(j),l:r.l}; ROWS.splice(i,1,a,c); dirty=true; render(); cur=i; mark(false); autosave()} return}
  const t=e.target.closest('td.tx'); if(!t) return;
  const i=+t.dataset.i;
  // playing: a click stops right here, on this phrase, to label it; stopped: play from this phrase on
  if(!au.paused){au.pause(); stopAt=null; cur=i; mark(false)} else play(i);
});
document.addEventListener('keydown',e=>{
  if(e.target.tagName==='INPUT'||e.target.tagName==='TEXTAREA')return;
  if(e.key==='s'||e.key==='S'){e.preventDefault(); const j=ROWS.findIndex((r,q)=>q>cur&&aiOn(r)); if(j>=0) play(j,true); return}
  if(e.key==='e'||e.key==='E'){e.preventDefault(); if(!au.paused){au.pause();stopAt=null} edit(cur); return}
  const kk=keyOf(e); if(kk){e.preventDefault(); setL(cur,kk)}
  else if(e.key===' '){e.preventDefault(); if(au.paused) play(cur); else {au.pause(); stopAt=null}}
  else if(e.key==='n'||e.key==='N'){e.preventDefault(); const j=ROWS.findIndex((r,q)=>q>cur&&r.ai); if(j>=0) play(j)}
  else if(e.key==='r'){e.preventDefault(); play(cur,true)}
  else if(e.key==='ArrowDown'||e.key==='j'){e.preventDefault(); if(cur+1<ROWS.length){cur++; au.paused?(au.currentTime=ROWS[cur].s,mark()):play(cur)}}
  else if(e.key==='ArrowUp'||e.key==='k'){e.preventDefault(); if(cur>0){cur--; au.paused?(au.currentTime=ROWS[cur].s,mark()):play(cur)}}
});
let tm=null; function autosave(){clearTimeout(tm); tm=setTimeout(save,1500)}
async function save(){
  const nm={}; document.querySelectorAll('#names input').forEach(el=>{const v=el.value.trim(); if(v)nm[el.dataset.k]=v});
  SPK.forEach(k=>{if(!(k in nm))nm[k]=''});      // an added person without a name yet is kept
  Object.assign(NAMES,nm);
  const r=await fetch(location.pathname,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({names:nm,rows:ROWS})});
  if(r.ok){dirty=false; count(); document.getElementById('sv').textContent='已保存 '+new Date().toLocaleTimeString()}
  else document.getElementById('sv').textContent='保存失败 '+r.status;
}
names();
window.addEventListener('beforeunload',e=>{if(dirty){e.preventDefault();e.returnValue=''}});
au.addEventListener('play',()=>document.body.classList.remove('paused'));
au.addEventListener('pause',()=>document.body.classList.add('paused'));
document.body.classList.add('paused');
render();
"""


def _page(title, body):
    return web.Response(content_type="text/html", headers={"Cache-Control": "no-store"}, text=(
        f'<!doctype html><html lang="zh"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,'
        f'initial-scale=1"><title>{html.escape(title)} - chatnotes</title><style>{STYLE}</style></head><body>'
        f'<header><b>chatnotes 标注</b></header>{body}</body></html>'))


def _path(name, ext):
    if not NAME_RE.match(name) or ".." in name:
        raise web.HTTPNotFound()
    return os.path.join(DIR["d"], name + ext)


def _note(name):
    try:
        return json.load(open(_path(name, ".json")))
    except FileNotFoundError:
        raise web.HTTPNotFound()


def _saved(name):
    try:
        return json.load(open(_path(name, ".labels.json")))
    except Exception:
        return None


async def page_list(request):
    items = []
    for f in sorted(os.listdir(DIR["d"])):
        if not f.endswith(".json") or f.endswith(".labels.json"):
            continue
        name = f[:-5]
        try:
            rec = json.load(open(os.path.join(DIR["d"], f)))
        except Exception:
            continue
        if "segments" not in rec:
            continue
        lab = _saved(name)
        done = f'{sum(1 for r in lab["rows"] if r.get("l") and not r.get("ai"))}/{len(lab["rows"])}' if lab else ""
        items.append(f'<tr><td><a href="/n/{html.escape(name)}">{html.escape(name)}</a></td>'
                     f'<td>{int(rec.get("audio_s") or 0) // 60} 分</td><td>{(rec.get("diar") or {}).get("speakers", "")}</td>'
                     f'<td>{done}</td></tr>')
    body = ('<table><tr><th>录音</th><th>时长</th><th>自动判的人数</th><th>已标</th></tr>' + "".join(items) + '</table>'
            if items else '<p>这个目录里还没有 chatnotes run 的结果。</p>')
    return _page("标注列表", body)


async def page_note(request):
    name = request.match_info["name"]
    rec = _note(name)
    if request.method == "POST":
        try:
            d = await request.json()
            rows = [{"s": round(float(r["s"]), 2), "e": round(float(r["e"]), 2),
                     "w": [[str(w[0]), float(w[1]), float(w[2]), str(w[3])] for w in r["w"]],
                     "l": str(r.get("l") or "")[:2], **({"ai": True} if r.get("ai") else {}),
                     **({"t": str(r["t"])[:1000]} if r.get("t") else {}),
                     **({"sug": str(r["sug"])[:1000]} if r.get("sug") else {}),
                     **({"sd": str(r["sd"])[:4]} if r.get("sd") in ("ok", "no", "edit") else {})} for r in d["rows"]]
            names = {k: str(v)[:30] for k, v in (d.get("names") or {}).items() if k in "ABCDEFGHI" and len(k) == 1}
        except Exception:
            raise web.HTTPBadRequest()
        p = _path(name, ".labels.json")
        with open(p + ".tmp", "w") as f:
            json.dump({"note": name, "saved": time.strftime("%Y-%m-%d %H:%M:%S"), "names": names, "rows": rows}, f,
                      ensure_ascii=False)
        os.replace(p + ".tmp", p)
        return web.json_response({"ok": True, "labelled": sum(1 for r in rows if r["l"])})
    lab = _saved(name)
    rows = lab["rows"] if lab else phrases(rec)
    names = (lab or {}).get("names") or {}
    suggestions(rec, rows)
    js = (PAGE_JS.replace("%NAME%", json.dumps(name)).replace("%ROWS%", json.dumps(rows, ensure_ascii=False))
          .replace("%NAMES%", json.dumps(names, ensure_ascii=False)).replace("</", "<\\/"))
    style = ("<style>tr.cur td{background:#fafafa}tr.cur td:first-child{box-shadow:inset 4px 0 0 #222}"
             "tr.cur td.tx{font-weight:600}td.tx{cursor:pointer;font-size:15px;line-height:1.7}"
             "span.w{border-radius:3px;padding:1px 0}span.w:hover{text-decoration:underline dotted}"
             "span.ak{display:inline-block;min-width:22px;text-align:center;border-radius:5px;padding:1px 5px;font-size:12px}"
             "button.lb{padding:4px 9px;margin:0 2px;background:#eee;color:#222;font-size:13px}button.lb.on{color:#fff}"
             "#bar{position:sticky;top:0;background:#fff;padding:8px 0;z-index:2;border-bottom:1px solid #eee}"
             "button.ed{display:none;padding:3px 10px;font-size:13px;margin-left:6px}body.paused tr.cur button.ed{display:inline-block}"
             ".sug{margin-top:4px;padding:4px 8px;background:#f3f8ff;border-left:3px solid #1e78ff;border-radius:4px;font-size:14px}"
             ".aifix mark{background:#fff1a8;padding:0 1px}.pen{cursor:help}"
             ".sdtag{font-size:11px;color:#999;border:1px solid #ccc;border-radius:4px;padding:0 3px;cursor:help}"
             ".edbox textarea{width:100%;font-size:16px;padding:6px;box-sizing:border-box}.fix{color:#0a5}"
             ".edtag{font-size:11px;color:#0a7d2c;border:1px solid #0a7d2c;border-radius:4px;padding:0 3px;cursor:help}"
             "tr.ai td.tx{color:#666}button.lb.ai{opacity:.45;outline:2px dashed #888}.aitag{font-size:11px;color:#8a5cd6}"
             "#bar input[type=text]{width:90px}.lg{display:inline-block;padding:0 6px;border-radius:4px}</style>")
    body = (style + f'<p><a href="/">← 标注列表</a>　<b style="font-size:18px">{html.escape(name)}</b>　'
            f'<span class="n">{int(rec.get("audio_s") or 0) // 60} 分钟</span></p>'
            + f'<div id="bar"><audio id="au" controls preload="auto" src="/n/{html.escape(name)}/audio" '
            'style="width:100%"></audio><div style="margin-top:6px"><span id="names"></span><br>'
            '<label><input type="checkbox" id="stop"> 每句播完停</label> '
            '<label><input type="checkbox" id="follow" checked> 自动滚动</label> '
            '<label><input type="checkbox" id="adv" checked> 标完接着播</label> '
            '<button onclick="save()">保存</button> <span id="sv" class="n"></span></div>'
            '<div class="n" id="st"></div>'
            '<div class="n">字的底色 = 自动判断的说话人（颜色同上面的说话人）。'
            '播放时点文字 = 停在这句；停着时点文字 = 从这句开始播。键盘 1～9 = 第几个说话人，X = 几人混在一句，0 = 不确定，'
            '🖊️ = AI 整理修改过的句子（黄色是改动的字，鼠标停在 🖊️ 上看原识别），S = 下一句 AI 修改；有错就暂停点"编辑"改，或"还原识别结果"；暂停时当前句旁边有"编辑"按钮（或按 E）可改正文字；N = 下一句 AI 预标（同一个键 = 确认，换个键 = 改正），空格 = 播放/暂停，R = 重听这一句，↑↓ 上下句；Alt 或 Shift + 点某个字 = 从这个字前面拆成两句。自动保存；'
            '标完会从下一句接着播（可在上面关掉）。</div></div>'
            '<table><tr><th>时间</th><th>自动</th><th>内容</th><th>谁说的</th></tr><tbody id="rows"></tbody></table>'
            f'<script>{js}</script>')
    return _page(name, body)


async def page_audio(request):
    name = request.match_info["name"]
    p = _path(name, ".wav")
    if not os.path.exists(p):
        raise web.HTTPNotFound()
    return web.FileResponse(p)


def app(directory):
    DIR["d"] = directory
    a = web.Application()
    a.router.add_get("/", page_list)
    a.router.add_route("*", "/n/{name}", page_note)
    a.router.add_get("/n/{name}/audio", page_audio)
    return a


def serve(directory, port=8765):
    print(f"chatnotes label: http://127.0.0.1:{port}  ({os.path.abspath(directory)})")
    web.run_app(app(directory), host="127.0.0.1", port=port, print=None)
