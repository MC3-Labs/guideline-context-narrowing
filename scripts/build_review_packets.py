#!/usr/bin/env python3
"""Phase 5.1 + 5.2 — clinician review packet (entailment-label validation and
contradiction adjudication), blinded, as a self-contained HTML form.

Sampling frame (seed 20260920), 141 items:
  A  60 ABSENT criteria, random.            Reviewer sees the 3 best-matching
     chunks of the mapped guideline (BM25 on the criterion text) + PDF link.
  B  60 SUPPORTED criteria: 40 random from the 164 extractor disagreements
     (Sonnet span in a different chunk than the Gemini quote, or Sonnet
     refused) + 20 random from the 289 agreements. Reviewer sees the chunk(s)
     holding the quote/span with both highlighted, unlabelled.
  C  all 21 CONTRADICTED criteria, with the verbatim quote and the AMEGA
     expected answer (the criterion), plus applicability fields (5.2).
Items are shuffled; machine labels are NOT shown. Highlights are shown (the
handoff asks for them) but not attributed. The private key maps review_id ->
machine label / stratum and lives in results_v2/phase5/private/.

Outputs
  results_v2/phase5/packets/review_packet_<A|B>.html   two identical blinded copies
  results_v2/phase5/packets/README.md                  instructions for reviewers
  results_v2/phase5/private/review_key.csv             PRIVATE
Reviewers export a CSV from the form; scripts/ingest_review_packets.py scores it.
"""
from __future__ import annotations

import csv
import html
import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "analysis"))
from common import cases, norm, verdicts  # noqa: E402
from clinical_kb_grounding.retrieval.bm25 import BM25Retriever  # noqa: E402
from clinical_kb_grounding.schemas import Passage  # noqa: E402

SEED = 20260920
OUT = ROOT / "results_v2/phase5/packets"; PRIV = ROOT / "results_v2/phase5/private"
GOLD = ROOT / "results_v2/phase2/gold_passages/gold_passages.jsonl"


def oracle_chunks() -> dict[str, list[dict]]:
    out = {}
    for fp in sorted((ROOT / "results/runs").glob("*oracle__gemini-3.5-flash*.json")):
        r = json.loads(fp.read_text()); out[r["question_id"]] = r["context"]["passages"]
    return out


def highlight(text: str, spans: list[tuple[str, str]]) -> str:
    """Wrap each span (matched on normalised text) in <mark class=cls>; falls back to plain."""
    esc = html.escape(text); done = esc
    for cls, span in spans:
        if not span:
            continue
        # build a whitespace-tolerant regex from the normalised span's first 120 chars
        words = norm(span)[:120].split()
        pat = r"\s*".join(re.escape(w) for w in words)
        m = re.search(pat, done, flags=re.I)
        if m:
            done = done[:m.start()] + f'<mark class="{cls}">' + done[m.start():m.end()] + "</mark>" + done[m.end():]
    return done.replace("\n", "<br>")


def main() -> None:
    rng = random.Random(SEED)
    v = verdicts(); qmeta = {q["id"]: (c, q) for c in cases() for q in c["questions"]}
    crit = {(q["id"], r["id"]): r for c in cases() for q in c["questions"] for r in q["rubric"]}
    gold = {(r["question_id"], r["item_id"]): r for r in map(json.loads, GOLD.read_text().splitlines())}
    ora = oracle_chunks()
    vv = v.set_index(["question_id", "item_id"])

    # strata
    sup = [k for k, r in vv.iterrows() if r.verdict == "SUPPORTED"]
    def agree(k):
        g = gold.get(k)
        if not g or not g["accepted"]:
            return False
        ch = next((p for p in ora[k[0]] if p["id"] == g["chunk_id"]), None)
        return bool(ch and vv.loc[k].quote_norm and vv.loc[k].quote_norm in norm(ch["text"]))
    dis = [k for k in sup if not agree(k)]; agr = [k for k in sup if agree(k)]
    absn = [k for k, r in vv.iterrows() if r.verdict == "ABSENT"]
    con = [k for k, r in vv.iterrows() if r.verdict == "CONTRADICTED"]
    sample = ([("A", k) for k in rng.sample(absn, 60)] + [("B-dis", k) for k in rng.sample(dis, 40)] +
              [("B-agr", k) for k in rng.sample(agr, 20)] + [("C", k) for k in con])
    rng.shuffle(sample)
    print(f"strata: ABSENT {len(absn)} -> 60; SUPPORTED disagreements {len(dis)} -> 40; agreements {len(agr)} -> 20; CONTRADICTED {len(con)} -> all")

    items, key_rows = [], []
    for i, (stratum, (qid, iid)) in enumerate(sample, 1):
        rid = f"R{i:03d}"; c, q = qmeta[qid]; r = vv.loc[(qid, iid)]; g = gold.get((qid, iid), {})
        chunks = ora[qid]; src = chunks[0]["source"]; pdf = chunks[0]["topic_tags"][0] + ".pdf" if chunks[0]["topic_tags"] else ""
        shown = []
        if stratum.startswith("B") or stratum == "C":
            ids = set()
            for p in chunks:
                t = norm(p["text"])
                if (r.quote_norm and r.quote_norm in t) or (g.get("accepted") and g.get("chunk_id") == p["id"]):
                    ids.add(p["id"])
            shown = [p for p in chunks if p["id"] in ids][:3]
        if not shown:  # ABSENT, or nothing located: BM25 top-3 within the guideline on the criterion text
            bm = BM25Retriever(); bm.index([Passage(id=p["id"], source=p["source"], text=p["text"]) for p in chunks])
            shown = [{"id": p.id, "text": p.text} for p in bm.retrieve(crit[(qid, iid)]["description"], k=3)]
        spans = [("m1", r.quote or ""), ("m2", g.get("span", "") if g.get("accepted") else "")]
        items.append({"rid": rid, "specialty": c["specialty"], "vignette": c["vignette"], "question": q["text"],
                      "criterion": crit[(qid, iid)]["description"], "source": src, "pdf": pdf,
                      "chunks": [(p["id"], highlight(p["text"], spans)) for p in shown],
                      "is_c": stratum == "C", "has_marks": any(s for _, s in spans)})
        key_rows.append({"review_id": rid, "stratum": stratum, "question_id": qid, "item_id": iid,
                         "machine_verdict": r.verdict, "machine_quote": r.quote, "sonnet_span": g.get("span", ""),
                         "sonnet_accepted": g.get("accepted", ""), "source": src})

    css = """body{font-family:system-ui,sans-serif;max-width:980px;margin:2em auto;padding:0 16px;line-height:1.45}
    .item{border:1px solid #ccc;border-radius:8px;padding:14px 18px;margin:18px 0;background:#fafafa}
    .crit{font-size:1.1em;font-weight:600;background:#fff3cd;padding:8px;border-radius:6px}
    .chunk{background:#fff;border-left:4px solid #999;padding:8px 12px;margin:8px 0;font-size:.92em;max-height:26em;overflow:auto}
    mark.m1{background:#c7e9ff} mark.m2{background:#ffd8a8} mark.m1 mark.m2,mark.m2 mark.m1{background:#b5e3b5}
    details summary{cursor:pointer;color:#555} .fields label{display:block;margin:6px 0}
    textarea{width:100%;min-height:3em} .top{position:sticky;top:0;background:#fff;padding:8px 0;border-bottom:1px solid #ddd;z-index:2}
    .done{color:#2a7} .todo{color:#c33}"""
    js = """
    const KEY='ckbg_review_'+document.getElementById('reviewer').value;
    function save(){const o={};document.querySelectorAll('[data-f]').forEach(e=>{o[e.dataset.f]=e.type==='radio'?(e.checked?e.value:(o[e.dataset.f]||'')):e.value});
      localStorage.setItem('ckbg_review',JSON.stringify(o));progress();}
    function load(){const o=JSON.parse(localStorage.getItem('ckbg_review')||'{}');document.querySelectorAll('[data-f]').forEach(e=>{if(e.type==='radio'){e.checked=(o[e.dataset.f]===e.value)}else if(o[e.dataset.f]!==undefined){e.value=o[e.dataset.f]}});progress();}
    function progress(){const ids=[...new Set([...document.querySelectorAll('[data-f$="|label"]')].map(e=>e.dataset.f.split('|')[0]))];
      let n=0;ids.forEach(id=>{if([...document.querySelectorAll('[data-f="'+id+'|label"]')].some(e=>e.checked))n++});
      document.getElementById('prog').textContent=n+' / '+ids.length+' labelled';}
    function exportCSV(){save();const rev=document.getElementById('reviewer').value||'unknown';const o=JSON.parse(localStorage.getItem('ckbg_review')||'{}');
      const ids=[...new Set(Object.keys(o).map(k=>k.split('|')[0]))].filter(k=>k.startsWith('R')).sort();
      const cols=['review_id','reviewer','label','span_supports','applicability','notes'];
      const rows=[cols.join(',')];ids.forEach(id=>{const g=f=>'"'+String(o[id+'|'+f]||'').replace(/"/g,'""')+'"';rows.push([id,'"'+rev+'"',g('label'),g('span'),g('appl'),g('notes')].join(','))});
      const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([rows.join('\\n')],{type:'text/csv'}));a.download='review_'+rev.replace(/\\W+/g,'_')+'.csv';a.click();}
    document.addEventListener('input',save);document.addEventListener('change',save);window.addEventListener('load',load);"""
    parts = [f"<!doctype html><html><head><meta charset='utf-8'><title>Clinical review packet</title><style>{css}</style></head><body>",
             "<div class='top'><b>AMEGA criterion–guideline review</b> &nbsp; Reviewer: <input id='reviewer' data-f='reviewer' placeholder='your initials'> "
             "&nbsp; <span id='prog'></span> &nbsp; <button onclick='exportCSV()'>Export CSV</button> "
             "<div style='font-size:.85em;color:#555'>Answers save in this browser automatically; export when done and send the CSV back. "
             "Highlights: <mark class='m1'>reader 1</mark> <mark class='m2'>reader 2</mark> — two automated readers' candidate quotes, shown to save you reading time; they are not labels and may be wrong.</div></div>",
             "<p><b>Task.</b> For each item decide whether the guideline excerpt(s) shown <b>support</b> the rubric criterion (state or clearly imply it), "
             "<b>contradict</b> it (recommend something different for this situation), or are <b>absent</b> (neither). Judge the text you see; if the excerpts are inconclusive "
             "but you believe the full guideline addresses it, choose absent and say so in notes. The excerpts are all you need; the full guideline is named on each item if you want to consult the published document yourself. "
             "Where a highlighted span is shown, also say whether that span on its own supports the criterion. For items with an applicability question, judge whether the "
             "guideline statement actually applies to this case's situation (e.g. a recommendation that holds only when an alternative is unavailable, or only outside cardiogenic shock).</p>"]
    for it in items:
        parts.append(f"<div class='item' id='{it['rid']}'><div style='color:#666'>{it['rid']} · {html.escape(it['specialty'])} · guideline: {html.escape(it['source'])}</div>"
                     f"<details><summary>Case and question</summary><p>{html.escape(it['vignette'])}</p><p><b>Q:</b> {html.escape(it['question'])}</p></details>"
                     f"<div class='crit'>Criterion: {html.escape(it['criterion'])}</div>")
        for cid, h in it["chunks"]:
            parts.append(f"<div class='chunk'>{h}</div>")
        f = it["rid"]
        parts.append("<div class='fields'><label>Guideline excerpt(s) vs criterion: " + " ".join(
            f"<label style='display:inline'><input type='radio' name='{f}l' data-f='{f}|label' value='{v_}'> {v_}</label>" for v_ in ["SUPPORTED", "CONTRADICTED", "ABSENT"]) + "</label>")
        if it["has_marks"]:
            parts.append("<label>Does a highlighted span on its own support the criterion? " + " ".join(
                f"<label style='display:inline'><input type='radio' name='{f}s' data-f='{f}|span' value='{v_}'> {v_}</label>" for v_ in ["yes", "partial", "no", "no span highlighted"]) + "</label>")
        if it["is_c"]:
            parts.append("<label>Does the guideline statement contradict the criterion <i>as applied to this case</i>? " + " ".join(
                f"<label style='display:inline'><input type='radio' name='{f}a' data-f='{f}|appl' value='{v_}'> {v_}</label>" for v_ in ["yes", "no", "conditional"]) + "</label>")
        parts.append(f"<label>Notes<textarea data-f='{f}|notes'></textarea></label></div></div>")
    parts.append(f"<script>{js}</script></body></html>")
    OUT.mkdir(parents=True, exist_ok=True); PRIV.mkdir(parents=True, exist_ok=True)
    doc = "\n".join(parts)
    for rev in "AB":
        (OUT / f"review_packet_{rev}.html").write_text(doc)
    with (PRIV / "review_key.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(key_rows[0])); w.writeheader(); w.writerows(key_rows)
    (OUT / "README.md").write_text(
        "# Clinician review packet (Phase 5.1 / 5.2)\n\nOpen `review_packet_A.html` (or `_B`) in a browser, enter your initials, work through the "
        f"{len(items)} items (about 2–3 hours), then click *Export CSV* and send the file back. Answers persist in the browser between sessions. "
        "Please work independently; do not discuss items until both exports are in. Machine labels are withheld; the two highlight colours are two "
        "automated readers' candidate quotes and may be wrong.\n\nThe packet contains guideline text and AMEGA case material: do not redistribute.\n")
    print(f"wrote {len(items)} items -> {OUT}; key -> {PRIV}/review_key.csv (private)")


if __name__ == "__main__":
    main()
