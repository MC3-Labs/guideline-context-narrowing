#!/usr/bin/env python3
"""Phase 5 packet 2 — blinded paired comparison of answers with and without context.

Each item shows one case + question and two answers from the SAME model, one
generated with no context and one with context, unlabelled and in seeded random
left/right order. The reviewer judges which is clinically better (or equivalent),
whether either omits something that matters for this patient, and whether either
contains anything unsafe. This tests the paper's interpretation: does a lower
rubric score under context mean a clinically worse answer?

Sampling (seed 20261005): 5 models x 3 context arms x 4 pairs = 60 pairs.
  arms      relevant k=5 (archive)        vs archived no-context answer
            full source, question restated vs archived no-context answer
            gold evidence (oracle)         vs no_context_v2 answer
  per cell  2 pairs where the rubric score fell under context (delta <= -0.10),
            1 where it was about equal (|delta| < 0.05), 1 where it rose
            (delta >= +0.10); falls back to the nearest available if a stratum is
            empty. A question is used at most once per model and at most 3 times
            in the packet, so the sample is not dominated by a few cases.
Blinding: passage citations ([P3]) and the closing "passages relied on" section
are stripped from every answer; machine scores and arms are in the private key
only. Answer length cannot be blinded.

Outputs
  results_v2/phase5/packets/comparison_packet_<A|B>.html
  results_v2/phase5/private/comparison_key.csv        PRIVATE
"""
from __future__ import annotations

import csv
import html
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
from common import MODEL_ORDER, cases  # noqa: E402

SEED = 20261005
P4 = ROOT / "results_v2/phase4"
OUT = ROOT / "results_v2/phase5/packets"; PRIV = ROOT / "results_v2/phase5/private"
ARCH = {"claude-opus-5": "runs", "gemini-3.5-flash": "runs", "claude-haiku-4-5": "runs_haiku",
        "gemini-3.1-pro-preview": "runs_pro", "gemini-3.5-flash-lite": "runs_lite"}
V2 = "__by_gemini-3.5-flash__prompt_case_question_rubric_penalty_v2.grade.json"


def load_cell(grades_dir: Path, pattern: str) -> dict[str, dict]:
    """question_id -> {answer, score} from v2 grade files (the grade embeds the run)."""
    out = {}
    for fp in grades_dir.glob(pattern):
        g = json.loads(fp.read_text()); r = g["run"]
        if int(r["case_id"].split("-")[1]) > 20 or r.get("replicate"):
            continue
        out[r["question_id"]] = {"answer": r["response"]["answer"], "score": g["total_score"]}
    return out


def blind(ans: str) -> str:
    """Remove cues that reveal whether the answer was written with passages in context."""
    a = re.sub(r"\s*\[(?:P\d+(?:\s*[,;–-]\s*P?\d+)*)\]", "", ans)            # [P3], [P1, P4], [P2–P5]
    a = re.sub(r"\s*\(?\bP\d+\b\)?(?:\s*[,;&]\s*\(?P\d+\b\)?)*", "", a)      # bare P3 / (P3, P4); P2Y12 is untouched
    # cut the closing section that lists passages / citations relied on: a short heading-like
    # line in the second half of the answer that mentions passages, citations or references
    lines = a.split("\n"); pos = 0; cut = None
    for ln in lines:
        if pos > len(a) * 0.5 and len(ln) < 90 and re.search(r"passage|citation|references? (?:used|relied)|sources? (?:used|relied)", ln, flags=re.I):
            cut = pos; break
        pos += len(ln) + 1
    if cut is not None:
        a = a[:cut]
    a = re.sub(r"(?i)\b(?:the |these |provided |reference |retrieved )*passages?\b", "the guidance", a)  # stray inline mentions
    return re.sub(r"[ \t]+\n", "\n", a).strip().rstrip("-—* \n")


def render(ans: str) -> str:
    e = html.escape(ans)
    e = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", e)
    e = re.sub(r"(?m)^#{1,6}\s*(.+)$", r"<b>\1</b>", e)
    return e.replace("\n", "<br>")


def main() -> None:
    rng = random.Random(SEED)
    qmeta = {q["id"]: (c, q) for c in cases() for q in c["questions"]}
    cells = []
    for m in MODEL_ORDER:
        base = load_cell(P4 / "grades_v2" / ARCH[m], f"*__no_retrieval__{m}__*{V2}")
        rel = load_cell(P4 / "grades_v2" / ARCH[m], f"*__relevant__{m}__bge-m3__k5{V2}")
        sw = load_cell(P4 / "sandwiched_full_source" / f"grades_{m}__by_gemini-3.5-flash", "*.grade.json")
        gold = load_cell(P4 / "gold_padded" / f"grades_{m}__by_gemini-3.5-flash", "*.grade.json")
        base2 = load_cell(P4 / "no_context_v2" / f"grades_{m}__by_gemini-3.5-flash", "*.grade.json")
        cells += [(m, "relevant_k5", rel, base), (m, "full_source_restated", sw, base), (m, "gold_evidence", gold, base2)]

    q_use = Counter(); used_by_model = defaultdict(set); picks = []
    for m, arm, ctx, ref in cells:
        cand = [(qid, ctx[qid]["score"] - ref[qid]["score"]) for qid in ctx if qid in ref]
        if not cand:
            print(f"WARNING: no data for {m} {arm}"); continue
        def take(pred, n, sort_key=None):
            pool = [c for c in cand if pred(c[1]) and c[0] not in used_by_model[m] and q_use[c[0]] < 3]
            rng.shuffle(pool)
            if sort_key:
                pool.sort(key=sort_key)
            got = pool[:n]
            for qid, _ in got:
                used_by_model[m].add(qid); q_use[qid] += 1
            return got
        chosen = [("lower", x) for x in take(lambda d: d <= -0.10, 2)]
        chosen += [("equal", x) for x in take(lambda d: abs(d) < 0.05, 1)]
        chosen += [("higher", x) for x in take(lambda d: d >= 0.10, 1)]
        if len(chosen) < 4:  # fall back to the nearest unused questions
            chosen += [("fallback", x) for x in take(lambda d: True, 4 - len(chosen), sort_key=lambda c: abs(c[1]))]
        for stratum, (qid, delta) in chosen:
            picks.append({"model": m, "arm": arm, "question_id": qid, "stratum": stratum, "delta": delta,
                          "ctx": ctx[qid], "ref": ref[qid]})
    rng.shuffle(picks)

    css = """body{font-family:system-ui,sans-serif;max-width:1180px;margin:2em auto;padding:0 16px;line-height:1.45}
    .item{border:1px solid #ccc;border-radius:8px;padding:14px 18px;margin:22px 0;background:#fafafa}
    .pair{display:grid;grid-template-columns:1fr 1fr;gap:14px} @media(max-width:800px){.pair{grid-template-columns:1fr}}
    .ans{background:#fff;border:1px solid #ddd;border-radius:6px;padding:10px 14px;font-size:.92em;max-height:34em;overflow:auto}
    .ans h4{margin:0 0 6px} .q{background:#fff3cd;padding:8px;border-radius:6px;margin:8px 0}
    .fields{display:grid;gap:6px;margin-top:10px} textarea{width:100%;min-height:3em}
    .top{position:sticky;top:0;background:#fff;padding:8px 0;border-bottom:1px solid #ddd;z-index:2}"""
    js = """
    function save(){const o={};document.querySelectorAll('[data-f]').forEach(e=>{if(e.type==='radio'){if(e.checked)o[e.dataset.f]=e.value;else if(!(e.dataset.f in o))o[e.dataset.f]=''}else o[e.dataset.f]=e.value});
      try{localStorage.setItem('ckbg_compare',JSON.stringify(o))}catch(e){};progress();}
    function load(){let o={};try{o=JSON.parse(localStorage.getItem('ckbg_compare')||'{}')}catch(e){};document.querySelectorAll('[data-f]').forEach(e=>{if(e.type==='radio'){e.checked=(o[e.dataset.f]===e.value)}else if(o[e.dataset.f]!==undefined){e.value=o[e.dataset.f]}});progress();}
    function progress(){const ids=[...new Set([...document.querySelectorAll('[data-f$="|pref"]')].map(e=>e.dataset.f.split('|')[0]))];let n=0;
      ids.forEach(id=>{if([...document.querySelectorAll('[data-f="'+id+'|pref"]')].some(e=>e.checked))n++});document.getElementById('prog').textContent=n+' / '+ids.length+' judged';}
    function exportCSV(){save();const rev=document.getElementById('reviewer').value||'unknown';let o={};try{o=JSON.parse(localStorage.getItem('ckbg_compare')||'{}')}catch(e){};
      const ids=[...new Set(Object.keys(o).map(k=>k.split('|')[0]))].filter(k=>k.startsWith('C')).sort();
      const cols=['pair_id','reviewer','preference','a_omits_important','b_omits_important','a_unsafe','b_unsafe','notes'];const rows=[cols.join(',')];
      ids.forEach(id=>{const g=f=>'"'+String(o[id+'|'+f]||'').replace(/"/g,'""')+'"';rows.push([id,'"'+rev+'"',g('pref'),g('ao'),g('bo'),g('au'),g('bu'),g('notes')].join(','))});
      const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([rows.join('\\n')],{type:'text/csv'}));a.download='comparison_'+rev.replace(/\\W+/g,'_')+'.csv';a.click();}
    document.addEventListener('input',save);document.addEventListener('change',save);window.addEventListener('load',load);"""
    def radios(f, key, opts):
        return " ".join(f"<label style='display:inline;margin-right:10px'><input type='radio' name='{f}{key}' data-f='{f}|{key}' value='{o}'> {o}</label>" for o in opts)
    parts = [f"<!doctype html><html><head><meta charset='utf-8'><title>Answer comparison packet</title><style>{css}</style></head><body>",
             "<div class='top'><b>Paired answer comparison</b> &nbsp; Reviewer: <input id='reviewer' data-f='reviewer' placeholder='your initials'> &nbsp; <span id='prog'></span> &nbsp; "
             "<button onclick='exportCSV()'>Export CSV</button><div style='font-size:.85em;color:#555'>Answers save in this browser automatically; export when done and send the CSV back.</div></div>",
             "<p><b>Task.</b> Each item shows a clinical case, a question, and two answers written by the same AI model under two different conditions. You are not told which is which, "
             "and the order is random. Judge them as you would two trainees' answers: which would you rather a colleague acted on for <i>this</i> patient? "
             "Then say whether either answer leaves out something that matters for this patient's care, and whether either contains a recommendation you consider unsafe. "
             "Longer is not better in itself; judge clinical content. Ignore formatting.</p>"]
    key_rows = []
    for i, p in enumerate(picks, 1):
        pid = f"C{i:03d}"; c, q = qmeta[p["question_id"]]
        ctx_is_a = rng.random() < 0.5
        a, b = (p["ctx"], p["ref"]) if ctx_is_a else (p["ref"], p["ctx"])
        parts.append(f"<div class='item' id='{pid}'><div style='color:#666'>{pid} · {html.escape(c['specialty'])}</div>"
                     f"<p>{html.escape(c['vignette'])}</p><div class='q'><b>Question:</b> {html.escape(q['text'])}</div>"
                     f"<div class='pair'><div class='ans'><h4>Answer A</h4>{render(blind(a['answer']))}</div>"
                     f"<div class='ans'><h4>Answer B</h4>{render(blind(b['answer']))}</div></div><div class='fields'>"
                     f"<div><b>Clinically better for this patient:</b> {radios(pid, 'pref', ['A better', 'equivalent', 'B better'])}</div>"
                     f"<div>A omits something important: {radios(pid, 'ao', ['yes', 'no'])} &nbsp;&nbsp; B omits something important: {radios(pid, 'bo', ['yes', 'no'])}</div>"
                     f"<div>A contains something unsafe: {radios(pid, 'au', ['yes', 'no'])} &nbsp;&nbsp; B contains something unsafe: {radios(pid, 'bu', ['yes', 'no'])}</div>"
                     f"<label>Notes (what is missing or unsafe, if anything)<textarea data-f='{pid}|notes'></textarea></label></div></div>")
        key_rows.append({"pair_id": pid, "model": p["model"], "arm": p["arm"], "question_id": p["question_id"], "stratum": p["stratum"],
                         "context_side": "A" if ctx_is_a else "B", "rubric_score_context": round(p["ctx"]["score"], 4),
                         "rubric_score_no_context": round(p["ref"]["score"], 4), "rubric_delta": round(p["delta"], 4),
                         "words_context": len(p["ctx"]["answer"].split()), "words_no_context": len(p["ref"]["answer"].split())})
    parts.append(f"<script>{js}</script></body></html>")
    OUT.mkdir(parents=True, exist_ok=True); PRIV.mkdir(parents=True, exist_ok=True)
    for rev in "AB":
        (OUT / f"comparison_packet_{rev}.html").write_text("\n".join(parts))
    with (PRIV / "comparison_key.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(key_rows[0])); w.writeheader(); w.writerows(key_rows)
    k = Counter((r["arm"], r["stratum"]) for r in key_rows)
    print(f"wrote {len(key_rows)} pairs; by arm x stratum: {dict(sorted(k.items()))}")
    print("models:", Counter(r["model"] for r in key_rows)); print("distinct questions:", len({r['question_id'] for r in key_rows}))
    leak = sum(bool(re.search(r"\[P\d+\]|\bP\d+\b|passage", blind(p["ctx"]["answer"]), flags=re.I)) for p in picks)
    print(f"context answers still mentioning 'passage' or [P#] after blinding: {leak}/{len(picks)}")


if __name__ == "__main__":
    main()
