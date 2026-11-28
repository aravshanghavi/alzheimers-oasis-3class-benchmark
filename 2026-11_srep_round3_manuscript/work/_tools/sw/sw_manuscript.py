#!/usr/bin/env python3
"""sw_manuscript.py: whole-manuscript checks for scientific-writer.

  check   MAIN.tex --registry registry.json [--bib refs.bib] [--voice third] [--compile DIR] -o report.json
  outline MAIN.tex -o outline.md        reverse outline: per section, per paragraph, first and last sentence + trace tags
  strip   MAIN.tex -o clean.tex         remove trace tags (submission copy)

Trace tags: a LaTeX comment at the end of a claim-bearing line, e.g.
    The model reached an AUROC of 0.91 (95% CI 0.88 to 0.94). % @C2 @E4
Write one sentence per line in the source so each tag covers one sentence. Tags are invisible in the PDF.
Ids: C = claim, E = evidence, L:<bibkey> = literature (optional, \\cite already names it), Q = open question.

registry.json (the research registry kept next to the dossier):
  {"central_contribution": str,
   "claims":     [{"id": "C1", "statement", "type", "tier": "primary|secondary|exploratory",
                   "status": "supported|needs-approval|missing-evidence", "evidence": ["E1"], "citations": ["key"]}],
   "evidence":   [{"id": "E1", "source": "file and location", "shows": str, "values": ["0.91", "0.88", "0.94"]}],
   "literature": [{"key": "smith2020", "verified": true, "verified_how": str, "supports": str, "theme": str,
                   "relation": "agrees|disagrees|extends|limitation|method|dataset"}],
   "glossary":   [{"term": str, "abbr": str|null, "avoid": [str]}],
   "promises":   [{"id": "P1", "text": str, "paid_by": ["C2"]}],
   "questions":  [{"id": "Q1", "tier": "T3|T4", "text": str, "location": str}]}
Every check is mechanical. Whether a sentence is supported by its evidence is judged by the grounding auditor.
"""
import json, re, sys, os, argparse, difflib, subprocess, shutil, tempfile
from collections import Counter, defaultdict

TAG = re.compile(r"(?<!\\)%\s*((?:@(?:C|E|Q)\d+[a-z]?|@L:[\w:.-]+)(?:\s+(?:@(?:C|E|Q)\d+[a-z]?|@L:[\w:.-]+))*)\s*$")
TAGID = re.compile(r"@((?:C|E|Q)\d+[a-z]?|L:[\w:.-]+)")
CITE = re.compile(r"\\(?:cite[a-z]*|parencite|textcite|autocite)\*?(?:\[[^\]]*\])*\{([^}]*)\}")
REF = re.compile(r"\\(?:ref|eqref|autoref|cref|Cref|pageref)\{([^}]*)\}")
LABEL = re.compile(r"\\label\{([^}]*)\}")
SECTION = re.compile(r"\\(section|subsection|subsubsection|paragraph)\*?\{([^}]*)\}")
SKIP_ENVS = ("equation", "equation*", "align", "align*", "gather", "multline", "tabular", "algorithm", "algorithmic",
             "lstlisting", "verbatim", "minted", "tikzpicture", "thebibliography")
PLACEHOLDER = re.compile(r"\[(?:DATA|CITATION|ANALYSIS|AUTHOR|DETAIL)[ _]NEEDED[^\]]*\]|\\authorq\{(?:[^{}]|\{[^{}]*\})*\}|\bTODO\b|\bXXX\b")
NUM = re.compile(r"(?<![\w.\\])[-+]?\d+(?:[.,]\d+)*(?:\s?%|\\%)?")
CUE = re.compile(r"\b(?:outperform\w*|improv\w*|increas\w*|decreas\w*|reduc\w*|achiev\w*|associat\w*|significant\w*|"
                 r"correlat\w*|predict\w*|exceed\w*|higher|lower|better|worse|superior|inferior|demonstrat\w*)\b", re.I)
FIRST_PERSON = re.compile(r"\b(?:[Ww]e|[Oo]urs?|us|[Oo]urselves|[Mm]y|me)\b|\bI\s+(?:am|was|have|had|think|believe|"
                          r"propose[ds]?|found|find|use[ds]?|will|would|did|do|argue[ds]?|show(?:ed)?)\b")
THIS_WORK = re.compile(r"^(?:This|The present|In this) (?:work|paper|study|article|manuscript)\b")
ABBR_DEF = re.compile(r"([A-Za-z][\w-]*(?:\s+[\w-]+){0,6})\s+\(([A-Z][A-Za-z0-9-]*[A-Z0-9][A-Za-z0-9-]*)s?\)")


def norm_num(s):
    s = s.replace("\\%", "%").replace(" ", "").replace(",", "")
    return s.rstrip("%").lstrip("+")


def load(path):
    return open(path, encoding="utf-8").read()


def body_lines(tex):
    """Yield (line_no, section, text_without_comment, tags) for prose lines of the document body."""
    m = re.search(r"\\begin\{document\}", tex)
    start = tex[: m.end()].count("\n") if m else 0
    sec, env, in_abs = "front", [], False
    for i, raw in enumerate(tex.split("\n")):
        if i < start:
            continue
        if raw.strip().startswith("\\end{document}"):
            break
        tm = TAG.search(raw)
        tags = TAGID.findall(tm.group(1)) if tm else []
        line = re.sub(r"(?<!\\)%.*$", "", raw)
        for b in re.findall(r"\\begin\{([^}]*)\}", line):
            env.append(b)
            if b == "abstract":
                in_abs = True
        s = SECTION.search(line)
        if s and s.group(1) == "section":   # v1.1: subsections inherit their top-level section for the consistency checks
            sec = s.group(2).strip()
        if in_abs:
            sec_here = "Abstract"
        else:
            sec_here = sec
        if not any(e in SKIP_ENVS for e in env) and line.strip():
            yield i + 1, sec_here, line, tags
        for e in re.findall(r"\\end\{([^}]*)\}", line):
            if e in env:
                env.remove(e)
            if e == "abstract":
                in_abs = False


def numbers_in(text):
    t = PLACEHOLDER.sub(" ", text)                            # numbers inside placeholders are not claims
    t = re.sub(r"95\s*(?:\\?%|\s*per\s*cent)\s*(?:CI|confidence|credible)", " ", t)   # the CI level is not a result
    t = CITE.sub(" ", REF.sub(" ", LABEL.sub(" ", t)))
    t = re.sub(r"\\(?:sub)*section\*?\{[^}]*\}", " ", t)
    t = re.sub(r"\\(?:vspace|hspace|includegraphics)(?:\[[^\]]*\])?\{[^}]*\}", " ", t)
    t = re.sub(r"\b(?:Table|Figure|Fig\.|Section|Eq\.|Equation|Appendix|Supplementary)\s*~?\s*\d+", " ", t)
    t = re.sub(r"(?<![\w-])[A-Za-z][\w]*-\d[\w-]*", " ", t)   # identifiers (OASIS-1, ResNet-50)
    return [norm_num(x) for x in NUM.findall(t) if re.search(r"\d", x)]


def parse_bib(path):
    if not path or not os.path.exists(path):
        return None
    return set(re.findall(r"@\w+\s*\{\s*([^,\s]+)\s*,", load(path)))


def sentences(text):
    t = re.sub(r"\s+", " ", text).strip()
    return [x for x in re.split(r"(?<!et al\.)(?<!\be\.g\.)(?<!\bi\.e\.)(?<!Fig\.)(?<=[.!?])\s+(?=[A-Z\\])", t) if x]


def check(a):
    tex = load(a.main)
    R = json.load(open(a.registry)) if a.registry else {}
    claims = {c["id"]: c for c in R.get("claims", [])}
    evid = {e["id"]: e for e in R.get("evidence", [])}
    lit = {l["key"]: l for l in R.get("literature", [])}
    rep = defaultdict(list)
    lines = list(body_lines(tex))
    # A. placeholders and structure
    for n, sec, line, tags in lines:
        for m in PLACEHOLDER.finditer(line):
            rep["placeholders"].append({"line": n, "section": sec, "text": m.group(0)})
    secs = [m.group(2) for m in SECTION.finditer(tex)]
    if not re.search(r"\\begin\{abstract\}", tex):
        rep["structure"].append("no abstract environment")
    # B. labels, references, citations
    labels = LABEL.findall(tex)
    for k, v in Counter(labels).items():
        if v > 1:
            rep["labels"].append(f"duplicate label {k}")
    refs = [x.strip() for m in REF.finditer(tex) for x in m.group(1).split(",")]
    for r in sorted(set(refs) - set(labels)):
        rep["labels"].append(f"undefined reference {r}")
    for l in labels:
        if re.match(r"(?:fig|tab|table|figure)[:_-]", l) and l not in refs:
            rep["labels"].append(f"figure/table {l} is never referenced in the text")
    cites = [x.strip() for m in CITE.finditer(tex) for x in m.group(1).split(",") if x.strip()]
    bib = parse_bib(a.bib)
    if bib is not None:
        for k in sorted(set(cites) - bib):
            rep["citations"].append(f"cited but missing from .bib: {k}")
        for k in sorted(bib - set(cites)):
            rep["citations"].append(f"in .bib but never cited: {k}")
    if lit:
        for k in sorted(set(cites)):
            if k not in lit:
                rep["citations"].append(f"cited key not in the literature register (unverified): {k}")
            elif not lit[k].get("verified"):
                rep["citations"].append(f"cited key marked unverified in the register: {k}")
    # C. traceability
    body_secs = defaultdict(list)
    for n, sec, line, tags in lines:
        if SECTION.search(line) or line.strip().startswith("\\"):
            if not re.search(r"[a-z]{3,}\s+[a-z]{3,}", re.sub(r"\\\w+(\[[^\]]*\])?(\{[^}]*\})?", "", line)):
                continue
        body_secs[sec].append((n, line, tags))
        nums = numbers_in(line)
        ids = [t for t in tags if not t.startswith("L:")]
        for t in ids:
            if t[0] == "C" and claims and t not in claims:
                rep["trace"].append({"line": n, "issue": f"unknown claim id {t}"})
            if t[0] == "E" and evid and t not in evid:
                rep["trace"].append({"line": n, "issue": f"unknown evidence id {t}"})
        cited = bool(CITE.search(line))   # a cited sentence is traced to its source; its support is checked by the grounding auditor
        if (nums or (CUE.search(line) and not cited)) and not ids and sec not in ("front",) and not re.search(r"\\(?:title|author|date)\b", line):
            if nums or claims:
                rep["untraced"].append({"line": n, "section": sec, "text": line.strip()[:140],
                                        "why": "number" if nums else "result-type wording"})
        evals = set()
        for t in ids:
            if t[0] == "E" and t in evid:
                evals |= {norm_num(v) for v in evid[t].get("values", [])}
            if t[0] == "C" and t in claims:
                for e in claims[t].get("evidence", []):
                    if e in evid:
                        evals |= {norm_num(v) for v in evid[e].get("values", [])}
        if evals:
            for x in nums:
                if x not in evals:
                    rep["trace"].append({"line": n, "issue": f"number {x} not among the values of its evidence {ids}"})
    # D. cross-section consistency
    def sec_kind(s):
        s = s.lower()
        for k in ("abstract", "introduction", "related", "method", "material", "experiment", "result", "discussion",
                  "limitation", "conclusion"):
            if k in s:
                return k
        return "other"
    kinds = defaultdict(list)
    for s, ls in body_secs.items():
        kinds[sec_kind(s)].extend(ls)
    allnums_body = Counter(x for k, ls in kinds.items() if k not in ("abstract", "conclusion") for _, l, _ in ls for x in numbers_in(l))
    for k in ("abstract", "conclusion"):
        for n, l, _ in kinds.get(k, []):
            for x in numbers_in(l):
                if allnums_body[x] == 0:
                    rep["consistency"].append(f"{k} line {n}: number {x} does not appear in the body")
    tagged = defaultdict(set)
    for k, ls in kinds.items():
        for _, _, tg in ls:
            for t in tg:
                if t.startswith("C"):
                    tagged[t].add(k)
    for c, ks in tagged.items():
        if ks & {"abstract", "introduction", "conclusion"} and not ks & {"result", "experiment", "method"}:
            rep["consistency"].append(f"claim {c} is stated in {sorted(ks)} but never supported in methods or results")
    for c in claims:
        if claims[c].get("tier") == "primary" and claims[c].get("status", "supported") == "supported" and c not in tagged:
            rep["consistency"].append(f"primary claim {c} never appears in the manuscript")
        if claims[c].get("status") in ("needs-approval", "missing-evidence") and c in tagged:
            rep["consistency"].append(f"claim {c} has status {claims[c]['status']} but is stated in the text")
    for p in R.get("promises", []):
        if not any("result" in tagged.get(c, set()) or "experiment" in tagged.get(c, set()) for c in p.get("paid_by", [])):
            rep["consistency"].append(f"promise {p['id']} ({p.get('text', '')[:60]}) is not paid off in the results")
    # E. terminology
    text_plain = " ".join(l for _, _, l, _ in lines)
    # abstract and body are checked separately: many venues require abbreviations to be defined again in the main text
    for part, txt in (("abstract", " ".join(l for _, s, l, _ in lines if s == "Abstract")),
                      ("body", " ".join(l for _, s, l, _ in lines if s != "Abstract"))):
        txt = PLACEHOLDER.sub(" ", txt)
        defs = defaultdict(list)
        for m in ABBR_DEF.finditer(txt):
            defs[m.group(2)].append(m.start())
        for ab, pos in defs.items():
            if len(pos) > 1:
                rep["terminology"].append(f"{part}: abbreviation {ab} defined {len(pos)} times")
            first_use = re.search(r"(?<![\w-])" + re.escape(ab) + r"(?![\w-])", txt)
            if first_use and first_use.start() < pos[0] - len(ab) - 3:
                rep["terminology"].append(f"{part}: abbreviation {ab} used before its definition")
        if part == "abstract":
            abs_defs = set(defs)
        else:
            abs_txt = PLACEHOLDER.sub(" ", " ".join(l for _, s, l, _ in lines if s == "Abstract"))
            for ab in defs:
                if ab not in abs_defs and re.search(r"(?<![\w-])" + re.escape(ab) + r"(?![\w-])", abs_txt):
                    rep["terminology"].append(f"abstract: abbreviation {ab} used without being defined in the abstract")
    for g in R.get("glossary", []):
        for v in g.get("avoid", []):
            c = len(re.findall(r"(?<![\w-])" + re.escape(v) + r"(?![\w-])", text_plain))
            if c:
                rep["terminology"].append(f"variant '{v}' of '{g.get('term')}' used {c} times")
    # F. voice
    if a.voice == "third":
        opens = []
        for n, sec, line, tags in lines:
            q = re.sub(r"``.*?''|\"[^\"]*\"", " ", line)
            for m in FIRST_PERSON.finditer(q):
                rep["voice"].append({"line": n, "text": q[max(0, m.start()-30):m.end()+30].strip()})
            if re.search(r"\bthe authors\b(?!\s+of\b)", q, re.I):
                rep["voice"].append({"line": n, "text": "'the authors' used as a self-reference? " + q.strip()[:90]})
            for s in sentences(q):
                opens.append((n, bool(THIS_WORK.match(s))))
        total = sum(o for _, o in opens)
        run = best = 0
        for _, o in opens:
            run = run + 1 if o else 0
            best = max(best, run)
        if total > max(3, len(opens) // 25) or best >= 2:
            rep["voice"].append({"line": 0, "text": f"{total} sentences open with 'This work/paper/study' "
                                 f"(longest run {best}); vary the grammatical subject"})
    # G. repeated sentences across sections
    sents = [(sec, s) for n, sec, line, tags in lines for s in sentences(line) if len(s.split()) >= 10]
    for i in range(len(sents)):
        for j in range(i + 1, len(sents)):
            if sents[i][0] != sents[j][0] and difflib.SequenceMatcher(None, sents[i][1].lower(), sents[j][1].lower()).ratio() > 0.85:
                rep["repetition"].append(f"near-identical sentences in {sents[i][0]} and {sents[j][0]}: {sents[i][1][:80]}")
    # H. compile
    if a.compile:
        if shutil.which("latexmk"):
            d = tempfile.mkdtemp(prefix="swc_")
            shutil.copytree(a.compile, d, dirs_exist_ok=True)
            shutil.copy(a.main, os.path.join(d, os.path.basename(a.main)))
            p = subprocess.run(["latexmk", "-pdf", "-interaction=nonstopmode", "-f", os.path.basename(a.main)],
                               cwd=d, capture_output=True, text=True, timeout=600)
            log = load(os.path.join(d, os.path.splitext(os.path.basename(a.main))[0] + ".log")) \
                if os.path.exists(os.path.join(d, os.path.splitext(os.path.basename(a.main))[0] + ".log")) else ""
            rep["compile"].append({"pdf": os.path.exists(os.path.join(d, os.path.splitext(os.path.basename(a.main))[0] + ".pdf")),
                                   "errors": sorted(set(re.findall(r"^! (.+)$", log, re.M)))[:20],
                                   "undefined_refs": len(re.findall(r"Reference `[^']+' on page", log)),
                                   "undefined_cites": len(re.findall(r"Citation `[^']+' on page", log))})
        else:
            rep["compile"].append({"pdf": None, "note": "latexmk not available: compilation NOT verified"})
    out = {k: v for k, v in rep.items()}
    out["summary"] = {k: len(v) for k, v in rep.items()}
    out["sections"] = secs
    json.dump(out, open(a.out, "w"), indent=1, ensure_ascii=False)
    for k, v in out["summary"].items():
        print(f"{k:<12} {v}")
    return 0


def outline(a):
    """Reverse outline: one line per paragraph (first sentence ... last sentence [tags]), grouped by section."""
    tex = load(a.main).split("\\begin{document}", 1)[-1].split("\\end{document}", 1)[0]
    tex = re.sub(r"\\begin\{abstract\}", lambda m: "\n\n\\section{Abstract}\n", tex)
    tex = re.sub(r"(\\(?:sub)*section\*?\{[^}]*\})", r"\n\n\1\n\n", tex)
    out, sec, last = [], "front", None
    for b in re.split(r"\n\s*\n", tex):
        s = SECTION.search(b)
        if s:
            sec = s.group(2)
            continue
        prose = re.sub(r"(?<!\\)%.*", "", b)
        for e in SKIP_ENVS:   # v1.1: drop display environments but keep the paragraph's prose
            prose = re.sub(r"\\begin\{" + re.escape(e) + r"\}.*?\\end\{" + re.escape(e) + r"\}", " [display] ", prose, flags=re.S)
        prose = re.sub(r"\\label\{[^}]*\}|\\begin\{[^}]*\}|\\end\{[^}]*\}", " ", prose)
        ss = sentences(prose)
        if not ss or not re.search(r"[a-z]{4,}", prose):
            continue
        tags = sorted(set(TAGID.findall(b)))
        if sec != last:
            out.append(f"\n## {sec}")
            last = sec
        out.append(f"- {ss[0][:220]}" + (f" ... {ss[-1][:160]}" if len(ss) > 1 else "") + (f"  [{' '.join(tags)}]" if tags else ""))
    open(a.out, "w").write("\n".join(out).strip() + "\n")
    print(f"wrote {a.out}")


def strip(a):
    tex = load(a.main)
    out = "\n".join(TAG.sub("", l).rstrip() if TAG.search(l) else l for l in tex.split("\n"))
    open(a.out, "w", encoding="utf-8").write(out)
    print(f"wrote {a.out}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("check"); p.add_argument("main"); p.add_argument("--registry"); p.add_argument("--bib")
    p.add_argument("--voice", default="venue"); p.add_argument("--compile"); p.add_argument("-o", "--out", required=True)
    p = sub.add_parser("outline"); p.add_argument("main"); p.add_argument("-o", "--out", required=True)
    p = sub.add_parser("strip"); p.add_argument("main"); p.add_argument("-o", "--out", required=True)
    a = ap.parse_args()
    return {"check": check, "outline": outline, "strip": strip}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main() or 0)
