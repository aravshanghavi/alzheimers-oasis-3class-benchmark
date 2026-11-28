#!/usr/bin/env python3
"""mh_apply.py: apply approved region edits by offset, then verify.

python3 mh_apply.py SOURCE.tex regions.json edits.json --approve IDS|all -o OUT.tex [--diff OUT.diff]

- Only regions listed in --approve (comma-separated ids, or 'all') are applied.
- Refuses to run if any region's original text no longer matches the source.
- Placeholders [[Pn]] are re-filled from the ORIGINAL source spans, recursively,
  so nested regions (for example a footnote inside a paragraph) render correctly.
- After writing, independently verifies that every changed byte lies inside an
  approved region. Any violation deletes the output and exits non-zero.
"""
import json, re, sys, argparse, hashlib, difflib

PH = re.compile(r"\[\[(P\d+)\]\]")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("source")
    ap.add_argument("regions")
    ap.add_argument("edits")
    ap.add_argument("--approve", required=True)
    ap.add_argument("-o", "--out", required=True)
    ap.add_argument("--diff")
    a = ap.parse_args()
    src = open(a.source, encoding="utf-8").read()
    R = json.load(open(a.regions))
    edits = json.load(open(a.edits))
    regs = sorted(R["regions"], key=lambda g: (g["start"], -g["end"]))
    approve = set(edits) if a.approve == "all" else set(x for x in a.approve.split(",") if x)
    for g in regs:
        if hashlib.sha1(src[g["start"]:g["end"]].encode()).hexdigest() != g["sha"]:
            sys.exit(f"ABORT: source changed since extraction at {g['id']}. Re-extract regions.")
    for rid in approve:
        if rid not in edits:
            sys.exit(f"ABORT: approved id {rid} has no edit")
        g = next((x for x in regs if x["id"] == rid), None)
        if g is None:
            sys.exit(f"ABORT: unknown region {rid}")
        if PH.findall(edits[rid]) != PH.findall(g["text"]):
            sys.exit(f"ABORT: placeholder sequence changed in {rid}")

    def top_regions(lo, hi, exclude=None):
        inside = [g for g in regs if lo <= g["start"] and g["end"] <= hi and g is not exclude]
        tops = []
        for g in inside:
            if not any(h is not g and h["start"] <= g["start"] and g["end"] <= h["end"] and
                       (h["start"], -h["end"]) != (g["start"], -g["end"]) for h in inside):
                tops.append(g)
        return sorted(tops, key=lambda g: g["start"])

    def render_span(lo, hi, exclude=None):
        out, p = [], lo
        for g in top_regions(lo, hi, exclude):
            out.append(src[p:g["start"]])
            out.append(render_region(g))
            p = g["end"]
        out.append(src[p:hi])
        return "".join(out)

    def render_region(g):
        text = edits[g["id"]] if g["id"] in approve else g["text"]
        phs = g["placeholders"]
        def fill(m):
            ph = phs[m.group(1)]
            return render_span(ph["start"], ph["end"], exclude=g)
        return PH.sub(fill, text)

    out = render_span(0, len(src))
    # independent verification: every change must fall inside an approved region
    allowed = [(g["start"], g["end"]) for g in regs if g["id"] in approve]
    bad = []
    sl, ol = src.splitlines(True), out.splitlines(True)
    soff = [0]
    for ln in sl:
        soff.append(soff[-1] + len(ln))
    ooff = [0]
    for ln in ol:
        ooff.append(ooff[-1] + len(ln))
    lm = difflib.SequenceMatcher(None, sl, ol, autojunk=False)
    for tag, i1, i2, j1, j2 in lm.get_opcodes():
        if tag == "equal":
            continue
        s0, s1, o0, o1 = soff[i1], soff[i2], ooff[j1], ooff[j2]
        cm = difflib.SequenceMatcher(None, src[s0:s1], out[o0:o1], autojunk=False)
        for t2, a1, a2, b1, b2 in cm.get_opcodes():
            if t2 == "equal":
                continue
            x1, x2 = s0 + a1, s0 + a2
            if not any(s <= x1 and x2 <= e for s, e in allowed):
                bad.append((t2, src[max(0, x1-30):x2+30], out[max(0, o0+b1-30):o0+b2+30]))
    if bad:
        for b in bad[:10]:
            print("VIOLATION:", b)
        sys.exit("ABORT: changes outside approved regions. Output not written.")
    open(a.out, "w", encoding="utf-8").write(out)
    if a.diff:
        d = difflib.unified_diff(src.splitlines(True), out.splitlines(True),
                                 fromfile="original/" + a.source.split("/")[-1],
                                 tofile="revised/" + a.out.split("/")[-1])
        open(a.diff, "w", encoding="utf-8").write("".join(d))
    print(f"applied {len(approve)} region edits; verification passed; wrote {a.out}")


if __name__ == "__main__":
    main()
