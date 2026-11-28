#!/usr/bin/env python3
"""mh_report.py: sentence-level change report.

python3 mh_report.py regions.json check.json [--audit audit.json] [--approved IDS|all] -o report.txt

audit.json: {region_id: {"verdict": "EQUIVALENT"|"NOT EQUIVALENT"|"UNCERTAIN", "notes": "..."}}
Classes: STYLISTIC, TECHNICAL KEPT, SEMANTIC RISK, PROTECTED, NO CHANGE.
"""
import json, re, argparse, difflib
from collections import Counter

PH = re.compile(r"\[\[P\d+\]\]")


def sents(t):
    t = re.sub(r"\s+", " ", t).strip()
    return [x for x in re.split(r"(?<=[.!?])\s+(?=[A-Z\[(\\])", t) if x]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("regions")
    ap.add_argument("check")
    ap.add_argument("--audit")
    ap.add_argument("--approved", default="")
    ap.add_argument("-o", "--out", required=True)
    a = ap.parse_args()
    R = json.load(open(a.regions))
    C = {r["id"]: r for r in json.load(open(a.check))["regions"]}
    A = json.load(open(a.audit)) if a.audit else {}
    edited_ids = [k for k, v in C.items() if v.get("edited")]
    approved = set(edited_ids) if a.approved == "all" else set(x for x in a.approved.split(",") if x)
    counts = Counter()
    lines, changes, new_ngrams = [], [], Counter()
    for g in R["regions"]:
        if g["id"] not in C:
            counts["OUT OF SCOPE"] += len(sents(g["text"]))
            continue
        c = C[g["id"]]
        tech = [h["match"] for h in c["before"] if h["disp"] == "TECHNICAL-KEPT"]
        old_s = sents(g["text"])
        if not c.get("edited"):
            for s in old_s:
                cls = "TECHNICAL KEPT" if any(t.strip()[:15] in s for t in tech) else "NO CHANGE"
                counts[cls] += 1
            continue
        new_s = sents(c["new_text"])
        verdict = A.get(g["id"], {}).get("verdict")
        if c["status"] == "BLOCKED":
            state, cls_changed = "REVERTED (stage 1: " + "; ".join(c["reasons"]) + ")", "SEMANTIC RISK"
        elif verdict == "NOT EQUIVALENT":
            state, cls_changed = "REVERTED (stage 2: not equivalent)", "SEMANTIC RISK"
        elif verdict == "UNCERTAIN" or (g["id"] not in approved):
            state, cls_changed = "HELD FOR OWNER APPROVAL", "SEMANTIC RISK"
        else:
            state, cls_changed = "APPLIED", "STYLISTIC"
        sm = difflib.SequenceMatcher(None, old_s, new_s, autojunk=False)
        for tag, i1, i2, j1, j2 in sm.get_opcodes():
            if tag == "equal":
                counts["NO CHANGE"] += i2 - i1
                continue
            counts[cls_changed] += max(i2 - i1, j2 - j1)
            before = " ".join(old_s[i1:i2])
            after = " ".join(new_s[j1:j2])
            changes.append((g["id"], g["zone"], cls_changed, state, before, after,
                            A.get(g["id"], {}).get("notes", ""), c.get("logged", [])))
            if state == "APPLIED":
                ow = Counter(" ".join(w) for s in old_s[i1:i2] for w in zip(*[s.lower().split()[k:] for k in range(3)]))
                nw = Counter(" ".join(w) for s in new_s[j1:j2] for w in zip(*[s.lower().split()[k:] for k in range(3)]))
                new_ngrams.update(nw - ow)
                for s in new_s[j1:j2]:
                    w = s.split()
                    if len(w) >= 2:
                        new_ngrams["OPENER: " + " ".join(w[:2]).lower()] += 1
    prot = Counter(e["why"].split(" (")[0] for e in R.get("excluded", []))
    lines.append("MANUSCRIPT-HUMANIZER REPORT")
    lines.append(f"Source: {R['source']}  mode: {R['mode']}")
    lines.append("")
    lines.append("Sentence classes:")
    for k in ("STYLISTIC", "TECHNICAL KEPT", "SEMANTIC RISK", "NO CHANGE", "OUT OF SCOPE"):
        lines.append(f"  {k:<15} {counts[k]}")
    lines.append(f"  PROTECTED       {sum(prot.values())} excluded spans: " +
                 ", ".join(f"{k} x{v}" for k, v in prot.most_common()))
    if R.get("unknown_macros"):
        lines.append("  Unknown macros kept opaque: " + ", ".join(sorted(R["unknown_macros"])))
    if not changes:
        lines.append("")
        lines.append("No change: text already meets the standard (or no edits were proposed).")
    rep = [(k, v) for k, v in new_ngrams.items() if v >= 3]
    if rep:
        lines.append("")
        lines.append("New repetition introduced by edits (CH3 anti-substitution check):")
        for k, v in sorted(rep, key=lambda x: -x[1]):
            lines.append(f"  '{k}' x{v}")
    lines.append("")
    lines.append("Changes:")
    for rid, zone, cls, state, b, af, notes, logged in changes:
        lines.append(f"- [{cls}] {rid} ({zone}) {state}")
        lines.append(f"    before: {b}")
        lines.append(f"    after:  {af}")
        for l in logged:
            lines.append(f"    logged: {l}")
        if notes:
            lines.append(f"    audit:  {notes}")
    open(a.out, "w").write("\n".join(lines) + "\n")
    print("\n".join(lines[:12]))


if __name__ == "__main__":
    main()
