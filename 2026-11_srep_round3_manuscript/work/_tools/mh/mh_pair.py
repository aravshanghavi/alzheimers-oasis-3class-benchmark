#!/usr/bin/env python3
"""mh_pair.py: document-pair preservation checks shared by scientific-writer and manuscript-humanizer.

Subcommands
  apply   SOURCE CHANGES.json --use IDS|all|auto [--audit AUDIT.json] -o OUT [--log LOG.json]
          Apply a clarity change list to a source file. Each change is
          {"id", "before", "after", "class"}; "before" must occur exactly once in
          the source and changes must not overlap. Bytes outside change spans are
          untouched by construction. --use auto applies every change whose class is
          editorial or emphasis and, when --audit is given, whose audit verdict is
          EDITORIAL or EMPHASIS. Withheld changes are listed for the author.
  check   OLD NEW [--plain] [--profile clarity|strict] [--changes CHANGES.json] [--authorized AUTH.json] -o REPORT.json
          Stage 1 over a document pair. Regions of both files are aligned and each
          changed block is compared mechanically. Writes the auditor packet.
  e2e     BASELINE FINAL [--stages S1.tex,S2.tex,...] [--audited 1,2] [--authorized AUTH.json] [--plain] -o REPORT.json
          End-to-end check of the final text against the authorized baseline.
          Runs stage 1 on every changed block and marks which blocks still need a
          fresh auditor. A block is "covered" only if exactly one stage changed it
          AND that stage is listed in --audited (stage k = the transition into the
          k-th file after the baseline: S1 is 1, S2 is 2, ..., FINAL is last).
          With no --audited, every changed block goes to the auditor (v1.3 fix).

Authorized changes (AUTH.json): a list of records
  {"id", "source" (e.g. "R2.3", "edits.md item 4", "author approval"), "description",
   "before"?: text in BASELINE, "after"?: replacement,
   "allow"?: {"numbers_removed": [...], "numbers_added": [...], "cites_added": [...], "cites_removed": [...],
              "idents_removed": [...], "idents_added": [...]}}
Records with before/after are applied to the baseline first, so the comparison is
against the authorized baseline. Allowances relax only the named mechanical checks.
Every record is passed to the auditor so a legitimate new finding is not rejected.
"""
import json, re, sys, argparse, difflib, hashlib, os
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mh_check as C       # noqa: E402
import mh_regions as RG    # noqa: E402

CITE = re.compile(r"\\(?:cite[a-z]*|parencite|textcite|autocite)\*?(?:\[[^\]]*\])*\{([^}]*)\}")
REF = re.compile(r"\\(?:ref|eqref|autoref|cref|Cref|pageref|label)\{([^}]*)\}")
MATH = re.compile(r"\$[^$]+\$|\\\(.+?\\\)")


def norm(s):
    return re.sub(r"\s+", " ", s).strip()


TRACE = re.compile(r"(?<!\\)%[ \t]*(?:@(?:[CEQ]\d+[a-z]?|L:[\w:.-]+)[ \t]*)+")


def resolved(reg):
    """Region text with placeholders replaced by their LaTeX source. scientific-writer trace tags
    (% @C2 @E4) are bookkeeping, not content, so adding or updating them never trips a check (v1.4)."""
    phs = reg.get("placeholders", {})
    return TRACE.sub(" ", C.PH.sub(lambda m: phs.get(m.group(0)[2:-2], {}).get("src", m.group(0)), reg["text"]))


def extract(path, plain):
    if plain:
        return RG.extract(path, plain=True)
    return RG.extract(path)


def keys(rx, t):
    c = Counter()
    for m in rx.finditer(t):
        for k in m.group(1).split(","):
            c[k.strip()] += 1
    return c


def prose(t):
    """Text with math, citations and refs removed, for number and lexicon comparison."""
    t = MATH.sub(" ", t)
    t = CITE.sub(" ", t)
    t = REF.sub(" ", t)
    return t


def nonref(t):
    """Text with citations and refs removed but math kept: numbers inside math still count as numbers."""
    return REF.sub(" ", CITE.sub(" ", t))


def lexdiff(a, b):
    la, lb = C.lex_counts(prose(a)), C.lex_counts(prose(b))
    return ([f"{C.pretty(k)} x{v}" for k, v in (la - lb).items()],
            [f"{C.pretty(k)} x{v}" for k, v in (lb - la).items()])


NUMERIC_MATH = re.compile(r"^\$\s*[-+]?[\d.,\s]+(?:\^\{?\\circ\}?|\\%|\s*\\times\s*[\d.]+)?\s*\$$")


def compare_block(old, new, profile, allow, scope="unit"):
    """old/new: resolved LaTeX text of an aligned block (or of one change when scope="change").
    Returns (blocks, focus)."""
    blocks, focus = [], []
    allow = allow or {}
    where = "in this change (check whether it survives elsewhere in the passage)" if scope == "change" else "from this block"
    def gate(kind, oldc, newc, rem_key, add_key):
        lost = [k for k in oldc if newc[k] == 0 and k not in allow.get(rem_key, [])]
        new_ = [k for k in newc if oldc[k] == 0 and k not in allow.get(add_key, [])]
        fewer = {k: (oldc[k], newc[k]) for k in oldc if 0 < newc[k] < oldc[k]}
        if profile == "strict":
            if oldc != newc:
                d1 = {k: v for k, v in (oldc - newc).items() if k not in allow.get(rem_key, [])}
                d2 = {k: v for k, v in (newc - oldc).items() if k not in allow.get(add_key, [])}
                if d1 or d2:
                    blocks.append(f"{kind} changed: removed {d1}, added {d2}")
        else:
            if lost:
                blocks.append(f"{kind} no longer present {where}: {lost}")
            if new_:
                blocks.append(f"new {kind} introduced: {new_}")
            if fewer:
                focus.append(f"{kind} occurrences reduced (still present): {fewer}. Auditor: confirm the removed occurrence was a duplicate")
    gate("citation keys", keys(CITE, old), keys(CITE, new), "cites_removed", "cites_added")
    gate("cross-references", keys(REF, old), keys(REF, new), "refs_removed", "refs_added")
    # v1.4: a purely numeric math token ($0.2$, $15^\circ$) that becomes prose ("0.2") is checked as a number, not as lost math
    om = Counter(norm(m) for m in MATH.findall(old)); nm = Counter(norm(m) for m in MATH.findall(new))
    newnums = C.nums(nonref(new))
    for k in list(om):
        if NUMERIC_MATH.match(k) and nm[k] == 0 and all(newnums[x] > 0 for x in C.nums(k)):
            focus.append(f"numeric math {k} now written as prose; value still present. Auditor: confirm the unit or notation is unchanged")
            nm[k] = om[k]
    gate("inline math", om, nm, "math_removed", "math_added")
    gate("numbers", C.nums(nonref(old)), C.nums(nonref(new)), "numbers_removed", "numbers_added")
    gate("identifiers", C.idents(nonref(old)), C.idents(nonref(new)), "idents_removed", "idents_added")
    for m in C.dash_gaps(prose(old), prose(new)):
        blocks.append(m)
    rem, add = lexdiff(old, new)
    if rem or add:
        msg = f"claim-polarity words changed: removed {rem}, added {add}"
        (blocks if profile == "strict" else focus).append(msg if profile == "strict" else
                                                          msg + ". Auditor: say for each whether scope, strength, causality or uncertainty changed")
    return blocks, focus


def align(R_old, R_new):
    a = [norm(resolved(g)) for g in R_old["regions"]]
    b = [norm(resolved(g)) for g in R_new["regions"]]
    sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
    units = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            continue
        units.append({"old_ids": [R_old["regions"][i]["id"] for i in range(i1, i2)],
                      "new_ids": [R_new["regions"][j]["id"] for j in range(j1, j2)],
                      "old": "\n\n".join(a[i1:i2]), "new": "\n\n".join(b[j1:j2]),
                      "old_span": [R_old["regions"][i1]["start"], R_old["regions"][i2-1]["end"]] if i2 > i1 else None})
    return units


def protected_changes(R_old, R_new, src_old, src_new):
    po = Counter(norm(src_old[e["start"]:e["end"]]) for e in R_old["excluded"] if e["why"] != "preamble")
    pn = Counter(norm(src_new[e["start"]:e["end"]]) for e in R_new["excluded"] if e["why"] != "preamble")
    pre_o = [norm(src_old[e["start"]:e["end"]]) for e in R_old["excluded"] if e["why"] == "preamble"]
    pre_n = [norm(src_new[e["start"]:e["end"]]) for e in R_new["excluded"] if e["why"] == "preamble"]
    out = []
    if pre_o != pre_n:
        out.append("preamble changed")
    for k, v in (po - pn).items():
        out.append(f"protected span changed or removed: {k[:90]}")
    for k, v in (pn - po).items():
        out.append(f"protected span added: {k[:90]}")
    return out


def load_changes(path):
    ch = json.load(open(path))
    return ch["changes"] if isinstance(ch, dict) else ch


def apply_changes(src, changes):
    spans = []
    for c in changes:
        n = src.count(c["before"])
        if n != 1:
            sys.exit(f"ABORT: change {c['id']}: 'before' occurs {n} times (must be exactly once)")
        i = src.index(c["before"])
        spans.append((i, i + len(c["before"]), c))
    spans.sort()
    for (a1, b1, c1), (a2, b2, c2) in zip(spans, spans[1:]):
        if a2 < b1:
            sys.exit(f"ABORT: changes {c1['id']} and {c2['id']} overlap")
    out, p = [], 0
    for a, b, c in spans:
        out.append(src[p:a]); out.append(c["after"]); p = b
    out.append(src[p:])
    return "".join(out)


def cmd_apply(a):
    src = open(a.source, encoding="utf-8").read()
    changes = load_changes(a.changes)
    audit = json.load(open(a.audit)) if a.audit else {}
    if a.use == "all":
        use = changes
    elif a.use == "auto":
        use = [c for c in changes if c.get("class", "editorial") in ("editorial", "emphasis")
               and (not audit or audit.get(c["id"], {}).get("verdict") in ("EDITORIAL", "EMPHASIS"))]
    else:
        ids = set(a.use.split(","))
        use = [c for c in changes if c["id"] in ids]
    withheld = [c for c in changes if c not in use]
    out = apply_changes(src, use)
    open(a.out, "w", encoding="utf-8").write(out)
    log = {"applied": [c["id"] for c in use],
           "withheld": [{"id": c["id"], "class": c.get("class"), "verdict": audit.get(c["id"], {}).get("verdict"),
                         "notes": audit.get(c["id"], {}).get("notes", ""), "before": c["before"], "after": c["after"]}
                        for c in withheld],
           "sha_in": hashlib.sha1(src.encode()).hexdigest(), "sha_out": hashlib.sha1(out.encode()).hexdigest()}
    if a.log:
        json.dump(log, open(a.log, "w"), indent=1, ensure_ascii=False)
    print(f"applied {len(use)} changes, withheld {len(withheld)}; wrote {a.out}")


def apply_authorized(src, auth):
    for r in auth:
        if r.get("before") is not None and r.get("after") is not None:
            if src.count(r["before"]) != 1:
                sys.exit(f"ABORT: authorized change {r['id']}: 'before' must occur exactly once in the baseline")
            src = src.replace(r["before"], r["after"])
    return src


def pair_report(old_path, new_path, plain, profile, auth, changes=None, old_text=None):
    src_old = old_text if old_text is not None else open(old_path, encoding="utf-8").read()
    src_new = open(new_path, encoding="utf-8").read()
    tmp = None
    if old_text is not None:
        d = os.path.join(os.path.dirname(os.path.abspath(old_path)), ".authorized")
        os.makedirs(d, exist_ok=True)
        tmp = os.path.join(d, os.path.basename(old_path))
        open(tmp, "w", encoding="utf-8").write(src_old)
    Ro, Rn = extract(tmp or old_path, plain), extract(new_path, plain)
    if tmp:
        os.remove(tmp)
    allow = {}
    for r in auth:
        for k, v in r.get("allow", {}).items():
            allow.setdefault(k, []).extend(v)
    units = align(Ro, Rn)
    rep = {"profile": profile, "protected": [] if plain else protected_changes(Ro, Rn, src_old, src_new),
           "units": [], "authorized": auth}
    for u in units:
        blocks, focus = compare_block(u["old"], u["new"], profile, allow)
        rec = dict(u, blocks=blocks, focus=focus, status="BLOCKED" if blocks else "PASS-STAGE1")
        if changes:
            rec["changes"] = [c["id"] for c in changes if u["old_span"] and
                              u["old_span"][0] <= src_old.find(c["before"]) < u["old_span"][1] + 1]
        rep["units"].append(rec)
    if changes:
        per = []
        for c in changes:
            b, f = compare_block(c["before"], c["after"], "clarity", allow, scope="change")
            per.append({"id": c["id"], "class": c.get("class"), "before": c["before"], "after": c["after"],
                        "focus": f + b})
        rep["changes"] = per
    rep["summary"] = {"units": len(units), "blocked": sum(r["status"] == "BLOCKED" for r in rep["units"]),
                      "protected_changes": len(rep["protected"])}
    return rep


def cmd_check(a):
    auth = json.load(open(a.authorized)) if a.authorized else []
    changes = load_changes(a.changes) if a.changes else None
    rep = pair_report(a.old, a.new, a.plain, a.profile, auth, changes)
    json.dump(rep, open(a.out, "w"), indent=1, ensure_ascii=False)
    for u in rep["units"]:
        print(f"{','.join(u['old_ids']) or '-':<30} -> {','.join(u['new_ids']) or '-':<30} {u['status']}")
        for x in u["blocks"]:
            print("    BLOCK:", x)
        for x in u["focus"]:
            print("    focus:", x)
    for x in rep["protected"]:
        print("PROTECTED:", x)
    print("SUMMARY", json.dumps(rep["summary"]))


def cmd_e2e(a):
    auth = json.load(open(a.authorized)) if a.authorized else []
    base = apply_authorized(open(a.baseline, encoding="utf-8").read(), auth)
    rep = pair_report(a.baseline, a.final, a.plain, "clarity", auth, old_text=base)
    stages = [base] + [open(p, encoding="utf-8").read() for p in (a.stages.split(",") if a.stages else [])] + \
             [open(a.final, encoding="utf-8").read()]
    flat = [norm(s) for s in stages]
    audited = {int(x) for x in (a.audited.split(",") if a.audited else [])}
    for u in rep["units"]:
        o, n = norm(u["old"]), norm(u["new"])
        # which stage boundaries changed this block? covered if exactly one transition did it
        has_old = [bool(o) and o in s for s in flat]
        has_new = [bool(n) and n in s for s in flat]
        trans = [k for k in range(len(flat) - 1) if has_old[k] and has_new[k + 1]]
        single = len(trans) == 1 and all(has_old[: trans[0] + 1]) and all(has_new[trans[0] + 1:])
        single = single and (trans[0] + 1) in audited
        u["needs_auditor"] = not single or bool(u["blocks"])
        u["covered_by_stage"] = trans[0] + 1 if single else None
    rep["summary"]["needs_auditor"] = sum(u["needs_auditor"] for u in rep["units"])
    json.dump(rep, open(a.out, "w"), indent=1, ensure_ascii=False)
    for u in rep["units"]:
        tag = "AUDIT" if u["needs_auditor"] else f"covered by stage {u['covered_by_stage']} audit"
        print(f"{','.join(u['old_ids']) or '-':<30} {u['status']:<12} {tag}")
        for x in u["blocks"]:
            print("    BLOCK:", x)
        for x in u["focus"]:
            print("    focus:", x)
    for x in rep["protected"]:
        print("PROTECTED:", x)
    print("SUMMARY", json.dumps(rep["summary"]))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("apply"); p.add_argument("source"); p.add_argument("changes")
    p.add_argument("--use", default="auto"); p.add_argument("--audit"); p.add_argument("-o", "--out", required=True)
    p.add_argument("--log")
    p = sub.add_parser("check"); p.add_argument("old"); p.add_argument("new"); p.add_argument("--plain", action="store_true")
    p.add_argument("--profile", default="clarity", choices=["clarity", "strict"]); p.add_argument("--changes")
    p.add_argument("--authorized"); p.add_argument("-o", "--out", required=True)
    p = sub.add_parser("e2e"); p.add_argument("baseline"); p.add_argument("final"); p.add_argument("--stages")
    p.add_argument("--audited", help="stage numbers whose own audit compared that stage's input and output")
    p.add_argument("--authorized"); p.add_argument("--plain", action="store_true"); p.add_argument("-o", "--out", required=True)
    a = ap.parse_args()
    {"apply": cmd_apply, "check": cmd_check, "e2e": cmd_e2e}[a.cmd](a)


if __name__ == "__main__":
    main()
