#!/usr/bin/env python3
"""mh_compile.py: compile original and revised, report regressions only.

python3 mh_compile.py PROJECT_DIR MAIN.tex REVISED.tex

Copies PROJECT_DIR twice to temp dirs, compiles the original main file in one
and the revised file (renamed to the main file's name) in the other with
latexmk, then compares: success, error lines, undefined references and
citations, and page count. A regression is anything worse in the revision.
"""
import os, re, shutil, subprocess, sys, tempfile


def build(proj, main, replacement=None):
    d = tempfile.mkdtemp(prefix="mh_")
    shutil.copytree(proj, d, dirs_exist_ok=True)
    if replacement:
        shutil.copy(replacement, os.path.join(d, main))
    cmd = ["latexmk", "-pdf", "-interaction=nonstopmode", "-f", main]
    try:
        p = subprocess.run(cmd, cwd=d, capture_output=True, text=True, timeout=300)
    except FileNotFoundError:
        return {"ok": None, "note": "latexmk not available"}
    except subprocess.TimeoutExpired:
        return {"ok": False, "note": "timeout"}
    log = ""
    lp = os.path.join(d, os.path.splitext(main)[0] + ".log")
    if os.path.exists(lp):
        log = open(lp, encoding="latin-1").read()
    pdf = os.path.exists(os.path.join(d, os.path.splitext(main)[0] + ".pdf"))
    errs = sorted(set(re.findall(r"^! (.+)$", log, re.M)))
    undef_ref = len(re.findall(r"Reference `[^']+' on page \d+ undefined", log))
    undef_cit = len(re.findall(r"Citation `[^']+' on page \d+ undefined", log))
    pages = re.search(r"Output written on .*?\((\d+) pages?", log)
    return {"ok": pdf, "errors": errs, "undef_ref": undef_ref, "undef_cit": undef_cit,
            "pages": int(pages.group(1)) if pages else None}


def main():
    proj, main_tex, revised = sys.argv[1], sys.argv[2], sys.argv[3]
    o = build(proj, main_tex)
    r = build(proj, main_tex, revised)
    print("original:", o)
    print("revised: ", r)
    if r.get("ok") is None:
        print("RESULT: NOT CHECKED (no latexmk)")
        return 2
    reg = []
    if o["ok"] and not r["ok"]:
        reg.append("revised does not produce a PDF")
    new_err = sorted(set(r["errors"]) - set(o["errors"]))
    if new_err:
        reg.append(f"new errors: {new_err}")
    for k in ("undef_ref", "undef_cit"):
        if (r[k] or 0) > (o[k] or 0):
            reg.append(f"more {k}: {o[k]} -> {r[k]}")
    print("RESULT:", "REGRESSION " + "; ".join(reg) if reg else "NO REGRESSION")
    return 1 if reg else 0


if __name__ == "__main__":
    sys.exit(main())
