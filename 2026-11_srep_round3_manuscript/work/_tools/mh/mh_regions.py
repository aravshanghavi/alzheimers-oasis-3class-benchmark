#!/usr/bin/env python3
"""mh_regions.py: extract editable prose regions from LaTeX (allowlist).

Usage: python3 mh_regions.py SOURCE.tex [--plain] -o regions.json

Everything that is not provably prose becomes an opaque placeholder
(inside a region) or is excluded (outside any region). The model only
ever sees region text, with placeholders written as [[P1]], [[P2]], ...
"""
import json, re, sys, hashlib, argparse

PROSE_ARG = {"section", "subsection", "subsubsection", "paragraph", "chapter",
             "caption", "footnote", "title"}
BOUNDARY = {"par", "item", "maketitle", "newpage", "clearpage", "bibliography",
            "bibliographystyle", "printbibliography", "appendix", "tableofcontents",
            "noindent", "medskip", "bigskip", "smallskip", "vspace", "hspace", "centering"}
VERBLIKE = {"verb", "lstinline", "mintinline", "path", "url"}
DESCEND_ENVS = {"abstract", "itemize", "enumerate", "description"}
CAPTION_ONLY_ENVS = {"figure", "figure*", "table", "table*", "wrapfigure", "subfigure", "sidewaysfigure"}
KNOWN = {"cite", "citep", "citet", "citealp", "citeauthor", "citeyear", "parencite", "textcite",
         "autocite", "cites", "ref", "eqref", "autoref", "cref", "Cref", "pageref", "label",
         "emph", "textbf", "textit", "textsc", "texttt", "textrm", "textsf", "underline",
         "url", "href", "footnote", "ldots", "dots", "textellipsis", "textemdash", "textendash",
         "%", "&", "#", "_", "$", "{", "}", ",", ";", ":", "!", " ", "\\", "xspace", "ie", "eg", "etal"}
ZONES = [("abstract", "abstract"), ("introduction", "introduction"), ("background", "introduction"),
         ("related", "related"), ("method", "methods"), ("material", "methods"),
         ("experimental setup", "methods"), ("setup", "methods"), ("result", "results"),
         ("experiment", "results"), ("evaluation", "results"), ("discussion", "discussion"),
         ("limitation", "discussion"), ("conclusion", "conclusion"), ("acknowledg", "acknowledgments"),
         ("availability", "statements"), ("ethic", "statements"), ("competing", "statements"),
         ("declaration", "statements"), ("ai use", "statements"), ("disclosure", "statements")]


def match_brace(s, i, o="{", c="}"):
    """s[i] == o. Return index after matching close, or -1."""
    depth = 0
    j = i
    while j < len(s):
        ch = s[j]
        if ch == "\\":
            j += 2
            continue
        if ch == o:
            depth += 1
        elif ch == c:
            depth -= 1
            if depth == 0:
                return j + 1
        j += 1
    return -1


def absorb_args(s, p, allow_space):
    """From position p, absorb adjacent [..] and {..} groups. Return new end."""
    while True:
        q = p
        if allow_space:
            while q < len(s) and s[q] in " \t":
                q += 1
            if q < len(s) and s[q] == "\n":
                q2 = q + 1
                while q2 < len(s) and s[q2] in " \t":
                    q2 += 1
                if q2 < len(s) and s[q2] == "\n":
                    return p  # blank line ends it
                q = q2
        if q < len(s) and s[q] == "*" and q == p:
            p = q + 1
            continue
        if q < len(s) and s[q] in "{[":
            e = match_brace(s, q, s[q], "}" if s[q] == "{" else "]")
            if e < 0:
                return p
            p = e
            continue
        return p


def mandatory_arg(s, p):
    """Macro token ends at p. Skip *, [opt]; return (inner_start, inner_end, end) of first {..}."""
    q = p
    if q < len(s) and s[q] == "*":
        q += 1
    while True:
        while q < len(s) and s[q] in " \t\n":
            q += 1
        if q < len(s) and s[q] == "[":
            e = match_brace(s, q, "[", "]")
            if e < 0:
                return None
            q = e
            continue
        break
    if q < len(s) and s[q] == "{":
        e = match_brace(s, q)
        if e < 0:
            return None
        return (q + 1, e - 1, e)
    return None


class Extractor:
    def __init__(self, src, fname):
        from pylatexenc.latexwalker import LatexWalker
        self.LW = LatexWalker
        self.s = src
        self.fname = fname
        self.regions = []
        self.excluded = []
        self.unknown_macros = {}
        self.zone = "body"
        self.run = []

    # ---- run handling
    def add_text(self, a, b):
        if b > a:
            self.run.append(("t", a, b))

    def add_ph(self, a, b):
        if b > a:
            self.run.append(("p", a, b))

    def flush(self, kind="body"):
        run, self.run = self.run, []
        if not any(k == "t" and re.search(r"[A-Za-z]", self.s[a:b]) for k, a, b in run):
            return
        # trim leading/trailing whitespace-only text pieces
        while run and run[0][0] == "t" and not self.s[run[0][1]:run[0][2]].strip():
            run.pop(0)
        while run and run[-1][0] == "t" and not self.s[run[-1][1]:run[-1][2]].strip():
            run.pop()
        if not run:
            return
        k, a, b = run[0]
        if k == "t":
            a += len(self.s[a:b]) - len(self.s[a:b].lstrip())
            run[0] = (k, a, b)
        k, a2, b2 = run[-1]
        if k == "t":
            b2 = a2 + len(self.s[a2:b2].rstrip())
            run[-1] = (k, a2, b2)
        start, end = run[0][1], run[-1][2]
        text, phs, n = [], {}, 0
        for k, a, b in run:
            if k == "t":
                text.append(self.s[a:b])
            else:
                n += 1
                phs[f"P{n}"] = {"start": a, "end": b, "src": self.s[a:b]}
                text.append(f"[[P{n}]]")
        raw = self.s[start:end]
        rid = f"{self.fname}#R{len(self.regions)+1}"
        self.regions.append({"id": rid, "file": self.fname, "start": start, "end": end,
                             "zone": self.zone, "kind": kind, "raw": raw,
                             "sha": hashlib.sha1(raw.encode()).hexdigest(),
                             "text": "".join(text), "placeholders": phs})

    def exclude(self, a, b, why):
        self.excluded.append({"file": self.fname, "start": a, "end": b, "why": why,
                              "snippet": self.s[a:min(b, a + 60)]})

    # ---- parsing
    def nodes(self, a, b):
        w = self.LW(self.s[:b], tolerant_parsing=True)
        nl, _, _ = w.get_latex_nodes(pos=a)
        return nl

    def walk_span(self, a, b, kind):
        try:
            nl = self.nodes(a, b)
        except Exception as e:  # parser failure: exclude the whole span
            self.flush(kind)
            self.exclude(a, b, f"parse error: {e}")
            return
        self.walk(nl, kind, a, b)
        self.flush(kind)

    def set_zone_from(self, title):
        t = title.lower()
        for key, z in ZONES:
            if key in t:
                self.zone = z
                return
        self.zone = "body"

    def walk(self, nl, kind, lo, hi):
        from pylatexenc.latexwalker import (LatexCharsNode, LatexMacroNode, LatexEnvironmentNode,
                                            LatexMathNode, LatexGroupNode, LatexCommentNode,
                                            LatexSpecialsNode)
        s = self.s
        skip = lo
        for nd in nl:
            if nd is None:
                continue
            a, b = nd.pos, nd.pos + nd.len
            if b <= skip:
                continue
            if isinstance(nd, (LatexCharsNode, LatexSpecialsNode)):
                a = max(a, skip)
                seg = s[a:b]
                # paragraph breaks
                last = a
                for m in re.finditer(r"\n[ \t]*\n", seg):
                    self.add_text(last, a + m.start())
                    self.flush(kind)
                    last = a + m.end()
                self.add_text(last, b)
                continue
            if a < skip:
                # node started inside an absorbed span: treat rest as opaque
                self.add_ph(skip, b)
                skip = b
                continue
            if isinstance(nd, LatexCommentNode):
                self.add_ph(a, b)
                continue
            if isinstance(nd, LatexMathNode):
                if nd.displaytype == "inline":
                    self.add_ph(a, b)
                else:
                    self.flush(kind)
                    self.exclude(a, b, "display math")
                continue
            if isinstance(nd, LatexGroupNode):
                self.add_ph(a, b)
                continue
            if isinstance(nd, LatexEnvironmentNode):
                name = nd.environmentname
                self.flush(kind)
                if name == "document":
                    inner_a = s.find("}", a) + 1
                    self.walk(nd.nodelist, "body", inner_a, b)
                    self.flush("body")
                elif name in DESCEND_ENVS:
                    old = self.zone
                    if name == "abstract":
                        self.zone = "abstract"
                    inner = "abstract" if name == "abstract" else "item"
                    self.walk(nd.nodelist, inner, a, b)
                    self.flush(inner)
                    if name == "abstract":
                        self.zone = old
                elif name in CAPTION_ONLY_ENVS:
                    found = False
                    for m in re.finditer(r"\\caption(?![A-Za-z])", s[a:b]):
                        p = a + m.end()
                        arg = mandatory_arg(s, p)
                        if arg:
                            found = True
                            self.walk_span(arg[0], arg[1], "caption")
                    self.exclude(a, b, f"environment {name} (only captions editable)" if found
                                 else f"environment {name}")
                else:
                    self.exclude(a, b, f"environment {name}")
                skip = b
                continue
            if isinstance(nd, LatexMacroNode):
                name = nd.macroname
                tok_end = a + 1 + len(name)
                if name in VERBLIKE:
                    q = tok_end
                    if q < len(s) and s[q] == "*":
                        q += 1
                    if name in ("url", "path") or (q < len(s) and s[q] in "{["):
                        e = absorb_args(s, q, allow_space=False)
                    elif q < len(s):
                        d = s[q]
                        e2 = s.find(d, q + 1)
                        e = e2 + 1 if e2 > 0 else b
                    else:
                        e = b
                    if name == "mintinline":
                        e = absorb_args(s, e, allow_space=False)
                    self.add_ph(a, max(e, b))
                    skip = max(e, b)
                    continue
                if name in PROSE_ARG:
                    arg = mandatory_arg(s, tok_end)
                    if not arg:
                        self.add_ph(a, b)
                        skip = b
                        continue
                    if name == "footnote":
                        self.add_ph(a, arg[2])
                        saved = self.run
                        self.run = []
                        self.walk_span(arg[0], arg[1], "footnote")
                        self.run = saved
                    else:
                        self.flush(kind)
                        if name not in ("caption", "title"):
                            self.set_zone_from(s[arg[0]:arg[1]])
                        k2 = {"caption": "caption", "title": "title"}.get(name, "heading")
                        oldz = self.zone
                        if name == "title":
                            self.zone = "title"
                        self.walk_span(arg[0], arg[1], k2)
                        if name == "title":
                            self.zone = oldz
                    skip = max(arg[2], b)
                    continue
                if name in BOUNDARY:
                    self.flush(kind)
                    e = absorb_args(s, max(b, tok_end), allow_space=False)
                    self.exclude(a, e, f"\\{name}")
                    skip = e
                    continue
                known = name in KNOWN or (nd.nodeargd is not None and nd.nodeargd.argnlist)
                if not (name in KNOWN):
                    self.unknown_macros[name] = self.unknown_macros.get(name, 0) + 1
                e = absorb_args(s, max(b, tok_end), allow_space=not known)
                self.add_ph(a, e)
                skip = e
                continue
            # anything else: opaque
            self.add_ph(a, b)
            skip = b


def preamble_macros(src):
    names = re.findall(r"\\(?:re)?newcommand\*?\s*\{?\\([A-Za-z@]+)", src)
    names += re.findall(r"\\(?:Declare(?:Robust|Math)Command|def)\s*\{?\\([A-Za-z@]+)", src)
    return sorted(set(names))


def extract(path, plain=False):
    src = open(path, encoding="utf-8").read()
    fname = path.split("/")[-1]
    if plain:
        regs, pos = [], 0
        for m in re.finditer(r"(?:[^\n]|\n(?![ \t]*\n))+", src):
            raw = m.group(0)
            if not raw.strip():
                continue
            a = m.start() + len(raw) - len(raw.lstrip())
            b = m.start() + len(raw.rstrip())
            raw = src[a:b]
            regs.append({"id": f"{fname}#R{len(regs)+1}", "file": fname, "start": a, "end": b,
                         "zone": "body", "kind": "plain", "raw": raw,
                         "sha": hashlib.sha1(raw.encode()).hexdigest(), "text": raw,
                         "placeholders": {}})
        return {"source": path, "mode": "plain", "regions": regs, "excluded": [],
                "unknown_macros": {}, "preamble_macros": []}
    ex = Extractor(src, fname)
    m = re.search(r"\\begin\{document\}", src)
    if m:
        ex.exclude(0, m.end(), "preamble")
        end = src.find(r"\end{document}")
        ex.walk_span(m.end(), end if end > 0 else len(src), "body")
    else:
        ex.walk_span(0, len(src), "body")
    return {"source": path, "mode": "latex", "regions": ex.regions, "excluded": ex.excluded,
            "unknown_macros": ex.unknown_macros, "preamble_macros": preamble_macros(src)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("source")
    ap.add_argument("--plain", action="store_true")
    ap.add_argument("--baseline", help="previous version: only regions whose text is new are in scope")
    ap.add_argument("-o", "--out", required=True)
    a = ap.parse_args()
    r = extract(a.source, a.plain)
    if a.baseline:
        base = re.sub(r"\s+", " ", open(a.baseline, encoding="utf-8").read())
        for g in r["regions"]:
            g["in_scope"] = re.sub(r"\s+", " ", g["raw"]) not in base
    else:
        for g in r["regions"]:
            g["in_scope"] = True
    json.dump(r, open(a.out, "w"), indent=1, ensure_ascii=False)
    print(f"{len(r['regions'])} editable regions ({sum(g['in_scope'] for g in r['regions'])} in scope), {len(r['excluded'])} excluded spans, "
          f"{len(r['unknown_macros'])} unknown macros treated as opaque: "
          f"{', '.join(sorted(r['unknown_macros'])) or 'none'}")
