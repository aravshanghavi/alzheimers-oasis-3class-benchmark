#!/usr/bin/env python3
"""mh_check.py: hard-rule scan and stage-1 semantic preservation check.

Scan only:     python3 mh_check.py regions.json -o check.json
Check edits:   python3 mh_check.py regions.json --edits edits.json -o check.json

edits.json maps region id -> proposed new region text (placeholders kept
as [[Pn]]). Regions absent from edits.json are unchanged.
"""
import json, re, sys, argparse
from collections import Counter

PH = re.compile(r"\[\[P\d+\]\]")

# ---------- hard rules ----------
H5 = [r"\bit'?s not (?:just|only|merely)\b[^.]*?[,;]\s*it'?s\b", r"\bit is not (?:just|only|merely)\b[^.]*?[,;]\s*it is\b",
      r"\bis not (?:just|only|merely)\b[^.]*?,\s*(?:it|but)\b",
      r"\bisn'?t merely\b", r"\bis not merely\b", r"\bmore than just\b", r"\bin a world where\b",
      r"\ba testament to\b", r"\bspeaks volumes\b",
      r"\bthe beauty (?:lies|is) in\b", r"\blasting impression\b"]
# J8: "not only ... but (is|are|...)? also" is a judgment rule (Arav decision, v1.2), detected with variants
NOTONLY_J = r"\bnot only\b[^.]*?\bbut\b(?:\s+(?:is|are|was|were|it|they|has|have|can|will)){0,2}\s+also\b"
# J9 (v1.3, Arav decision): transitional openers are judged in context, not banned
H6 = r"^(Indeed|Moreover|Furthermore|Ultimately|In essence|Additionally|Notably)\b"
H7 = [r"\b(?:may|might|could|can)\s+(?:potentially|possibly|perhaps|conceivably)\b",
      r"\b(?:possibly|potentially|perhaps)\s+(?:may|might|could)\b",
      r"\b(?:seems?|appears?)\s+to\s+(?:suggest|indicate|imply)\b",
      r"\b(?:may|might|could)\s+(?:suggest|indicate|imply)\s+(?:a\s+)?(?:possible|potential)\b",
      r"\b(?:may|might|could)\s+(?:possibly|potentially)\s+(?:suggest|indicate)\b"]
ROLE = r"\bplay(?:s|ed|ing)? an? (?:crucial|pivotal|key|vital|critical|central|essential|important) roles?\b"
H8 = [r"\bit(?:'s| is) worth (?:noting|mentioning)\b", r"\bit(?:'s| is) important to (?:note|remember|highlight)\b",
      r"\bit should be noted that\b", r"\bvaluable insights?\b",
      r"\bin today'?s\b", r"\bin the realm of\b", r"\brest assured\b"]

# ---------- vocabulary ----------
CAT1 = [r"\bdelv(?:e|es|ed|ing)\b", r"\btapestry\b", r"\btestament\b", r"\brealms?\b", r"\bbeacons?\b",
        r"\bmyriad\b", r"\bembark(?:s|ed|ing)?\b", r"\bvibrant\b", r"\bboast(?:s|ed|ing)?\b",
        r"\bshowcas(?:e|es|ed|ing)\b", r"\bcommendable\b", r"\bmeticulous(?:ly)?\b", r"\bgarner(?:s|ed|ing)?\b",
        r"\bunlock(?:s|ed|ing)? (?:the )?(?:full )?potential\b", r"\bdive (?:deep )?into\b",
        r"\bgame[- ]?changer\b",
        r"\bseamless(?:ly)?\b", r"\bmultifaceted\b", r"\bintricate(?:ly)?\b", r"\bnuanced\b",
        r"\bresonat(?:e|es|ed|ing)\b"]
# claim-strength words: rewrite only with a genuinely equivalent wording, else keep and flag (v1.2 fix 1)
CAT1_STRENGTH = [r"\bgroundbreaking\b", r"\btransformative\b", r"\brevolutioni[sz]\w*\b", r"\brevolutionar(?:y|ies)\b", r"\bunderscor(?:e|es|ed|ing)\b", r"\bcrucial(?:ly)?\b"]
REVIEW = [r"\bpivotal\b", r"\bnavigat\w*\b", r"\bprofound(?:ly)?\b", r"\blandscapes?\b", r"\belevat\w*\b",
          r"\bfoster(?:s|ed|ing)?\b", r"\bharness(?:es|ed|ing)?\b", r"\brobust(?:ly|ness)?\b",
          r"\bleverag(?:e|es|ed|ing)\b", r"\bcomprehensive(?:ly)?\b", r"\bhighlight(?:s|ed|ing)?\b",
          r"\balign(?:s|ed|ing|ment)?\b", r"\barguably\b", r"\binterplay\b", r"\benduring\b",
          r"\badditionally\b", r"\bnovel\b", r"\bunprecedented\b", r"\bstate[- ]of[- ]the[- ]art\b",
          r"\bnotably\b", r"\bin (?:the|this|our) (?:modern|current|digital|contemporary) (?:era|age)\b"]
# context notes attached to REVIEW hits: detection is not replacement (v1.3)
CONTEXT_NOTES = [
    (r"\b(?:cellular|single[- ]cell|immune|tumou?r(?:[- ]immune)?|microenvironment|spatial|transcriptomic)\s+landscapes?\b",
     "field idiom in single-cell and spatial work for an atlas of cell states: keep when it names the constructed atlas, replace only if decorative"),
    (r"\bin (?:the|this|our) (?:modern|current|digital|contemporary) (?:era|age)\b",
     "keep if it names a real, defined period; otherwise state the actual time frame or delete"),
    (r"\bnavigat\w*\b", "literal movement through space is ordinary vocabulary; figurative uses (navigate challenges) are the tell"),
    (r"\blandscapes?\b", "figurative landscape is the tell; a defined technical landscape stays"),
]
# Kobak et al. 2025 (arXiv:2406.07016, Fig. S6) rare excess style words, a subset with no technical sense in Arav's fields.
# Corpus-level markers: report only, never evidence of AI authorship, never by themselves a reason to edit (v1.2 fix 6).
KOBAK = [r"\baccentuat\w*\b", r"\badept\b", r"\bakin\b", r"\bamidst\b", r"\bavenues?\b", r"\bbolster\w*\b",
         r"\bburgeoning\b", r"\bdelineat\w*\b", r"\bdiscern\w*\b", r"\belucidat\w*\b", r"\bencapsulat\w*\b",
         r"\bencompass\w*\b", r"\bendeavou?rs?\b", r"\bexceptional(?:ly)?\b", r"\bformidable\b", r"\bgroundwork\b",
         r"\bhinges?\b", r"\billuminat\w*\b", r"\bimperative\b", r"\bintricacies\b", r"\binvaluable\b",
         r"\bjuxtapos\w*\b", r"\bnoteworthy\b", r"\bnuances\b", r"\bpav(?:es|ed|ing) the way\b", r"\bpinpoint\w*\b",
         r"\bpioneer\w*\b", r"\bpoised\b", r"\bpropel\w*\b", r"\bremarkabl[ey]\b", r"\brenowned\b", r"\bscrutini[sz]\w*\b",
         r"\bshed(?:ding|s)? light\b", r"\bsurpass\w*\b", r"\buncharted\b", r"\bunderexplored\b", r"\bunparalleled\b",
         r"\bunravel\w*\b", r"\bunveil\w*\b", r"\buphold\w*\b", r"\bcornerstone\b", r"\bfocal point\b"]
# numeric ranges written with a hyphen or en dash (not citation brackets, not inside words)
RANGE = re.compile(r"(?<![\w.\[,])(\d+(?:\.\d+)?)(\s*(?:--|–|-)\s*)(\d+(?:\.\d+)?)(?![\w.]|\s*[,\]][\d\s,–-]*\])")
STYLE = {"dashes": "venue", "ranges": "venue", "voice": "venue", "after_clarity": "no"}   # --style (v1.2 fix 5, v1.4 voice and after_clarity)
# v1.4: Arav's manuscripts use third-person or impersonal authorial language (voice=third)
FIRST_PERSON = re.compile(r"\b(?:[Ww]e|[Oo]urs?|us|[Oo]urselves|[Mm]y|me)\b|\bI\s+(?:am|was|have|had|think|believe|propose[ds]?|found|find|use[ds]?|will|would|did|do|argue[ds]?|show(?:ed)?)\b")
THIS_WORK = re.compile(r"^(?:This|The present|In this) (?:work|paper|study|article|manuscript)\b")
CITE_SEMI_BEFORE = re.compile(r"\(\s*\d{4}[a-z]?\s*\)\s*$|\d{4}[a-z]?\s*$")
CITE_SEMI_AFTER = re.compile(r"^\s*[A-Z][\w'-]+(?:\s+(?:and|&)\s+[A-Z][\w'-]+|\s+et\s+al\.?)?[^;.]{0,25}?\(?\d{4}")

WHITELIST = [
    r"\bpivotal\s+(?:trial|trials|study|studies|phase|quantity|quantities|statistic|element|elements|column|row)\b",
    r"\b(?:robot|robotic|visual|vision-based|autonomous|indoor|outdoor|aerial|legged|social)\s+navigation\b",
    r"\bnavigation\s+(?:task|tasks|benchmark|policy|policies|agent|agents|system)\b",
    r"\bnavigat\w*\s+(?:their|its|the|a|an|our)\s+(?:surroundings|environment|environments|terrain|roads?|streets?|maze|space|scene|world)\b",
    r"\bprofound\s+(?:hypotension|hearing loss|deafness|intellectual disability|hypoglyc\w+|bradycardia|immunosuppression|neutropenia|thrombocytopenia)\b",
    r"\b(?:energy|fitness|loss|free[- ]energy|mutational|genomic|epigenetic|conformational|waddington|potential[- ]energy|optimi[sz]ation|adaptive|transcriptional)\s+landscapes?\b",
    r"\blandscape\s+(?:ecology|genetics|orientation)\b",
    r"\belevated\b(?!\s+(?:the|our|this|their|its)\b)",
    r"\belevation\b",
    r"\bfoster\s+care\b", r"\b(?:test|evaluation|eval)\s+harness(?:es)?\b",
    r"\brobust(?:ly)?\s+to\b", r"\brobustness\s+(?:to|against|of|check|checks|analysis|analyses)\b",
    r"\brobust\s+(?:statistics|regression|standard errors?|optimi[sz]ation|control|estimat\w+|covariance|PCA|multi-array|inference|methods?)\b",
    r"\badversarial(?:ly)?\s+robust\w*\b", r"\bcertified(?:ly)?\s+robust\w*\b",
    r"\b(?:high|low)[- ]leverage\b", r"\bleverage\s+(?:points?|scores?|statistics?|values?)\b", r"\bfinancial\s+leverage\b",
    r"\bcomprehensive\s+metabolic\s+panel\b",
    r"(?<![a-z])Highlights\b",
    r"\bhighlighted\s+(?:in|with)\s+(?:red|blue|green|bold|colou?r|yellow|grey|gray|orange|purple)\b",
    r"\b(?:sequence|multiple sequence|pairwise|structural|local|global)\s+alignments?\b",
    r"\balign(?:ed|ing)?\s+(?:to|against|with)\s+(?:the\s+)?(?:reference|genome|hg19|hg38|grch\d+|bwa|star|bowtie\w*|minimap\w*)\b",
    r"\balignment\s+(?:score|scores|tool|tools|algorithm|algorithms|rate|rates|file|files)\b",
    r"\b(?:model|ai|value|preference)\s+alignment\b", r"\balignment\s+(?:research|tax|problem)\b",
]

# ---------- claim-polarity lexicon (stage 1) ----------
LEX = {
    "NEG": [r"\bnot\b", r"\bno\b", r"\bnone\b", r"\bneither\b", r"\bnor\b", r"\bnever\b", r"\bwithout\b",
            r"\babsen(?:ce|t)\b", r"\black(?:s|ed|ing)?\b", r"\bfail(?:s|ed|ing)?\s+to\b", r"n't\b",
            r"\bnon-?significant(?:ly)?\b", r"\binsignificant(?:ly)?\b", r"\bcannot\b"],
    "SIG": [r"\bsignifican(?:t|tly|ce)\b", r"\bstatistically\b"],
    "CAUSE": [r"\bcaus(?:e|es|ed|ing|al|ally|ation)\b", r"\b(?:lead|leads|leading|led)\s+to\b", r"\bdriv(?:e|es|en|ing)\b",
              r"\bdrove\b", r"\binduc(?:e|es|ed|ing)\b", r"\bresult(?:s|ed|ing)?\s+in\b", r"\bprevent\w*\b",
              r"\bincreas\w*\b", r"\bdecreas\w*\b", r"\breduc\w*\b", r"\bimprov\w*\b", r"\bworsen\w*\b",
              r"\bprotect\w*\b", r"\bmediat\w*\b", r"\bdue\s+to\b", r"\bbecause\b", r"\btherefore\b",
              r"\bthus\b", r"\bhence\b", r"\bconsequently\b", r"\bso\s+that\b", r"\bdemonstrat\w*\b",
              r"\bprov(?:e|es|ed|en|ing)\b", r"\bestablish\w*\b", r"\bconfirm\w*\b"],
    "ASSOC": [r"\bassociat\w*\b", r"\bcorrelat\w*\b", r"\blinked\b", r"\brelated\s+to\b", r"\bpredict\w*\b"],
    "MODAL": [r"\bmay\b", r"\bmight\b", r"\bcould\b", r"\bcan\b", r"\bsuggest\w*\b", r"\bindicat\w*\b",
              r"\bappear(?:s|ed)?\b", r"\bseem(?:s|ed)?\b", r"\blikely\b", r"\bunlikely\b", r"\bpossibl[ey]\b",
              r"\bprobabl[ey]\b", r"\bperhaps\b", r"\bpotentially\b", r"\bpotential\b(?!\s+(?:for|to|of)\b)", r"\bconsistent\s+with\b", r"\bputative\b"],
    # v1.4: logical connectives change scope (A or B vs A and B); degree words carry evaluative strength
    "LOGIC": [r"\bor\b", r"\bnor\b", r"\beither\b", r"\bboth\b", r"\bif\s+and\s+only\s+if\b", r"\bonly\s+if\b", r"\bwhether\b"],
    "DEGREE": [r"\bvery\b", r"\bhighly\b", r"\bextremely\b", r"\bsubstantial(?:ly)?\b", r"\bconsiderabl[ey]\b", r"\bmarked(?:ly)?\b",
               r"\bstrongly\b", r"\blargely\b", r"\bgreatly\b", r"\bslightly\b", r"\bsomewhat\b", r"\bmodest(?:ly)?\b",
               r"\bmarginal(?:ly)?\b", r"\bdramatic(?:ally)?\b", r"\bparticularly\b", r"\bespecially\b", r"\bfar\b"],
    "SCOPE": [r"\bonly\b", r"\bsolely\b", r"\bexclusively\b", r"\bexcept\b", r"\bunless\b", r"\bamong\b",
              r"\bwithin\b", r"\bat\s+least\b", r"\bat\s+most\b", r"\bup\s+to\b", r"\bin\s+this\s+(?:cohort|study|sample|population|setting)\b",
              r"\bin\s+(?:the|our)\s+(?:validation|discovery|training|test|external|internal)\s+(?:cohort|set|data)\b", r"\brestricted\b"],
    "QUANT": [r"\ball\b", r"\bevery\b", r"\beach\b", r"\bsome\b", r"\bmost\b", r"\bany\b", r"\bfew\b",
              r"\bmajority\b", r"\bminority\b"],
    "COMP": [r"\bmore\b", r"\bless\b", r"\bhigher\b", r"\blower\b", r"\bgreater\b", r"\bfewer\b", r"\bbetter\b",
             r"\bworse\b", r"\boutperform\w*\b", r"\bexceed\w*\b", r"\bsuperior\b", r"\binferior\b"],
    "TIME": [r"\bbefore\b", r"\bafter\b", r"\bduring\b", r"\bbaseline\b", r"\bfollow-?up\b", r"\bprior\b",
             r"\bsubsequent(?:ly)?\b", r"\buntil\b"],
}
# identifiers with digits (OASIS-1, COVID-19, ResNet-50, p-tau217, GPT-4) are names, not numeric values (v1.3)
# v1.4: ordinals (1st, 30th) are numbers, not identifiers
IDENT = re.compile(r"(?<![\w-])(?!\d+(?:st|nd|rd|th)(?![\w-]))(?=[\w-]*\d)(?=[\w-]*[A-Za-z])[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*(?![\w-])")
NUM = re.compile(r"(?<![A-Za-z])\d+(?:[.,]\d+)*")
SPECIAL = ["%", "&", "#", "_", "^", "$", "{", "}", "\\"]


def strip_ph(t):
    return PH.sub(" X ", t)


def sentences(t):
    t = re.sub(r"\s+", " ", t).strip()
    # v1.4: no split after "et al.", "e.g.", "i.e.", "Fig.", "Eq." (author-year citations, references)
    return [x for x in re.split(r"(?<!et al\.)(?<!\be\.g\.)(?<!\bi\.e\.)(?<!Fig\.)(?<!Eq\.)(?<=[.!?])\s+(?=[A-Z\[(\\])", t) if x]


def whitelisted(text, a, b):
    for w in WHITELIST:
        for m in re.finditer(w, text, re.I if not w.startswith("(?<![a-z])") else 0):
            if m.start() <= a and b <= m.end():
                return w
    return None


def semicolons(text):
    out = []
    for sent in sentences(text):
        # semicolons inside parentheses or brackets are reporting format (e.g. "95% CI 1.1--1.9; P = 0.004")
        depth, keep = 0, []
        for ch in sent:
            if ch in "([":
                depth += 1
            elif ch in ")]":
                depth = max(0, depth - 1)
            keep.append(ch if not (ch == ";" and depth > 0) else "\x00")
        sent2 = "".join(keep)
        for _ in range(sent2.count("\x00")):
            out.append({"sentence": sent[:160], "type": "parenthetical"})
        sent = sent2.replace("\x00", ",")
        # v1.4: plain-text author-year citation separators ("Smith et al. (2024); Zhao et al. (2023)") are not clause semicolons
        pos = [i for i, ch in enumerate(sent) if ch == ";"]
        cites = [i for i in pos if CITE_SEMI_BEFORE.search(sent[:i]) and CITE_SEMI_AFTER.match(sent[i+1:])]
        for _ in cites:
            out.append({"sentence": sent[:160], "type": "citation"})
        if cites:
            sent = "".join("," if i in cites else ch for i, ch in enumerate(sent))
        n = sent.count(";")
        if not n:
            continue
        parts = sent.split(";")
        # v1.3: two or more semicolons in one sentence mark a series (parallel items, with or without internal commas)
        series = n >= 2 or (":" in parts[0] and any("," in p for p in parts))
        for _ in range(n):
            out.append({"sentence": sent[:160], "type": "series" if series else "clause"})
    return out


def scan(region_text, zone, phs=None):
    """Return list of hits {code, disposition, match}."""
    hits = []
    t = strip_ph(region_text)
    def add(code, disp, m):
        hits.append({"code": code, "disp": disp, "match": m})
    for m in re.finditer(r"\u2014|(?<!-)---(?!-)", t):
        add("H1-emdash", "MUST-FIX", t[max(0, m.start()-25):m.end()+25])
    # numeric ranges first, so the en-dash loop below can skip them (v1.2 fix 5)
    range_spans = []
    for m in RANGE.finditer(t):
        range_spans.append((m.start(2), m.end(2)))
        ctx = t[max(0, m.start()-20):m.end()+20]
        if STYLE["ranges"] == "to":
            add("H2-range-style", "MUST-FIX", ctx)   # explicit instruction: write "X to Y"
        elif STYLE["ranges"] == "endash" and m.group(2).strip() == "-":
            add("H2-range-style", "MUST-FIX", ctx)
        elif m.group(2).strip() == "-":
            add("H2-range-hyphen", "VENUE-STYLE", ctx)
    for m in re.finditer(r"\u2013|(?<!-)--(?!-)", t):
        if any(a <= m.start() < b for a, b in range_spans):
            continue
        if re.search(r"\d[A-Za-z]{0,3}$", t[max(0, m.start()-6):m.start()]) and re.match(r"\d", t[m.end():m.end()+1]):
            continue  # v1.4: ranges with unit suffixes ("14M--410M", "5kb--10kb") are ranges, not sentence dashes
        pre, post = t[max(0, m.start()-1):m.start()], t[m.end():m.end()+1]
        ctx = t[max(0, m.start()-25):m.end()+25]
        if pre.isdigit() and post.isdigit():
            continue  # digits inside citation brackets or identifiers: not prose ranges
        if re.match(r"[A-Za-z]", pre or " ") and re.match(r"[A-Za-z]", post or " "):
            add("H2-endash-compound", "MUST-FIX" if STYLE["dashes"] == "none" else "VENUE-STYLE", ctx)
        else:
            add("H2-endash-punct", "MUST-FIX", ctx)
    for m in re.finditer(r"(?<=\w) - (?=\w)", t):
        add("H3-spaced-hyphen", "MUST-FIX", t[max(0, m.start()-25):m.end()+25])
    for m in re.finditer(r"\.\.\.|\u2026", t):
        add("H4-ellipsis", "MUST-FIX", t[max(0, m.start()-25):m.end()+10])
    for k, v in (phs or {}).items():
        src = v["src"] if isinstance(v, dict) else v
        if src.strip() in ("\\textemdash", "\\textemdash{}"):
            add("H1-emdash", "MUST-FIX", src)
        if src.strip() in ("\\ldots", "\\dots", "\\textellipsis", "\\ldots{}", "\\dots{}"):
            add("H4-ellipsis", "MUST-FIX", src)
    for pat in H5:
        for m in re.finditer(pat, t, re.I):
            add("H5-construction", "MUST-FIX", m.group(0)[:80])
    for m in re.finditer(NOTONLY_J, t, re.I):
        add("J8-not-only", "JUDGE", m.group(0)[:80])   # context-dependent: keep a real contrast (v1.2 fix 4)
    for m in re.finditer(ROLE, t, re.I):
        add("H8-role-claim", "FIX-OR-FLAG", m.group(0))  # keep strength or keep and flag (v1.2 fix 1)
    for s in sentences(t):
        m = re.match(H6, s)
        if m:
            add("J9-opener", "JUDGE", s[:60])
    for pat in H7:
        for m in re.finditer(pat, t, re.I):
            add("H7-hedge-stack", "MUST-FIX", m.group(0))
    for pat in H8:
        for m in re.finditer(pat, t, re.I):
            add("H8-boilerplate", "MUST-FIX", m.group(0))
    for pat in CAT1:
        for m in re.finditer(pat, t, re.I):
            wl = whitelisted(t, m.start(), m.end())
            if wl:
                add("V-technical", "TECHNICAL-KEPT", t[max(0, m.start()-20):m.end()+20])
            else:
                add("V-cat1", "FIX", t[max(0, m.start()-25):m.end()+25])
    for pat in CAT1_STRENGTH:
        for m in re.finditer(pat, t, re.I):
            if whitelisted(t, m.start(), m.end()):
                add("V-technical", "TECHNICAL-KEPT", t[max(0, m.start()-20):m.end()+20])
            else:
                add("V-strength", "FIX-OR-FLAG", t[max(0, m.start()-25):m.end()+25])
    for pat in KOBAK:
        for m in re.finditer(pat, t, re.I):
            add("V-kobak", "REVIEW-K", t[max(0, m.start()-25):m.end()+25])
    for pat in REVIEW:
        for m in re.finditer(pat, t, re.I):
            if re.match(H6, t[m.start():]) and pat in (r"\badditionally\b", r"\bnotably\b"):
                continue  # already H6
            wl = whitelisted(t, m.start(), m.end())
            if wl:
                add("V-technical", "TECHNICAL-KEPT", t[max(0, m.start()-20):m.end()+20])
            else:
                note = next((n for p, n in CONTEXT_NOTES if any(x.start() <= m.start() and m.end() <= x.end()
                             for x in re.finditer(p, t, re.I))), None)
                ctx = t[max(0, m.start()-25):m.end()+25]
                add("V-review", "REVIEW", ctx + (f"  [context: {note}]" if note else ""))
    sc = semicolons(t)
    clause = [x for x in sc if x["type"] == "clause"]
    for x in sc:
        add("J1-semicolon-" + x["type"], "KEEP" if x["type"] in ("series", "parenthetical", "citation") else "JUDGE", x["sentence"])
    if len(clause) > 1:
        add("J1-semicolon-density", "FLAG-REVIEW", f"{len(clause)} clause-joining semicolons in one paragraph")
    if STYLE.get("voice") == "third":
        tq = re.sub(r"``.*?''|“.*?”|\"[^\"]*\"", " ", t)   # quoted material keeps its own voice
        for m in FIRST_PERSON.finditer(tq):
            add("H9-first-person", "MUST-FIX", tq[max(0, m.start()-30):m.end()+30])
        for m in re.finditer(r"\bthe authors\b(?!\s+of\b)", tq, re.I):
            add("H9-the-authors", "REVIEW", tq[max(0, m.start()-30):m.end()+30])
        opens = [s for s in sentences(tq) if THIS_WORK.match(s)]
        if len(opens) >= 2:
            add("H9-this-work-repetition", "FLAG-REVIEW", f"{len(opens)} sentences open with 'This work/paper/study' in one paragraph")
    if STYLE.get("after_clarity") == "yes":
        # v1.4: after an audited clarity pass, judgment rules are report-only; hard rules, Category 1 and compliance still apply
        for h in hits:
            if h["disp"] == "JUDGE":
                h["disp"] = "KEEP-POSTCLARITY"
            elif h["disp"] == "REVIEW" and h["code"] == "V-review":
                h["disp"] = "REPORT-POSTCLARITY"
    return hits


def lex_counts(text):
    t = strip_ph(text).lower().replace("\u2019", "'")
    c = Counter()
    for cat, pats in LEX.items():
        for p in pats:
            n = len(re.findall(p, t))
            if n:
                c[f"{cat}:{p}"] += n
    return c


def idents(text):
    return Counter(m.group(0) for m in IDENT.finditer(strip_ph(text)))


def nums(text):
    return Counter(NUM.findall(IDENT.sub(" ", strip_ph(text))))


def specials(text):
    t = PH.sub("", text)
    t = re.sub(r"\\[%&#_$]", "", t)
    return Counter(ch for ch in t if ch in SPECIAL)


def pretty(k):
    cat, p = k.split(":", 1)
    word = re.sub(r"\\b|\(\?:|\)|\\s\+|\\w\*|\?|\[|\]|\\", "", p)
    return f"{cat} '{word}'"


DASHLIKE = re.compile(r"\s*(?:—|(?<!-)---(?!-)|–|(?<![-\d])--(?![-\d])| - )\s*")


def dash_gaps(old, new):
    """A removed dash must leave punctuation or a restructured sentence, never two words run together (v1.3)."""
    out = []
    o, n = strip_ph(old), re.sub(r"\s+", " ", strip_ph(new))
    for m in DASHLIKE.finditer(o):
        b = re.findall(r"[\w'\-]+", o[max(0, m.start()-40):m.start()])[-2:]
        a = re.findall(r"[\w'\-]+", o[m.end():m.end()+40])[:2]
        if not a or not b:
            continue
        pat = r"\b" + r"\s+".join(map(re.escape, b)) + r"\s+" + r"\s+".join(map(re.escape, a)) + r"\b"
        if re.search(pat, n):
            out.append(f"dash removed with no replacement punctuation: '{' '.join(b)} {' '.join(a)}'")
    return out


def compare(reg, new):
    old = reg["text"]
    reasons, logged = [], []
    if PH.findall(old) != PH.findall(new):
        reasons.append(f"placeholder sequence changed: {PH.findall(old)} -> {PH.findall(new)}")
    if nums(old) != nums(new):
        reasons.append(f"numbers changed: {dict(nums(old) - nums(new))} removed, {dict(nums(new) - nums(old))} added")
    if idents(old) != idents(new):
        reasons.append(f"identifiers changed: {dict(idents(old) - idents(new))} removed, {dict(idents(new) - idents(old))} added")
    for msg in dash_gaps(old, new):
        reasons.append(msg)
    so, sn = specials(old), specials(new)
    if any(sn[k] > so[k] for k in sn):
        reasons.append(f"new LaTeX special characters introduced: {dict(sn - so)}")
    lo, ln = lex_counts(old), lex_counts(new)
    diff_minus, diff_plus = lo - ln, ln - lo
    allowed = Counter()
    # (1) hedge stacks resolved: one redundant hedge word may go per stacked sentence, >=1 must stay
    old_t, new_t = strip_ph(old), strip_ph(new)
    stack_sents = [s for s in sentences(old_t) if any(re.search(p, s, re.I) for p in H7)]
    still = sum(1 for s in sentences(new_t) if any(re.search(p, s, re.I) for p in H7))
    modal_left = sum(v for k, v in ln.items() if k.startswith("MODAL:"))
    if stack_sents and not still and modal_left >= len(stack_sents):
        budget = len(stack_sents)  # one redundant hedge per stacked sentence, in total
        for k, v in diff_minus.items():
            if k.startswith("MODAL:") and budget > 0:
                take = min(v, budget)
                allowed[k] += take
                budget -= take
        logged.append(f"hedge stack reduced in {len(stack_sents)} sentence(s)")
    # (2) rhetorical constructions removed: their 'not' and 'only' are not claims
    def ncon(text, pats):  # sentences containing a construction, so overlapping patterns count once
        return sum(1 for s in sentences(text) if any(re.search(p, s, re.I) for p in pats))
    NOTONLY = [NOTONLY_J, r"\bis not (?:just|only|merely)\b", r"\bit'?s not (?:just|only|merely)\b",
               r"\bisn'?t merely\b", r"\bnot merely\b"]
    removed_con = ncon(old_t, NOTONLY) - ncon(new_t, NOTONLY)
    if removed_con > 0:
        for k in list(diff_minus):
            if k.startswith("NEG:") and "not" in k and "cannot" not in k:
                allowed[k] += removed_con
            if k.startswith("SCOPE:") and "only" in k:
                allowed[k] += removed_con
        logged.append(f"rhetorical construction removed x{removed_con} (its 'not'/'only' allowed)")
    residual = diff_minus - allowed
    if residual or diff_plus:
        reasons.append("claim-polarity words changed: removed " +
                       str([f"{pretty(k)} x{v}" for k, v in residual.items()]) + ", added " +
                       str([f"{pretty(k)} x{v}" for k, v in diff_plus.items()]))
        logged = []
    after = scan(new, reg["zone"])
    return reasons, logged, after


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("regions")
    ap.add_argument("--edits")
    ap.add_argument("--source", help="original source, to scan excluded spans")
    ap.add_argument("--style", default="", help="explicit style instructions, e.g. dashes=none,ranges=to")
    ap.add_argument("-o", "--out", required=True)
    a = ap.parse_args()
    for kv in filter(None, a.style.split(",")):
        k, v = kv.split("=")
        STYLE[k.strip()] = v.strip()
    R = json.load(open(a.regions))
    edits = json.load(open(a.edits)) if a.edits else {}
    out = {"regions": [], "excluded_hits": []}
    tot_b, tot_a = Counter(), Counter()
    for reg in R["regions"]:
        if not reg.get("in_scope", True) and reg["id"] not in edits:
            continue
        before = scan(reg["text"], reg["zone"], reg.get("placeholders"))
        tot_b.update(h["code"] for h in before if h["disp"] in ("MUST-FIX", "FIX", "FIX-OR-FLAG"))
        rec = {"id": reg["id"], "zone": reg["zone"], "kind": reg["kind"], "before": before}
        if reg["id"] in edits and edits[reg["id"]] != reg["text"]:
            reasons, logged, after = compare(reg, edits[reg["id"]])
            rec.update({"edited": True, "status": "BLOCKED" if reasons else "PASS-STAGE1",
                        "reasons": reasons, "logged": logged, "after": after, "new_text": edits[reg["id"]]})
            tot_a.update(h["code"] for h in after if h["disp"] in ("MUST-FIX", "FIX", "FIX-OR-FLAG"))
        else:
            rec.update({"edited": False, "status": "UNCHANGED"})
            tot_a.update(h["code"] for h in before if h["disp"] in ("MUST-FIX", "FIX", "FIX-OR-FLAG"))
        out["regions"].append(rec)
    if a.source:
        src = open(a.source, encoding="utf-8").read()
        MATHENV = re.compile(r"environment (equation|align|gather|multline|eqnarray|split|math|displaymath|tikzpicture|tabular|lstlisting|verbatim|minted|algorithm|algorithmic)|display math")
        for e in R.get("excluded", []):
            if e["why"] == "preamble" or MATHENV.search(e["why"]):
                continue
            seg = list(src[e["start"]:e["end"]])
            for g in R["regions"]:  # mask editable regions nested inside (e.g. captions)
                if e["start"] <= g["start"] and g["end"] <= e["end"]:
                    for i in range(g["start"] - e["start"], g["end"] - e["start"]):
                        seg[i] = " "
            seg = "".join(seg)
            seg = re.sub(r"\\begin\{(?:tabular|array)\}.*?\\end\{(?:tabular|array)\}", " ", seg, flags=re.S)
            seg = re.sub(r"\$[^$]*\$", " ", seg)
            seg_nc = re.sub(r"(?<!\\)%.*", "", seg)
            for m in re.finditer(r"\u2014|(?<!-)---(?!-)", seg_nc):
                out["excluded_hits"].append({"why": e["why"], "code": "H1-emdash",
                                             "context": seg_nc[max(0, m.start()-30):m.end()+30].replace("\n", " ")})
    out["summary"] = {"mustfix_before": dict(tot_b), "mustfix_after_if_applied": dict(tot_a),
                      "edited": sum(1 for r in out["regions"] if r.get("edited")),
                      "blocked": sum(1 for r in out["regions"] if r.get("status") == "BLOCKED")}
    json.dump(out, open(a.out, "w"), indent=1, ensure_ascii=False)
    # console summary
    for r in out["regions"]:
        flag = [f"{h['code']}[{h['disp']}]" for h in (r.get("after") if r.get("edited") else r["before"])
                if h["disp"] not in ("KEEP",)]
        line = f"{r['id']:<28} {r['status']:<12} {', '.join(flag) or 'clean'}"
        print(line)
        for x in r.get("reasons", []):
            print("    BLOCK:", x)
        for x in r.get("logged", []):
            print("    logged:", x)
    for e in out["excluded_hits"]:
        print(f"EXCLUDED (not editable, fix by hand): {e['why']}: ...{e['context']}...")
    print("SUMMARY", json.dumps(out["summary"]))


if __name__ == "__main__":
    main()
