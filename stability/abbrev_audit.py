"""Audit of abbreviations in paper/main.tex (reviewer comment 3). Read-only: writes a report only.

    python -m stability.abbrev_audit

For every abbreviation-like token in the text (abstract to conclusion, math removed) it reports the
first use, where it is defined as "(ABBR)" if anywhere, and whether the definition comes first.
Output: paper_pending/abbreviation_audit.md. It cannot tell a proper name (KuaiRec, Gini) from an
abbreviation, so the report lists candidates for the authors to judge.
"""
import re

SRC = "paper/main.tex"
OUT = "paper_pending/abbreviation_audit.md"

# Tokens that are not abbreviations of a phrase, or are standard enough that the authors decide.
PROPER = {"KuaiRec", "NeuMF", "Adam", "Gini", "Nash", "Holm", "Wilcoxon", "Pareto", "Oracle", "FairRec"}


def strip_latex(text):
    keep_nl = lambda m: " " + "\n" * m.group(0).count("\n")
    text = re.sub(r"(?<!\\)%.*", "", text)                                   # comments
    text = text.split(r"\begin{thebibliography}")[0]
    text = re.sub(r"\\begin\{(equation|align|eqnarray)\*?\}.*?\\end\{\1\*?\}", keep_nl, text, flags=re.S)
    text = re.sub(r"\$\$.*?\$\$", keep_nl, text, flags=re.S)
    text = re.sub(r"\$[^$]*\$", keep_nl, text)                               # inline math
    text = re.sub(r"\\(cite|ref|eqref|label|input|includegraphics|graphicspath)(\[[^\]]*\])?\{[^}]*\}", " ", text)
    text = re.sub(r"\\[a-zA-Z]+\*?", " ", text)                              # command names
    return text.replace("{", " ").replace("}", " ").replace("~", " ")


def main():
    raw = open(SRC, encoding="utf-8").read()
    start = raw.index(r"\begin{abstract}")
    offset = raw[:start].count("\n")
    text = strip_latex(raw[start:])
    cand = re.compile(r"\b(?:(?:[A-Z]-)?[A-Z]{2,}[A-Za-z0-9]*(?:[-/][A-Za-z0-9]+)*|[A-Z][a-z]+[A-Z][A-Za-z0-9]*(?:-[A-Za-z0-9]+)*)\b")
    lines = text.split("\n")
    first, count = {}, {}
    for i, ln in enumerate(lines):
        for m in cand.finditer(ln):
            tok = m.group(0)
            if tok.isupper() and len(tok) <= 2 and tok not in ("RQ",):
                continue
            if re.fullmatch(r"[IVX]+", tok):                # roman numeral of an algorithm name
                continue
            first.setdefault(tok, (i, m.start()))
            count[tok] = count.get(tok, 0) + 1
    # definitions "phrase (ABBR)": the words before the parenthesis must spell the abbreviation
    def spells(abbr, before):
        """True if the words before "(abbr)" spell it: every hyphen/slash part of the abbreviation is
        either a word of the preceding text (NSGA-II: "... algorithm II") or its letters are the
        initials, in order, of the preceding words (MOEA: "multi-objective evolutionary algorithms")."""
        abbr = re.sub(r"(?<=[A-Z])s$", "", abbr)                              # plural: MOEAs
        tokens = [w for w in re.split(r"[^A-Za-z0-9]+", before) if w]
        lower = [t.lower() for t in tokens]
        for part in [p for p in re.split(r"[-/]", abbr) if p]:
            if part.lower() in lower[-8:]:
                continue
            letters = re.sub(r"[^A-Za-z]", "", part)
            if re.search(r"[a-z]", letters) and re.search(r"[A-Z]", letters):   # CPFair -> C, P, F
                letters = re.sub(r"[^A-Z]", "", letters)
            letters = letters.lower()
            if len(letters) == 1:                                           # MOEA/D: "... decomposition"
                if any(t.startswith(letters) for t in lower[-8:]):
                    continue
                return False
            window = lower[-(len(letters) + 6):]
            it = iter(window)
            # each letter must be the initial of a later word; X may stand for "crossover" (SBX)
            if len(letters) < 2 or not all(any(w.startswith(ch) or (ch == "x" and w.startswith("cross")) for w in it)
                                           for ch in letters):
                return False
        return True

    defs = {}
    flat = "\n".join(lines)
    starts = [0]
    for ln in lines:
        starts.append(starts[-1] + len(ln) + 1)

    def where(pos):
        li = max(k for k, st in enumerate(starts) if st <= pos)
        return (li, pos - starts[li])

    for m in re.finditer(r"\(([A-Za-z0-9/\-]+)(?:@[0-9]+)?s?(?=[),;])", flat):          # phrase (ABBR) / (ABBR, ...
        abbr = m.group(1)
        if abbr not in defs and spells(abbr, flat[max(0, m.start() - 160):m.start()]):
            defs[abbr] = where(m.start())
    for tok in list(first):                                                         # ABBR (the full phrase)
        for m in re.finditer(re.escape(tok) + r"\s*\(([^()]{3,90})\)", flat):
            if tok not in defs and spells(tok, m.group(1) + " "):
                defs[tok] = where(m.start())
    for tok in list(first):
        if re.fullmatch(r"RQ[0-9]+", tok):                                           # "research questions RQ1--RQ4"
            k = flat.find("research question")
            if k != -1:
                defs.setdefault(tok, where(k))
        if tok + "s" in defs and tok not in defs:                                    # MOEA after MOEAs
            defs[tok] = defs[tok + "s"]

    rows = []
    for tok, (i, c) in sorted(first.items(), key=lambda kv: kv[1]):
        d = defs.get(tok)
        if tok in PROPER:
            status = "name (authors decide)"
        elif d is None:
            status = "NEVER DEFINED"
        elif (d[0], d[1]) <= (i, c + len(tok) + 2):
            status = "ok"
        else:
            status = f"defined late (line {d[0] + 1 + offset})"
        rows.append((tok, i + 1 + offset, count[tok], status))

    bad = [r for r in rows if r[3] not in ("ok", "name (authors decide)")]
    md = ["# Abbreviation audit of paper/main.tex (reviewer comment 3)", "",
          "Generated by `python -m stability.abbrev_audit`; read-only. Lines refer to `paper/main.tex` "
          "at the time of the audit. Candidates that are names rather than abbreviations are marked.", "",
          f"**{len(bad)} abbreviations are not defined at first use** (of {len(rows)} candidates).", "",
          "| Abbreviation | First use (line) | Uses | Status |", "|---|---|---|---|"]
    md += [f"| {t} | {ln} | {n} | {s} |" for t, ln, n, s in rows]
    md += ["", "Notes for the authors:",
           "- The abstract counts as a first use: define each abbreviation there and again in the body if the journal requires it.",
           "- NSGA-II, NSGA-III, MOEA/D and similar names are abbreviations of algorithm names. Spell them out once, e.g. "
           "*non-dominated sorting genetic algorithm II (NSGA-II)*. Check the exact expansion in the cited paper.",
           "- The audit ignores symbols in math and anything after the bibliography starts."]
    with open(OUT, "w", encoding="utf-8") as fh:
        fh.write("\n".join(md) + "\n")
    print(f"{len(rows)} candidates, {len(bad)} not defined at first use -> {OUT}")


if __name__ == "__main__":
    main()
