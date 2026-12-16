"""Inline the generated tables into main.tex, run static checks, and build the Overleaf zip.

    python paper/finalize.py        (run from the repository root)

Static checks only: there is no TeX installation on this machine, so the file is not compiled here.
"""
import os
import re
import zipfile
from collections import Counter

BS = chr(92)  # backslash, spelled out so shells cannot mangle it
PAPER = "paper"
MAIN = os.path.join(PAPER, "main.tex")


def main():
    s = open(MAIN, encoding="utf-8").read()

    # 1. inline tables so that main.tex is a single file
    pattern = re.compile(re.escape(BS + "input{") + "(tables/[a-z_]+" + re.escape(".tex") + ")" + re.escape("}"))
    s, n = pattern.subn(lambda m: open(os.path.join(PAPER, m.group(1)), encoding="utf-8").read().rstrip("\n"), s)
    # typeset minus signs in table cells (a bare hyphen before a number, after a space or "&")
    def fix_table(m):
        return re.sub(r"(?<=[ &])-(?=\d)", "$-$", m.group(0))
    tab = re.compile(re.escape(BS + "begin{tabular}") + ".*?" + re.escape(BS + "end{tabular}"), re.S)
    s = tab.sub(fix_table, s)
    with open(MAIN, "w", encoding="utf-8", newline="\n") as f:
        f.write(s)
    print("tables inlined:", n)

    # 2. static checks
    body = re.sub("(?<!" + re.escape(BS) + ")%.*", "", s)
    opens = body.count("{") - body.count(BS + "{")
    closes = body.count("}") - body.count(BS + "}")
    print("braces:", opens, closes, "balanced" if opens == closes else "NOT BALANCED")
    begins = Counter(re.findall(re.escape(BS) + r"begin\{([a-z*]+)\}", body))
    ends = Counter(re.findall(re.escape(BS) + r"end\{([a-z*]+)\}", body))
    print("environment mismatches:", {k: (begins[k], ends[k]) for k in set(begins) | set(ends) if begins[k] != ends[k]})
    cites = {k.strip() for c in re.findall(re.escape(BS) + r"cite\{([^}]*)\}", body) for k in c.split(",")}
    bibs = set(re.findall(re.escape(BS) + r"bibitem\{([^}]*)\}", body))
    print("cited but not in bibliography:", sorted(cites - bibs))
    print("in bibliography but not cited:", sorted(bibs - cites))
    labels = set(re.findall(re.escape(BS) + r"label\{([^}]*)\}", body))
    refs = set(re.findall(re.escape(BS) + r"(?:eq)?ref\{([^}]*)\}", body))
    print("references without a label:", sorted(refs - labels))
    print("labels never referenced:", sorted(labels - refs))
    figs = re.findall(re.escape(BS) + r"includegraphics(?:\[[^\]]*\])?\{([^}]*)\}", body)
    print("figures present:", {f: os.path.exists(os.path.join(PAPER, "figures", f + ".pdf")) for f in figs})
    dollars = len(re.findall("(?<!" + re.escape(BS) + r")\$", body))
    print("unescaped $ count:", dollars, "even" if dollars % 2 == 0 else "ODD")
    print("non-ASCII characters:", sorted({ch for ch in s if ord(ch) > 127}))
    print("lines:", s.count("\n"), "| TODO notes:", len(re.findall(re.escape(BS) + r"todo\{", body)) - 1)

    # 3. zip for Overleaf (New Project -> Upload Project)
    z = os.path.join(PAPER, "stability_paper_overleaf.zip")
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.write(MAIN, "main.tex")
        for name in sorted(set(figs)):          # only the figures main.tex includes
            zf.write(os.path.join(PAPER, "figures", name + ".pdf"), "figures/" + name + ".pdf")
    print(z, os.path.getsize(z) // 1024, "KB:", zipfile.ZipFile(z).namelist())


if __name__ == "__main__":
    main()
