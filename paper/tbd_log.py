#!/usr/bin/env python3
"""Regenerate paper/TBD_LOG.md from the TBD macros in paper/main.tex, keeping each item's Status and Notes.

    python paper/tbd_log.py

Edit Status (open / in progress / done / dropped) and Notes in the log; a rerun keeps them (matched by ID).
An item whose text changed or that was filled in main.tex moves to "No longer in main.tex" with its last status.
"""
import hashlib
import re
from collections import Counter
from datetime import date
from pathlib import Path

HERE = Path(__file__).resolve().parent
TEX, LOG = HERE / "main.tex", HERE / "TBD_LOG.md"
CATS = ["experiments", "statistics", "figures", "front matter", "literature", "data release"]
RULES = [("literature", r"cite|literature|bibliography"), ("statistics", r"statistic|paired|multiple-comparison"),
         ("data release", r"repository|licen[cs]e|release decision|data and code|released"),
         ("front matter", r"author|affiliation|ethics|consent|funding|conflict|credit|highlight|graphical|acknowledg|"
                          r"recruitment|vicon system|camera count|task description|conclusion"),
         ("figures", r"fig\.|figure")]


def category(text):
    """Category of a named TBD (first matching rule, else experiments)."""
    return next((c for c, r in RULES if re.search(r, text.lower())), "experiments")


def clean(text):
    """Readable one-line form of a LaTeX fragment."""
    text = re.sub(r"~?\\(?:ref|citet|citep)\{([^}]*)\}", r" [\1]", text)
    text = re.sub(r"\\(?:texttt|emph|textbf)\{([^}]*)\}", r"\1", text).replace("\\%", "%").replace("\\,", " ").replace("\\_", "_")
    return " ".join(text.replace("~", " ").split()).replace(" | ", " / ").replace("|", "/")


def parse(tex):
    """(named items, {table label: empty-cell count}) from main.tex, comments removed."""
    tex = "\n".join(re.sub(r"(?<!\\)%.*$", "", line) for line in tex.splitlines())
    heads = [(m.start(), m.group(2)) for m in re.finditer(r"\\(sub)?section\*?\{([^}]*)\}", tex)]
    tables = [(m.start(), m.end(), (re.search(r"\\label\{(tab:[^}]*)\}", m.group(0)) or [None, None])[1])
              for m in re.finditer(r"\\begin\{(table\*?)\}.*?\\end\{\1\}", tex, re.S)]
    named, cells, dup = [], Counter(), Counter()
    for m in re.finditer(r"\\tbd\{", tex):
        i, depth = m.end(), 1
        while depth:
            depth += (tex[i] == "{") - (tex[i] == "}")
            i += 1
        text = tex[m.end():i - 1]
        table = next((t for a, b, t in tables if a < m.start() < b), None)
        if not text.strip():
            cells[table or "(checklist)"] += 1
            continue
        where = next((h for p, h in reversed(heads) if p < m.start()), "front matter")
        refs = sorted(set(re.findall(r"\\ref\{([^}]*)\}", text)) | ({table} if table else set()))
        text, where = clean(text), clean(where)
        h = hashlib.sha1((where + text).encode()).hexdigest()[:6]
        dup[h] += 1                                      # same text in the same section: -2, -3, ...
        named.append(dict(id=f"T-{h}" + (f"-{dup[h]}" if dup[h] > 1 else ""), cat=category(text), where=where,
                          text=text, fills=", ".join(refs), line=tex.count("\n", 0, m.start()) + 1))
    return named, cells


def old_rows(log):
    """{id: (status, notes, whole row)} from the previous log."""
    rows = {}
    for line in log.splitlines():
        cells = line.strip().strip("|").split(" | ")
        if len(cells) >= 5 and re.fullmatch(r"\s*[TC]-\S+\s*", cells[0]):
            rows[cells[0].strip()] = (cells[1].strip(), cells[-1].strip(), line)
    return rows


def main():
    named, cells = parse(TEX.read_text(encoding="utf-8"))
    old = old_rows(LOG.read_text(encoding="utf-8")) if LOG.exists() else {}
    status = lambda i: old.get(i, ("open", ""))[:2]
    seen = {n["id"] for n in named} | {"C-" + t for t in cells}
    out = [f"# TBD log for `paper/main.tex`\n",
           f"Generated {date.today()} by `paper/tbd_log.py`: {len(named) + sum(cells.values())} TBD macros = {len(named)} named + "
           f"{sum(cells.values())} empty table cells. Edit **Status** (open / in progress / done / dropped) and **Notes** here; "
           "rerun the script after editing `main.tex` and both are kept (matched by ID). Line numbers are of `main.tex` at generation time.\n"]
    stat = Counter(status(n["id"])[0] for n in named) + Counter(status("C-" + t)[0] for t in cells)
    out.append("**Status:** " + ", ".join(f"{k} {v}" for k, v in sorted(stat.items())) + " (empty-cell groups count once)\n")
    out.append("| Category | Items |\n|---|---|\n" + "\n".join(f"| {c} | {sum(n['cat'] == c for n in named)} |" for c in CATS) + "\n")
    head = "| ID | Status | Where | What is missing | Fills | Line | Notes |\n|---|---|---|---|---|---|---|"
    for c in CATS:
        out.append(f"## {c.capitalize()}\n\n{head}")
        out += [f"| {n['id']} | {status(n['id'])[0]} | {n['where']} | {n['text']} | {n['fills']} | {n['line']} | {status(n['id'])[1]} |"
                for n in named if n["cat"] == c]
        out.append("")
    out.append("## Empty table cells\n\nEach cell is a value still to be measured; the table's caption carries the named item that says how.\n")
    out.append("| ID | Status | Table | Empty cells | Notes |\n|---|---|---|---|---|")
    out += [f"| C-{t} | {status('C-' + t)[0]} | {t} | {k} | {status('C-' + t)[1]} |" for t, k in cells.most_common()]
    gone = [r for i, r in old.items() if i not in seen]
    if gone:
        out.append("\n## No longer in main.tex\n\nFilled, reworded or removed since the last run; check before deleting.\n")
        out += [r[2] for r in gone]
    LOG.write_text("\n".join(out) + "\n", encoding="utf-8")
    print(f"wrote {LOG}: {len(named)} named items, {sum(cells.values())} empty cells in {len(cells)} tables, {len(gone)} no longer present")


if __name__ == "__main__":
    main()
