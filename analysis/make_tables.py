"""LaTeX tables built from generated/results.json (misconceptions, survey items).

Usage:
    python -I make_tables.py <paper_dir>
"""
import json
import re
import os
import sys

PAPER = sys.argv[1]
R = json.load(open(os.path.join(PAPER, "generated", "results.json"), encoding="utf-8"))
TAB = os.path.join(PAPER, "tables")

# Possible readings of the dominant rejected answers (authored from the question texts). They interpret a pattern;
# the logs cannot show the reasoning behind it.
NOTES = {
    "ViewFactor_13": "If the cross-section is the right isosceles triangle that the key implies, $1/2=\\Phi_{31}$ "
                     "(reverse direction) and $1-1/\\sqrt{2}=\\Phi_{12}$: view factors of other surface pairs, i.e.\\ an "
                     "index or direction slip rather than a guess.",
    "ViewFactor_17": "Uniform split: the radiation is shared equally among the other three or four surfaces instead of "
                     "applying summation and reciprocity.",
    "ViewFactor_01": "Equal split ($1/2$) or the view factor to the other surface ($2/\\pi$) instead of its complement.",
    "ViewFactor_12": "As for view factor 13: $1/2$ and $1/\\sqrt{2}$ are view factors of other surface pairs of the "
                     "triangle ($\\Phi_{31}$, $\\Phi_{13}$); $1/\\sqrt{2}$ is also the complement of the correct value.",
    "ViewFactor_07": "Full exchange ($\\Phi=1$): all radiation leaving the surface is assumed to reach the other one.",
    "ViewFactor_29": "Brackets missing: typed as $1-4/3\\cdot\\pi$, which the linear input reads as "
                     "$1-\\tfrac{4}{3}\\pi$; an input-notation slip rather than a physics error.",
    "SurfaceBrightness_03": "Emission only: the reflected part of the ambient irradiation is missing.",
    "SurfaceBrightness_14": "View factor $\\Phi_{12}$ dropped: all radiation leaving surface~1 is assumed to reach "
                            "surface~2.",
    "SurfaceBrightness_15": "Self-irradiation of the concave surface ($\\rho_1\\Phi_{11}\\dot{Q}_1$) neglected; "
                            "$\\Phi_{21}$, which is one in this geometry, is written explicitly.",
    "Energy Balance - Radiation - Outer 03": "View factors dropped: all radiation leaving body~2 is assumed to reach body~1.",
    "Dimensionless numbers 12": "Subscript of the solid conductivity omitted. As written the group is ambiguous; with the "
                                "fluid conductivity it would be a Nusselt number.",
    "Unit 01 (2)": "Unit of the heat transfer coefficient given for the thermal conductivity.",
    "Unit 02 (2)": "Unit of the heat transfer coefficient given for the thermal diffusivity.",
    "Radiation - Kirchoff 03": "Kirchhoff's law restated ($\\varepsilon=\\alpha$) instead of using the known $\\rho$ "
                               "($\\varepsilon=1-\\rho$).",
    "LQ Convection L02.6": "Reynolds number in terms of $\\rho$ and $\\eta$, which are not among the given quantities.",
}


def show(latex):
    s = latex.replace("*", "\\cdot ").replace("\\epsilon", "\\varepsilon")
    s = re.sub(r"\^\{?1\}?(?![0-9])", "", s).replace("_{solid}", r"_\mathrm{solid}")
    return f"${s}$"


def short_code(code):
    return (code.replace("Energy Balance - Radiation - ", "Radiation energy balance, ")
            .replace("SurfaceBrightness_", "Surface brightness ").replace("ViewFactor_", "View factor ")
            .replace("Radiation - Kirchoff", "Kirchhoff").replace("LQ Convection", "Lecture quiz convection")
            .replace("_", "\\_"))


rows = []
missing = [e["code"] for e in R["kb_table"] if e["code"] not in NOTES]
if missing:
    raise SystemExit(f"write an interpretation for: {missing}")
for e in R["kb_table"]:                            # selected by a fixed rule in analyze.py
    code = e["code"]
    wrong = [(e["wrong"], e["share"])] + [(a, sh) for a, sh, _ in e["second"][:1] if sh >= 0.08]
    wrong_txt = "; ".join(f"{show(a)} ({100 * sh:.0f}\\,\\%)" for a, sh in wrong)
    same, n_years = e["years_top"]
    rows.append(f"{short_code(code)} & {show(e['solution'])} & {wrong_txt} & {e['n_sub']:,} & "
                f"{same}/{n_years} & {NOTES[code]} \\\\")
open(os.path.join(TAB, "tab_misconceptions.tex"), "w", encoding="utf-8").write("\n".join(rows) + "\n")

# survey items (teaching questionnaires only)
lines = []
for q in R["survey"]:
    # Q23 repeats the four Q22 items at the end of a path; only its two additional items are listed
    if q["questionnaire"] not in ("22", "23", "28", "31"):
        continue
    if q["questionnaire"] == "23" and q["title"] not in ("Confidence", "Exam expectations"):
        continue
    opts = sorted(q["options"], key=lambda o: -o[1])
    total = sum(n for _, n in q["options"])
    base = q["n"]
    clean = lambda o: o.strip().rstrip(".").replace("were are", "were").replace("%", r"\%")
    shown = "; ".join(f"{clean(o)} ({100 * n / base:.0f})" for o, n in opts[:4])
    text = q["question"].replace("$\\bf this$", "this").replace("%", "\\%")
    kind = "multi" if not q["single"] else "single"
    lines.append(f"{ {'22': 'R', '23': 'F', '28': 'H1', '31': 'H2'}[q['questionnaire']] } & {text} & {kind} & {base} & {shown}{'; \\dots' if len(opts) > 4 else ''} \\\\")
open(os.path.join(TAB, "tab_survey.tex"), "w", encoding="utf-8").write("\n".join(lines) + "\n")

# question bank of the analysed platform: one block of rows per classification
lb = R["legacy_bank"]
TOPIC = {"Conduction": "Conduction", "Heat Mass Transfer": "General heat \\& mass transfer", "Convection": "Convection",
         "Radiation Heat Transfer": "Radiation", "Mass Transfer": "Mass transfer", "Fundamentals": "Fundamentals"}
TYPE_NAME = {"Symbolic (keyboard)": "Keyboard (typed formula)", "Diagram sketch": "Profile sketch"}
blocks = [("By question type", [(TYPE_NAME.get(t, t), lb["by_type"].get(t, 0)) for t in
                                ("Multiple choice", "Symbolic (keyboard)", "Clickable image", "Energy balance",
                                 "Diagram sketch", "Free-body diagram", "p-v diagram")]),
          ("By difficulty label of the author", [(lvl, lb["by_level"].get(lvl, 0)) for lvl in ("Easy", "Medium", "Hard")]),
          ("By topic", [(TOPIC.get(t, t), n) for t, n in sorted(lb["by_topic"].items(), key=lambda kv: -kv[1])])]
height = max(len(b_) for _, b_ in blocks)
rows = [" & & ".join(f"\\multicolumn{{2}}{{@{{}}l}}{{\\emph{{{title}}}}}" for title, _ in blocks) + " \\\\"]
for i in range(height):
    cells = [f"{b_[i][0]} & {b_[i][1]:,}" if i < len(b_) else " & " for _, b_ in blocks]
    rows.append(" & & ".join(cells) + " \\\\")
open(os.path.join(TAB, "tab_corpus.tex"), "w", encoding="utf-8").write("\n".join(rows) + "\n")

# reader-friendly type names in the tables written by analyze.py
for name in ("tab_types.tex", "tab_hardest.tex"):
    path = os.path.join(TAB, name)
    text = open(path, encoding="utf-8").read().replace("Symbolic (keyboard)", "Keyboard").replace("Symbolic", "Keyboard")
    text = re.sub(r"& -(\d)", r"& $-$\1", text)          # proper minus signs
    open(path, "w", encoding="utf-8").write(text)

# a few values quoted in the text that are derived from the item tables
bt = R["by_type"]
D = {}
for t, name in (("Multiple choice", "MC"), ("Symbolic (keyboard)", "KB"), ("Clickable image", "CI")):
    D[f"medRir{name}"] = f"{bt[t]['r_ir_median']:.2f}"
    D[f"medEventual{name}"] = f"{100 * bt[t]['p_ever_median']:.0f}\\,\\%"
    D[f"attPerPair{name}"] = f"{bt[t]['attempts_per_pair']:.2f}"
ev = [bt[t]["p_ever_median"] for t in ("Multiple choice", "Symbolic (keyboard)", "Clickable image")]
D["medEventualMin"] = f"{100 * min(ev):.0f}"
D["medEventualMax"] = f"{100 * max(ev):.0f}\\,\\%"
hard = sorted([i for i in R["items"] if i["n_first"] >= 300], key=lambda i: i["p_first"])[:12]
D["nHardestBelowFive"] = str(sum(i["p_first"] < 0.05 for i in hard))
D["nHardestEventualBelowHalf"] = str(sum(i["p_ever"] < 0.5 for i in hard))
with open(os.path.join(PAPER, "generated", "derived.tex"), "w", encoding="utf-8") as fh:
    fh.write("% Generated by analysis/make_tables.py from generated/results.json -- do not edit.\n")
    for k, v in sorted(D.items()):
        fh.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
print("tables written")
