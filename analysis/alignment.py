"""Exam alignment: competence profile of the course exams 2014-2020 versus the practice bank.

Usage:
    python -I alignment.py <exam_subproblems.json> <data_dir> <paper_dir>

The exam subproblems (extracted by exams.py) are coded by the competence that the requested answer demands:
    S  sketch a qualitative profile or curve (temperature, concentration, heat flux, spectral distribution)
    B  formulate a balance, a differential equation or boundary/initial conditions
    R  radiation exchange equations (surface brightness, radiative balances) and radiative properties
    V  determine view factors
    D  dimensionless numbers, heat/mass transfer correlations, heat transfer coefficients, validity criteria
    C  compute or solve: closed-form solutions, numerical results, resistances, times
    O  other (qualitative justification)
Items of the v2 bank are coded with explicit rules on their code family (see BANK_RULES). The coding of the exams is
written to exam_coding.csv (no exam text).
"""
import collections
import csv
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hqdata import load_attempts, table  # noqa: E402

SRC, DATA, PAPER = sys.argv[1:4]
HERE = os.path.dirname(os.path.abspath(__file__))
CATS = ["S", "B", "R", "V", "D", "C", "O"]
NAMES = {"S": "Sketch a profile or curve", "B": "Formulate balance / differential equation / conditions",
         "R": "Radiation exchange equations and properties", "V": "View factors",
         "D": "Dimensionless numbers and correlations", "C": "Compute or solve",
         "O": "Concepts, units, justification"}

# primary competence per subproblem (index in exam_subproblems.json) -- coded by reading each subproblem
CODES = """
S R B D V R S S C C
C C B C S S R D C B
C C S C D C S V R R
R V R C C D B C S C
D B C S D B C S S R
C C B C S D D C O V
R V C R C S C D D S
V R R C C B C C C C
S S D C C V R S B C
B S D S C D D V R R
R B S S V S B R D S
C C C C S C D B C S
C C C S D C C B S V
R R R C B C D S D C
B R C C C S V R R S
S B C C R C B S C S
C C B B S S B B S C
C R B S D S D V R S
S C C S B R S S C B
D S S B C D B S S S
B C D D C B R V R C
C S S
""".split()   # ten subproblems per line, indices 0-212 in the order of exam_subproblems.json
assert len(CODES) == 213, len(CODES)
POINT_FIX = {90: 4, 91: 4, 92: 6, 103: 2, 110: 2, 169: 3, 171: 4}      # sub-items with their own point labels
PROBLEM_FIX = {88: 4, 89: 4}                                          # 2016-H problem 4 merged into problem 3
SPECTRAL = {87, 149, 179, 180, 186}                                   # sketches of spectral distributions

subs = json.load(open(SRC, encoding="utf-8"))
rows = []
for i, (r, c) in enumerate(zip(subs, CODES)):
    rows.append({"exam": r["exam"], "problem": PROBLEM_FIX.get(i, r["problem"]), "sub": r["sub"],
                 "points": float(POINT_FIX.get(i, r["points"])), "category": c, "spectral_sketch": int(i in SPECTRAL)})
with open(os.path.join(HERE, "exam_coding.csv"), "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)

exams = sorted({r["exam"] for r in rows})
tot = sum(r["points"] for r in rows)
exam_share = {c: sum(r["points"] for r in rows if r["category"] == c) / tot for c in CATS}
per_exam = {c: [] for c in CATS}
for e in exams:
    er = [r for r in rows if r["exam"] == e]
    et = sum(r["points"] for r in er)
    for c in CATS:
        per_exam[c].append(sum(r["points"] for r in er if r["category"] == c) / et)
spectral_share = sum(r["points"] for r in rows if r["spectral_sketch"]) / sum(r["points"] for r in rows if r["category"] == "S")

# ------------------------------------------------------------------ practice bank (v2 heat-transfer pool)
BANK_RULES = [   # first match wins; applied to the lower-case item code
    (r"test|^q_|^aa_|^bb_|zoom|^q$", "X"),
    (r"view ?factor|rad\. - view", "V"),
    (r"surfacebrightness|energy balance - radiation|rad\. - energy balance|kirchoff|radiation", "R"),
    (r"temperature profile|concentration profile|axial heat flux|axial mass flux|heat loss|temperature function", "S"),
    (r"dimensionless|correlation|analogy|biot|nusse|reyno|grash|convective mass transfer|forced|natural|sh_", "D"),
    (r"energy balance|control volume|boundary condition|b\.c\.", "B"),
    (r"^lq |^unit|^mtunit|fundamentals", "O"),
    (r"fin|resistance|unsteady|multi-layer|beer coasters|geometry|variableproperties|exam prep\. mass|resistor", "C"),
]


def bank_category(code, disc):
    c = code.lower().strip()
    for pat, cat in BANK_RULES:
        if re.search(pat, c):
            return cat
    if disc in ("SimpleClickableQuestion", "DiagramQuestion"):
        return "S"
    if disc in ("EnergyBalanceQuestionUpdated", "FreebodyDiagramQuestion"):
        return "B"
    return "O"


qb = {int(r["Id"]): r for r in table(DATA, "legacy_QuestionBase")}
A = load_attempts(DATA)
staff = {r["PlayerKey"] for r in table(DATA, "legacy_UserLinkedPlayerKeys") if r["PlayerKey"]}
staff_codes = np.array([i for i, p in enumerate(A["player_names"]) if p in staff], dtype=int)
ht = (A["dp"] == 2) & (A["player"] >= 0) & ~np.isin(A["player"], staff_codes)
qid, cnt = np.unique(A["qid"][ht], return_counts=True)
bank_items = collections.Counter()
bank_attempts = collections.Counter()
family_map = collections.defaultdict(collections.Counter)
for q, n in zip(qid, cnt):
    r = qb.get(int(q))
    if not r or r["DataPoolId"] != "2":      # only items of the heat-transfer bank
        continue
    cat = bank_category(r["Code"], r["Discriminator"])
    fam = re.sub(r"[\s_\-]*\(?\d+(\.\d+)*\)?[a-z]?(\s*\(\d\))?\s*$", "", r["Code"].strip())
    family_map[(fam[:45], r["Discriminator"][:16])][cat] += 1
    if cat == "X":
        continue
    bank_items[cat] += 1
    bank_attempts[cat] += int(n)
ti, ta = sum(bank_items.values()), sum(bank_attempts.values())

lines = []
for c in CATS:
    pe = np.array(per_exam[c]) * 100
    lines.append(f"{NAMES[c]} & {100 * exam_share[c]:.0f} ({pe.min():.0f}--{pe.max():.0f}) & {bank_items[c]} & "
                 f"{100 * bank_items[c] / ti:.0f} & {100 * bank_attempts[c] / ta:.0f} \\\\")
os.makedirs(os.path.join(PAPER, "tables"), exist_ok=True)
open(os.path.join(PAPER, "tables", "tab_alignment.tex"), "w", encoding="utf-8").write("\n".join(lines) + "\n")

covered = [c for c in CATS if c not in ("C", "O")]
N = {
    "alNExams": str(len(exams)), "alNSub": str(len(rows)), "alFirstYear": exams[0][:4], "alLastYear": exams[-1][:4],
    "alPctSketch": f"{100 * exam_share['S']:.0f}\\,\\%", "alPctBalance": f"{100 * exam_share['B']:.0f}\\,\\%",
    "alPctRadiation": f"{100 * exam_share['R']:.0f}\\,\\%", "alPctViewFactor": f"{100 * exam_share['V']:.0f}\\,\\%",
    "alPctDimless": f"{100 * exam_share['D']:.0f}\\,\\%", "alPctCompute": f"{100 * exam_share['C']:.0f}\\,\\%",
    "alPctCovered": f"{100 * sum(exam_share[c] for c in covered):.0f}\\,\\%",
    "alPctSpectral": f"{100 * spectral_share:.0f}\\,\\%",
    "alNBankItems": f"{ti:,}",
    "alNTestItems": f"{sum(v['X'] for v in family_map.values()):,}",
}
for c, name in (("S", "Sketch"), ("B", "Balance"), ("R", "Radiation"), ("V", "ViewFactor"), ("D", "Dimless"),
                ("C", "Compute"), ("O", "Other")):
    N[f"alPctAttempts{name}"] = f"{100 * bank_attempts[c] / ta:.0f}\\,\\%"
    N[f"alPctItems{name}"] = f"{100 * bank_items[c] / ti:.0f}\\,\\%"
N["alPctOther"] = f"{100 * exam_share['O']:.0f}\\,\\%"
with open(os.path.join(PAPER, "generated", "alignment.tex"), "w", encoding="utf-8") as fh:
    fh.write("% Generated by analysis/alignment.py -- do not edit.\n")
    for k, v in sorted(N.items()):
        fh.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
json.dump({"exam_share": exam_share, "per_exam": per_exam, "bank_items": bank_items, "bank_attempts": bank_attempts,
           "families": {f"{k[0]} | {k[1]}": dict(v) for k, v in family_map.items()}},
          open(os.path.join(PAPER, "generated", "alignment.json"), "w", encoding="utf-8"), indent=1, default=dict)
for k, v in sorted(N.items()):
    print(f"{k:24s} {v}")
print(open(os.path.join(PAPER, "tables", "tab_alignment.tex"), encoding="utf-8").read())
