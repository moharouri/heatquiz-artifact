"""Extract the subproblems (text and credit points) of the course exams 2014-2020.

Usage:
    python -I exams.py <exams_dir> <out_json>

Reads the English question sheets (Blank_EN.pdf) of every exam folder (e.g. 2016-F = spring 2016) and writes one
record per subproblem: exam, problem, subproblem letter, credit points and the subproblem text.
"""
import json
import os
import re
import sys

import fitz

EXAMS, OUT = sys.argv[1], sys.argv[2]
SUB = re.compile(r"(?m)^([a-h])\)\s")
CP = re.compile(r"\((\d+(?:[.,]5)?)\s*(?:cp|credit points?)\)", re.I)
PROB = re.compile(r"Problem\s*#\s*(\d)\s*\((?:subproblems?\s*([a-h])\s*(?:[-–—]\s*([a-h]))?,\s*)?(\d+)\s*credit points\)",
                  re.I)
NOISE = re.compile(r"(Institute of Heat and Mass Transfer.*|Exam .Heat and Mass Transfer I.*|page \d+.*|problem # \d, page \d+)")


def clean(text):
    lines = [ln.strip() for ln in text.splitlines()]
    return "\n".join(ln for ln in lines if ln and not NOISE.fullmatch(ln))


records = []
for exam in sorted(os.listdir(EXAMS)):
    folder = os.path.join(EXAMS, exam)
    if not re.fullmatch(r"\d{4}-[FH]", exam) or not os.path.isdir(folder):
        continue
    names = [f for f in os.listdir(folder) if f.lower() == "blank_en.pdf"]
    if not names:
        continue
    path = os.path.join(folder, names[0])
    doc = fitz.open(path)
    text = "\n".join(clean(p.get_text()) for p in doc)
    probs = list(PROB.finditer(text))
    for i, pm in enumerate(probs):
        block = text[pm.end(): probs[i + 1].start() if i + 1 < len(probs) else len(text)]
        subs = list(SUB.finditer(block))
        for j, sm in enumerate(subs):
            body = block[sm.end(): subs[j + 1].start() if j + 1 < len(subs) else len(block)]
            cps = CP.findall(body)
            records.append({"exam": exam, "problem": int(pm.group(1)), "problem_points": int(pm.group(4)),
                            "sub": sm.group(1), "points": float(cps[-1].replace(",", ".")) if cps else None,
                            "text": re.sub(r"\s+", " ", body)[:1200]})
json.dump(records, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
by_exam = {}
for r in records:
    by_exam.setdefault(r["exam"], []).append(r)
for e, rs in by_exam.items():
    pts = [r["points"] for r in rs]
    print(e, "subproblems", len(rs), "points", sum(p for p in pts if p), "missing points", sum(p is None for p in pts))
