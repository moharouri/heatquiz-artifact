"""Known-truth validation of the substitution classifier (symbolic.py) and test set for the v3 grader.

Usage:
    python -I validate_classifier.py <data_dir> <paper_dir>

Starts from the accepted solutions of the keyboard items (in <data_dir>/kb_distinct.json, written by analyze.py) and
generates (a) equivalent rewrites (term order, factor order, swapped equation sides, numeric scaling, exact decimals)
and (b) perturbations with a known error pattern (dropped term, flipped sign, duplicated term, changed exponent,
changed subscript, substituted symbol, dropped view factor or emissivity, swapped rho/tau, complement, rounded
decimal, simple fraction, other number). The classifier is run on every perturbation and compared with the pattern
that produced it (per-category precision and recall). All cases are written to <data_dir>/synthetic_cases.json for
grader_validation.mjs. A stratified sample of real substantive answers is written for human annotation.
Outputs: <paper_dir>/generated/classifier.{json,tex}, <paper_dir>/analysis/validation/annotation_sample.csv
"""
import collections
import csv
import json
import os
import random
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import symbolic as SYM  # noqa: E402

DATA, PAPER = sys.argv[1:3]
rnd = random.Random(2026)
KB_PRIORITY = ["Equivalent to an accepted answer", "Missing term(s)", "Sign error", "View factor error",
               "Black-body assumption (emissivity omitted)", "Reflectance and transmittance confused",
               "Extra term(s)", "Complement error (1 - F)", "Decimal approximation", "Simple-fraction guess",
               "Other numeric value"]


def classify(raw, sols):
    """The pipeline of analyze.py: algebraic categories with priority, else structural fallback."""
    cats = [SYM.algebraic_category(raw, s) for s in sols]
    cat = next((x for x in KB_PRIORITY if x in cats), None)
    if cat is not None:
        return cat
    und = all(SYM.equivalent(raw, s) is None for s in sols)
    sc = SYM.structural_category(raw, SYM.closest(raw, sols))
    if sc in ("Index (subscript) confusion", "Exponent or power", "One quantity substituted"):
        return sc
    return "Outside parser grammar" if und else "Other"


def rebuild(terms):
    out = ""
    for i, (sg, tx) in enumerate(terms):
        out += ("-" if sg < 0 else ("" if i == 0 else "+")) + tx
    return out or "0"


def sides(s):
    return s.split("=") if s.count("=") == 1 else [s]


def join_sides(parts):
    return "=".join(parts)


def top_factors(term):
    """Factors of a term split at top-level '*' (None if the term contains a top-level '/')."""
    out, depth, cur = [], 0, ""
    for ch in term:
        if ch in "({":
            depth += 1
        elif ch in ")}":
            depth -= 1
        if depth == 0 and ch == "/":
            return None
        if depth == 0 and ch == "*":
            out.append(cur)
            cur = ""
        else:
            cur += ch
    out.append(cur)
    return out


def fmt_num(v):
    return f"{v:.3f}".rstrip("0").rstrip(".")


def equivalents(s):
    out = []
    parts = sides(s)
    for si, side in enumerate(parts):
        terms = SYM.split_terms(side)
        if len(terms) >= 2:
            p = list(parts)
            p[si] = rebuild(terms[::-1])
            out.append(("term order", join_sides(p)))
            break
    for si, side in enumerate(parts):
        terms = SYM.split_terms(side)
        for ti, (sg, tx) in enumerate(terms):
            f = top_factors(tx)
            if f and len(f) >= 2 and all(f):
                t2 = list(terms)
                t2[ti] = (sg, "*".join(f[::-1]))
                p = list(parts)
                p[si] = rebuild(t2)
                out.append(("factor order", join_sides(p)))
                break
        else:
            continue
        break
    if len(parts) == 2:
        out.append(("sides swapped", f"{parts[1]}={parts[0]}"))
        out.append(("numeric scaling", f"2*({parts[0]})=2*({parts[1]})"))
        syms = re.findall(r"\\(?:sigma|lambda|alpha)|[A-Z]_\{?\w+\}?", s)
        if syms:
            out.append(("symbol scaling", f"{syms[0]}*({parts[0]})={syms[0]}*({parts[1]})"))
    v = SYM.constant_value(s)
    if v is not None:
        for den in (2, 4, 5, 8, 10, 20):
            if abs(v * den - round(v * den)) < 1e-12 and fmt_num(v) != s:
                out.append(("exact decimal", fmt_num(v)))
                break
    return out


def perturbations(s):
    out = []
    v = SYM.constant_value(s)
    if v is not None:
        out.append(("Complement error (1 - F)", f"1-({s})" if re.search(r"[+\-]", s) else f"1-{s}"))
        if abs(v) > 1e-9:
            approx = float(f"{v:.2g}")
            if 1e-9 < abs(approx - v) / abs(v) < 0.02:
                out.append(("Decimal approximation", fmt_num(approx) if abs(approx) >= 0.001 else f"{approx:g}"))
        guess = "1/2" if abs(v - 0.5) > 1e-9 else "1/3"
        out.append(("Simple-fraction guess", guess))
        other = v * 1.37 + 0.011
        if all(abs(other - x) > 1e-6 for x in SYM.SIMPLE) and abs(other - (1 - v)) > 1e-6:
            out.append(("Other numeric value", fmt_num(other)))
        return out
    parts = sides(s)
    order = sorted(range(len(parts)), key=lambda i: -len(SYM.split_terms(parts[i])))
    si = order[0]
    terms = SYM.split_terms(parts[si])
    positions = list(range(len(terms)))
    rnd.shuffle(positions)
    for i in positions[:3]:                           # up to three different terms per pattern
        if len(terms) >= 2:
            p = list(parts)
            p[si] = rebuild(terms[:i] + terms[i + 1:])
            out.append(("Missing term(s)", join_sides(p)))
            p = list(parts)
            t2 = list(terms)
            t2[i] = (-t2[i][0], t2[i][1])
            p[si] = rebuild(t2)
            out.append(("Sign error", join_sides(p)))
        p = list(parts)
        p[si] = rebuild(terms + [terms[i]])
        out.append(("Extra term(s)", join_sides(p)))
    for m in list(re.finditer(r"\^\{?(\d+)\}?", s))[:2]:
        n = int(m.group(1))
        out.append(("Exponent or power", s[:m.start()] + f"^{n - 1 if n > 2 else n + 1}" + s[m.end():]))
    subs = re.findall(r"_\{?(\w+)\}?", s)
    if len(set(subs)) >= 2:
        for m in list(re.finditer(r"_\{?(\w+)\}?", s))[:2]:
            other = next(x for x in subs if x != m.group(1))
            out.append(("Index (subscript) confusion", s[:m.start()] + "_{" + other + "}" + s[m.end():]))
    for m in list(re.finditer(r"\\(lambda|alpha|sigma|eta|nu|rho)(?![a-z])", s))[:2]:
        new = "beta" if "\\beta" not in s else "gamma"
        out.append(("One quantity substituted", s[:m.start()] + "\\" + new + s[m.end():]))
    for m in list(re.finditer(r"\\Phi_\{?\w+\}?\*|\*\\Phi_\{?\w+\}?", s))[:2]:
        out.append(("View factor error", s[:m.start()] + s[m.end():]))
    eps = r"\\(?:var)?epsilon(?:_\{?\w+\}?)?\*|\*\\(?:var)?epsilon(?:_\{?\w+\}?)?"
    if re.search(eps, s):                            # black-body assumption: every emissivity factor dropped
        out.append(("Black-body assumption (emissivity omitted)", re.sub(eps, "", s)))
    if "\\rho" in s and "\\tau" in s:
        m = re.search(r"\\rho", s)
        out.append(("Reflectance and transmittance confused", s[:m.start()] + "\\tau" + s[m.end():]))
    return out


def to_latex(s):
    return s.replace("*", "\\cdot ")


entries = json.load(open(os.path.join(DATA, "kb_distinct.json"), encoding="utf-8"))
solutions = {}
for e in entries:
    solutions[e["q"]] = e["solutions"]
cases, confusion = [], collections.Counter()
seen = set()
for q, sols in sorted(solutions.items()):
    for sol in sols[:3]:                              # every item, up to three accepted solutions
        s0 = SYM.normalise(sol)
        for kind, ans in equivalents(s0):
            if (q, ans) in seen:
                continue
            seen.add((q, ans))
            ok = SYM.equivalent(ans, sol)
            if ok is False and kind != "symbol scaling":
                continue
            cases.append({"q": q, "answer": to_latex(ans), "solutions": sols, "truth": "equivalent", "kind": kind})
        for kind, ans in perturbations(s0):
            if (q, ans) in seen:
                continue
            seen.add((q, ans))
            if any(SYM.equivalent(ans, s) for s in sols):
                continue                              # degenerate: the perturbation is still correct
            pred = classify(ans, sols)
            confusion[(kind, pred)] += 1
            cases.append({"q": q, "answer": to_latex(ans), "solutions": sols, "truth": "perturbed", "kind": kind,
                          "predicted": pred})
json.dump(cases, open(os.path.join(DATA, "synthetic_cases.json"), "w", encoding="utf-8"))

kinds = sorted({k for k, _ in confusion})
per = {}
for k in kinds:
    tp = confusion[(k, k)]
    n_true = sum(v for (a, _), v in confusion.items() if a == k)
    n_pred = sum(v for (_, b), v in confusion.items() if b == k)
    per[k] = {"n": n_true, "recall": tp / n_true if n_true else None, "precision": tp / n_pred if n_pred else None,
              "not_captured": sum(v for (a, b), v in confusion.items() if a == k and b in ("Other", "Outside parser grammar")) / n_true}
tot = sum(confusion.values())
acc = sum(confusion[(k, k)] for k in kinds) / tot
captured = [(a, b) for (a, b) in confusion.elements() if b not in ("Other", "Outside parser grammar")]
prec_captured = sum(1 for a, b in captured if a == b) / len(captured)
N = {"clNSynthetic": f"{tot:,}", "clNItems": f"{len(solutions):,}", "clAccuracy": f"{100 * acc:.0f}\\,\\%",
     "clPrecisionCaptured": f"{100 * prec_captured:.0f}\\,\\%",
     "clPctNotCaptured": f"{100 * sum(v for (a, b), v in confusion.items() if b in ('Other', 'Outside parser grammar')) / tot:.0f}\\,\\%",
     "clNEquivalentCases": f"{sum(1 for c in cases if c['truth'] == 'equivalent'):,}"}
rec = {k: v["recall"] for k, v in per.items() if v["n"] >= 10}
N["clRecallMin"] = f"{100 * min(rec.values()):.0f}\\,\\%"
N["clRecallMax"] = f"{100 * max(rec.values()):.0f}\\,\\%"
for k, name in (("Missing term(s)", "Missing"), ("Sign error", "Sign"), ("Extra term(s)", "Extra"),
                ("Exponent or power", "Exponent"), ("Index (subscript) confusion", "Index"),
                ("One quantity substituted", "Subst"), ("View factor error", "ViewFactor"),
                ("Black-body assumption (emissivity omitted)", "BlackBody"), ("Complement error (1 - F)", "Complement"),
                ("Simple-fraction guess", "Guess"), ("Decimal approximation", "Decimal"),
                ("Other numeric value", "OtherNumeric")):
    if k in per:
        N[f"clRecall{name}"] = f"{100 * per[k]['recall']:.0f}\\,\\%"
        N[f"clPrecision{name}"] = f"{100 * per[k]['precision']:.0f}\\,\\%" if per[k]["precision"] is not None else "--"
        N[f"clN{name}"] = f"{per[k]['n']:,}"
json.dump({"per_category": per, "confusion": {f"{a} -> {b}": v for (a, b), v in sorted(confusion.items())}},
          open(os.path.join(PAPER, "generated", "classifier.json"), "w", encoding="utf-8"), indent=1)
with open(os.path.join(PAPER, "generated", "classifier.tex"), "w", encoding="utf-8") as fh:
    fh.write("% Generated by analysis/validate_classifier.py -- do not edit.\n")
    for k, v in sorted(N.items()):
        fh.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")

# per-category table for the appendix
LABEL = {"Missing term(s)": "Term dropped", "Sign error": "Sign of a term flipped", "Extra term(s)": "Term duplicated",
         "Exponent or power": "Exponent changed", "Index (subscript) confusion": "Subscript changed",
         "One quantity substituted": "Symbol replaced", "View factor error": "View factor dropped",
         "Black-body assumption (emissivity omitted)": "Emissivity dropped",
         "Reflectance and transmittance confused": "$\\rho$ and $\\tau$ swapped",
         "Complement error (1 - F)": "Complement $1-x$", "Decimal approximation": "Rounded decimal",
         "Simple-fraction guess": "Simple fraction", "Other numeric value": "Other number"}
lines = []
for k in LABEL:
    if k not in per or per[k]["n"] < 10:
        continue
    v = per[k]
    pr = "--" if v["precision"] is None else f"{100 * v['precision']:.0f}"
    lines.append(f"{LABEL[k]} & {v['n']} & {100 * v['recall']:.0f} & {pr} & {100 * v['not_captured']:.0f} \\\\")
os.makedirs(os.path.join(PAPER, "tables"), exist_ok=True)
open(os.path.join(PAPER, "tables", "tab_classifier.tex"), "w", encoding="utf-8").write("\n".join(lines) + "\n")

# stratified sample of real substantive answers for independent human annotation (no personal data)
by_cat = collections.defaultdict(list)
for e in entries:
    by_cat[e["category"]].append(e)
sample = []
for cat, es in sorted(by_cat.items()):
    k = min(len(es), 25 if cat not in ("Other", "Outside parser grammar") else 50)
    sample += rnd.sample(es, k)
rnd.shuffle(sample)
with open(os.path.join(PAPER, "generated", "classifier.tex"), "a", encoding="utf-8") as fh:
    fh.write(f"\\newcommand{{\\clNAnnotation}}{{{len(sample)}}}\n")
os.makedirs(os.path.join(PAPER, "analysis", "validation"), exist_ok=True)
with open(os.path.join(PAPER, "analysis", "validation", "annotation_sample.csv"), "w", newline="", encoding="utf-8") as fh:
    w = csv.writer(fh)
    w.writerow(["case", "item", "accepted_answer", "rejected_answer", "times_submitted", "classifier_category",
                "rater1_category", "rater2_category", "comment"])
    for i, e in enumerate(sample, 1):
        w.writerow([i, e["q"], " | ".join(e["solutions"]), e["answer"], e["n"], e["category"], "", "", ""])
for k, v in sorted(N.items()):
    print(f"{k:24s} {v}")
for k, v in per.items():
    print(f"{k:45s} n={v['n']:5d} recall={v['recall']:.2f} precision={v['precision']}")
print(len(cases), "synthetic cases;", len(sample), "annotation rows")
