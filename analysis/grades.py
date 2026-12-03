"""Exam-linked analysis of the RWTH course WSÜ I (winter term 2025/26 and summer 2026).

Usage:
    python -I grades.py <data_dir> <auswertung_dir> <paper_dir>

Reads personal exam and bonus lists (matriculation numbers) and the v2 platform logs, links them through the
map keys that students entered on the platform, and writes ONLY aggregates:
    <paper_dir>/generated/grades.json, <paper_dir>/generated/grades.tex, <paper_dir>/tables/tab_bonus_*.tex
Groups with fewer than MIN_CELL students are suppressed.
"""
import collections
import csv
import datetime as dt
import io
import json
import math
import os
import re
import sys

import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hqdata import load_attempts, rows, table, to_seconds  # noqa: E402
from xlsx import read_xlsx  # noqa: E402

DATA, AUS, PAPER = sys.argv[1:4]
GEN = os.path.join(PAPER, "generated")
TAB = os.path.join(PAPER, "tables")
HT = 2
COURSE = "23"                       # RWTH heat-transfer course in v2
MIN_CELL = 10
PASS = 30                           # raw points (of 60) needed to pass
TERM_START = "2025-10-01"
EXAM_CUT = "2026-02-18 12:00:00"    # practice used up to noon of the exam day
LINK_FROM = "2025-09-01"            # only key usage from this date on links a browser key to a student
FAST = 3.0                          # s per question: faster threshold-reaching runs are flagged as implausible
CUTOFFS = ["2025-11-01", "2025-11-15", "2025-12-01", "2025-12-15", "2026-01-15", "2026-02-18"]
DAY = 86400
rng = np.random.default_rng(2026)
N, R = {}, {}


def macro(name, value):
    assert re.fullmatch(r"[A-Za-z]+", name), name
    assert name not in N, name
    N[name] = value


def fint(x):
    return f"{int(round(x)):,}"


def fpct(x, d=0):
    return f"{100 * x:.{d}f}\\,\\%"


def fnum(x, d=2):
    return f"{x:.{d}f}"


def fp(p):
    return "$p < 0.001$" if p < 0.001 else f"$p = {p:.3f}$"


def sec(s):
    return int(np.datetime64(s.replace(" ", "T")).astype("datetime64[s]").astype(int))


def boot_ci(fun, *arrays, n=4000):
    k = len(arrays[0])
    vals = []
    for _ in range(n):
        idx = rng.integers(0, k, k)
        vals.append(fun(*(a[idx] for a in arrays)))
    return np.percentile(vals, [2.5, 97.5])


def auc(score, positive):
    """Area under the ROC curve of score for the positive class (ties count one half)."""
    pos, neg = score[positive], score[~positive]
    u = stats.mannwhitneyu(pos, neg).statistic
    return u / (len(pos) * len(neg))


def logistic_fit(X, y, ridge=1e-4, iters=50):
    w = np.zeros(X.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(X @ w)))
        H = X.T @ (X * (p * (1 - p))[:, None]) + ridge * np.eye(X.shape[1])
        step = np.linalg.solve(H, X.T @ (y - p) - ridge * w)
        w += step
        if np.abs(step).max() < 1e-8:
            break
    return w


def cv_auc(X, y, folds=10, reps=50):
    """Cross-validated AUC of a logistic model (repeated k-fold, out-of-fold predictions)."""
    vals = []
    for _ in range(reps):
        fold = rng.permutation(len(y)) % folds
        pred = np.empty(len(y))
        for f in range(folds):
            tr, te = fold != f, fold == f
            mu_, sd_ = X[tr].mean(0), X[tr].std(0)
            Xtr = np.column_stack([np.ones(tr.sum()), (X[tr] - mu_) / sd_])
            Xte = np.column_stack([np.ones(te.sum()), (X[te] - mu_) / sd_])
            pred[te] = Xte @ logistic_fit(Xtr, y[tr].astype(float))
        vals.append(auc(pred, y.astype(bool)))
    return float(np.mean(vals)), float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def wilson(k, n):
    return stats.binomtest(int(k), int(n)).proportion_ci(method="wilson")


def newcombe(k1, n1, k2, n2):
    """Newcombe's hybrid score interval for the difference of two independent proportions."""
    p1, p2 = k1 / n1, k2 / n2
    l1, u1 = wilson(k1, n1)
    l2, u2 = wilson(k2, n2)
    d = p1 - p2
    return d, d - math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2), d + math.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)


def twfe_multi(Y, Xs):
    """Two-way fixed effects (student and chapter) on a balanced panel: OLS of the double-demeaned outcome on the
    double-demeaned regressors. Y and every X are (students x chapters)."""
    dm = lambda M: M - M.mean(1, keepdims=True) - M.mean(0, keepdims=True) + M.mean()
    Xd = np.column_stack([dm(X).ravel() for X in Xs])
    return np.linalg.lstsq(Xd, dm(Y).ravel(), rcond=None)[0]


def load_csv(name, enc):
    raw = open(os.path.join(AUS, name), encoding=enc, newline="").read()
    return list(csv.DictReader(io.StringIO(raw), delimiter=";"))


def num(s):
    s = (s or "").strip()
    return int(s) if s else None


# ------------------------------------------------------------------ exam and bonus lists
ws = load_csv("WSÜ I_Notenliste_Bonuspunkte_Einsicht_2026-03-17n.csv", "utf-8-sig")
ss = load_csv("SS26_WSÜ I_Notenliste_RWTHonlilne.csv", "cp1252")
bonus_rows = read_xlsx(os.path.join(AUS, "Bonuspunkte.xlsx"))["AlleDaten"][1:]
CH = ["cond", "conv", "rad", "mass"]
bonus = {}
for r in bonus_rows:
    if len(r) > 7 and r[2].strip():
        bonus[r[2].strip()] = {c: int(float(r[3 + i] or 0)) for i, c in enumerate(CH)}

students = {}
for r in ws:
    reg = r["REGISTRATION_NUMBER"].strip()
    tasks = [num(r[f"Task {i}"]) for i in range(1, 5)]
    t5 = num(r["Task 5 "]) or 0
    b = bonus.get(reg, {c: 0 for c in CH})
    students[reg] = {"sat": tasks[0] is not None, "tasks": tasks, "applied": t5,
                     "raw": (int(r["Summe"]) - t5) if tasks[0] is not None else None,
                     "bonus": b, "nb": sum(b.values())}
sat = {k: v for k, v in students.items() if v["sat"]}
macro("exNRegistered", fint(len(students)))
macro("exNSat", fint(len(sat)))
macro("exNBonusList", fint(len(bonus)))
macro("exNBonusInExam", fint(len(set(bonus) & set(students))))
macro("exNBonusSat", fint(sum(1 for v in sat.values() if v["nb"] > 0)))
macro("exPctSatWithBonus", fpct(np.mean([v["nb"] > 0 for v in sat.values()])))
macro("exNBonusNotRegistered", fint(len(set(bonus) - set(students))))
per_ch = {c: sum(1 for b in bonus.values() if b[c]) for c in CH}
for c, name in zip(CH, ("Cond", "Conv", "Rad", "Mass")):
    macro(f"exNBonus{name}", fint(per_ch[c]))
dist = collections.Counter(sum(b.values()) for b in bonus.values())
for k in range(1, 5):
    macro(f"exNBonusTotal{['One', 'Two', 'Three', 'Four'][k - 1]}", fint(dist[k]))
applied = [v["applied"] for v in sat.values() if v["applied"]]
macro("exNApplied", fint(len(applied)))
macro("exMeanApplied", fnum(np.mean(applied), 1))
raw = np.array([v["raw"] for v in sat.values()])
macro("exMeanRaw", fnum(raw.mean(), 1))
macro("exSdRaw", fnum(raw.std(ddof=1), 1))
macro("exPassRate", fpct((raw >= PASS).mean()))
macro("exNPassed", fint((raw >= PASS).sum()))
macro("exNPassedWithBonus", fint(sum(1 for v in sat.values() if v["raw"] >= PASS and v["nb"] > 0)))
macro("exNFailed", fint((raw < PASS).sum()))

# raw points (without bonus) by number of bonus points earned
by = []
lines = []
for k in range(5):
    g = np.array([v["raw"] for v in sat.values() if v["nb"] == k])
    if len(g) < MIN_CELL:
        continue
    pr = (g >= PASS).mean()
    lo, hi = stats.binomtest(int((g >= PASS).sum()), len(g)).proportion_ci(method="wilson")
    by.append({"k": k, "n": len(g), "mean": float(g.mean()), "sd": float(g.std(ddof=1)),
               "median": float(np.median(g)), "pass": float(pr), "lo": float(lo), "hi": float(hi),
               "values": sorted(g.tolist())})
    lines.append(f"{k} & {len(g)} & {g.mean():.1f} ({g.std(ddof=1):.1f}) & {np.median(g):.0f} & "
                 f"{100 * pr:.0f} ({100 * lo:.0f}--{100 * hi:.0f}) \\\\")
open(os.path.join(TAB, "tab_bonus_exam.tex"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
R["by_bonus"] = by
nb = np.array([v["nb"] for v in sat.values()])
rho, p = stats.spearmanr(nb, raw)
macro("exRhoBonusRaw", fnum(rho))
macro("exPBonusRaw", fp(p))
g0 = raw[nb == 0]
g4 = raw[nb == 4]
macro("exMeanRawZero", fnum(g0.mean(), 1))
macro("exMeanRawFour", fnum(g4.mean(), 1))
macro("exPassZero", fpct((g0 >= PASS).mean()))
macro("exPassFour", fpct((g4 >= PASS).mean()))
diff = g4.mean() - g0.mean()
bs =[rng.choice(g4, len(g4)).mean() - rng.choice(g0, len(g0)).mean() for _ in range(4000)]
lo, hi = np.percentile(bs, [2.5, 97.5])
macro("exDiffFourZero", fnum(diff, 1))
macro("exDiffFourZeroLo", fnum(lo, 1))
macro("exDiffFourZeroHi", fnum(hi, 1))
pooled = math.sqrt(((len(g4) - 1) * g4.var(ddof=1) + (len(g0) - 1) * g0.var(ddof=1)) / (len(g4) + len(g0) - 2))
macro("exCohenD", fnum(diff / pooled))
anyb = raw[nb > 0]
macro("exMeanRawAny", fnum(anyb.mean(), 1))
macro("exPassAny", fpct((anyb >= PASS).mean()))
u, pu = stats.mannwhitneyu(anyb, g0)
macro("exPAnyVsZero", fp(pu))
macro("exRbAnyVsZero", fnum(2 * u / (len(anyb) * len(g0)) - 1))

# ------------------------------------------------------------------ chapter specificity (within student)
TASK_OF = {"cond": 1, "conv": 2, "rad": 3}          # Task 2 conduction, Task 3 convection, Task 4 radiation
T = np.array([[v["tasks"][i] for i in range(4)] for v in sat.values()], dtype=float)
Z = (T - T.mean(0)) / T.std(0, ddof=1)
B = np.array([[v["bonus"][c] for c in ("cond", "conv", "rad")] for v in sat.values()], dtype=float)
Zc = Z[:, [1, 2, 3]]                                 # tasks matched to the three chapters
R["task_z_by_bonus"] = {}
task_diffs = []
for j, c in enumerate(("cond", "conv", "rad")):
    with_b, without = Zc[B[:, j] == 1, j], Zc[B[:, j] == 0, j]
    R["task_z_by_bonus"][c] = {"with": [float(with_b.mean()), float(with_b.std(ddof=1) / math.sqrt(len(with_b))), len(with_b)],
                               "without": [float(without.mean()), float(without.std(ddof=1) / math.sqrt(len(without))), len(without)]}
    task_diffs.append(with_b.mean() - without.mean())
macro("exTaskDiffMin", fnum(min(task_diffs), 1))
macro("exTaskDiffMax", fnum(max(task_diffs), 1))


def twfe(Zm, Bm):
    zt = Zm - Zm.mean(1, keepdims=True) - Zm.mean(0, keepdims=True) + Zm.mean()
    bt = Bm - Bm.mean(1, keepdims=True) - Bm.mean(0, keepdims=True) + Bm.mean()
    return float((zt * bt).sum() / (bt * bt).sum())


beta = twfe(Zc, B)
boots = []
for _ in range(4000):
    idx = rng.integers(0, len(Zc), len(Zc))
    boots.append(twfe(Zc[idx], B[idx]))
lo, hi = np.percentile(boots, [2.5, 97.5])
macro("exBetaChapter", fnum(beta))
macro("exBetaChapterLo", fnum(lo))
macro("exBetaChapterHi", fnum(hi))
mixed = (B.sum(1) > 0) & (B.sum(1) < 3)
d = np.array([Zc[i, B[i] == 1].mean() - Zc[i, B[i] == 0].mean() for i in np.nonzero(mixed)[0]])
macro("exNMixed", fint(mixed.sum()))
macro("exMeanWithin", fnum(d.mean()))
lo, hi = np.percentile([rng.choice(d, len(d)).mean() for _ in range(4000)], [2.5, 97.5])
macro("exMeanWithinLo", fnum(lo))
macro("exMeanWithinHi", fnum(hi))
macro("exPWithin", fp(stats.ttest_1samp(d, 0).pvalue))            # one-sample t-test of the mean difference
macro("exPWithinWilcoxon", fp(stats.wilcoxon(d).pvalue))          # signed-rank test (pseudo-median)
macro("exMedianWithin", fnum(np.median(d)))
# placebo: the mixed task 1 against the number of chapter bonuses (between-student association only)
rho1, _ = stats.spearmanr(B.sum(1), Z[:, 0])
macro("exRhoTaskOne", fnum(rho1))
R["within"] = {"beta": beta, "ci": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
               "mixed_mean": float(d.mean()), "n_mixed": int(mixed.sum())}

# ------------------------------------------------------------------ link students to platform keys
A = load_attempts(DATA)
pnames = A["player_names"]
ckeys = A["ckey_names"]
exam_regs = set(students) | set(bonus) | {r["REGISTRATION_NUMBER"].strip() for r in ss}

# items of the heat-transfer bank and their chapter (v2 topic)
qbase = table(DATA, "legacy_QuestionBase")
subt = {r["Id"]: r for r in table(DATA, "legacy_Subtopics")}
tops = {r["Id"]: r["Name"].strip() for r in table(DATA, "legacy_Topics")}
TOPIC_CH = {"Conduction": "cond", "Convection": "conv", "Radiation Heat Transfer": "rad", "Mass Transfer": "mass"}
n_q = max(int(r["Id"]) for r in qbase) + 1
item_bank = np.zeros(n_q, dtype=bool)
item_ch = np.full(n_q, "", dtype=object)
for r in qbase:
    i_ = int(r["Id"])
    item_bank[i_] = r["DataPoolId"] == str(HT)
    s_ = subt.get(r["SubtopicId"])
    item_ch[i_] = TOPIC_CH.get(tops.get(s_["TopicId"], "") if s_ else "", "")
bank_att = (A["qid"] < n_q) & item_bank[np.minimum(A["qid"], n_q - 1)]

# Course key list: every student may have used the matriculation number, an assigned 5-digit code, "HQ" + code or
# "HQ" + matriculation number as map key.
KEYMAP, KEYFORM = {}, {}
mapping = read_xlsx(os.path.join(AUS, "Evaluation_Alle.xlsx"))["20251029"]
for r in mapping[1:]:
    if len(r) < 6 or not str(r[2]).strip():
        continue
    reg = str(r[2]).strip()
    for k, form in ((reg, "matric"), (str(r[3]).strip(), "code"), (str(r[4]).strip(), "hq"), (str(r[5]).strip(), "hq")):
        if k:
            KEYMAP[k.upper()] = reg
            KEYFORM[k.upper()] = form
macro("exNKeyList", fint(len({v for v in KEYMAP.values()})))


def norm_key(k):
    return re.sub(r"\s+", "", (k or "")).upper()


def reg_of_key(k):
    """(registration number, form of the key) of a map or custom key, or (None, None)."""
    k = norm_key(k)
    if not k:
        return None, None
    if k in KEYMAP:
        return KEYMAP[k], KEYFORM[k]
    if k in exam_regs:
        return k, "matric"
    found = [m for m in re.findall(r"\d{6}", k) if m in exam_regs]
    return (found[0], "embedded") if len(set(found)) == 1 else (None, None)


# Safeguard against false matches: a key links browser keys to a student only through its use from LINK_FROM on, so
# that an identical key typed by someone else in an earlier year cannot attach that person's practice.
link_t0 = sec(LINK_FROM + " 00:00:00")
ser_rows = list(rows(DATA, "legacy_QuestionSeriesStatistic"))
key_reg, key_form = {}, {}
pre_term_keys, all_time_regs = set(), set()
player_regs = collections.defaultdict(set)
link_forms = collections.defaultdict(set)
for r in ser_rows:
    rg, form = reg_of_key(r["MapKey"])
    if not rg:
        continue
    all_time_regs.add(rg)
    k = norm_key(r["MapKey"])
    if r["DateCreated"][:10] < LINK_FROM:
        pre_term_keys.add(k)
        continue
    key_reg[k], key_form[k] = rg, form
    link_forms[rg].add(form)
    if r["Player"]:
        player_regs[r["Player"]].add(rg)
pidx = {p: i for i, p in enumerate(pnames)}
staff_keys = {r["PlayerKey"] for r in table(DATA, "legacy_UserLinkedPlayerKeys") if r["PlayerKey"]}
ck = A["ckey"]
pl = A["player"]
after = A["t"] >= link_t0
ck_linked = set()
for ci_, k in enumerate(ckeys):
    rg, form = reg_of_key(k)
    if not rg:
        continue
    sel = ck == ci_
    all_time_regs.add(rg)
    if (sel & ~after).any():
        pre_term_keys.add(norm_key(k))
    ps = np.unique(pl[sel & after & (pl >= 0)])
    if len(ps):
        ck_linked.add(rg)
        link_forms[rg].add(form)
    for p in ps:
        player_regs[pnames[p]].add(rg)
shared = {p for p, s in player_regs.items() if len(s) > 1}
reg_players = collections.defaultdict(set)
for p, s in player_regs.items():
    if p not in shared:
        reg_players[next(iter(s))].add(p)
linked_regs = set(key_reg.values()) | ck_linked
macro("exNSharedPlayers", fint(len(shared)))
macro("exNLinkedAll", fint(len(linked_regs & exam_regs)))
macro("exNLinkedSat", fint(len(linked_regs & set(sat))))
macro("exPctLinkedSat", fpct(len(linked_regs & set(sat)) / len(sat)))
macro("exNLinkedBonus", fint(len(linked_regs & set(bonus))))
# false-match risk: how students were linked, keys also seen before the term, browser keys per student
lk_exam = linked_regs & exam_regs
for form, name in (("matric", "Matric"), ("code", "Code"), ("hq", "HQ"), ("embedded", "Embedded")):
    macro(f"exNLink{name}", fint(sum(1 for r in lk_exam if form in link_forms[r])))
macro("exNLinkOnlyEmbedded", fint(sum(1 for r in lk_exam if link_forms[r] == {"embedded"})))
macro("exNPreTermKeys", fint(len(pre_term_keys)))
macro("exNPreTermStudents", fint(len({reg_of_key(k)[0] for k in pre_term_keys} & exam_regs)))
macro("exNLinkDropped", fint(len((all_time_regs - linked_regs) & exam_regs)))
nbk = np.array([len(reg_players[r]) for r in lk_exam if reg_players[r]])
macro("exMedianBrowserKeysStudent", fint(np.median(nbk)))
macro("exMeanBrowserKeysStudent", fnum(nbk.mean(), 1))
macro("exPNinetyBrowserKeysStudent", fint(np.percentile(nbk, 90)))
macro("exPctOneBrowserKey", fpct((nbk == 1).mean()))

# per-student activity in the term before the exam (items of the heat-transfer bank only)
t0, t1 = sec(TERM_START), sec(EXAM_CUT)
dp = A["dp"]
win = (dp == HT) & bank_att & (A["t"] >= t0) & (A["t"] < t1) & (pl >= 0)
code_reg = {}
for rg, ps in reg_players.items():
    for p in ps:
        if p in pidx:
            code_reg[pidx[p]] = rg
reg_list = sorted(set(code_reg.values()))
reg_code = {r: i for i, r in enumerate(reg_list)}
code_arr = np.full(len(pnames), -1)
for p, rg in code_reg.items():
    code_arr[p] = reg_code[rg]
sc = code_arr[pl[win]]
qq, tt, cc = A["qid"][win], A["t"][win], A["correct"][win]
o_all = np.lexsort((tt, qq, sc))
sc, qq, tt, cc = sc[o_all], qq[o_all], tt[o_all], cc[o_all]
bounds = np.searchsorted(sc, np.arange(len(reg_list) + 1))
feat, stud_att = {}, {}
for ri, rg in enumerate(reg_list):
    lo, hi = bounds[ri], bounds[ri + 1]
    if hi == lo:
        continue
    tq, tc, ttm = tt[lo:hi], cc[lo:hi], qq[lo:hi]           # sorted by item, then time
    first = np.ones(hi - lo, bool)
    first[1:] = ttm[1:] != ttm[:-1]
    fc = tc[first]
    chq = item_ch[np.minimum(ttm, n_q - 1)]
    chapters = {}
    for c in CH:
        mc = chq == c
        chapters[c] = {"attempts": int(mc.sum()),
                       "facility": float(tc[first & mc].mean()) if (first & mc).sum() >= 10 else None}
    feat[rg] = {"attempts": int(hi - lo), "items": int(first.sum()), "days": int(len(np.unique(tq // DAY))),
                "weeks": int(len(np.unique((tq // DAY + 3) // 7))),
                "facility": float(fc.mean()) if len(fc) >= 20 else None,
                "late": float((tq >= t1 - 14 * DAY).mean()),
                "early": float((tq < sec("2025-12-01 00:00:00")).mean()), "chapters": chapters}
    stud_att[rg] = (tq, ttm, tc)
macro("exNActive", fint(sum(1 for r in feat if r in sat)))

# reconstruct the v2 bonus rule for linked students and compare with the official list
regimes = {r["Id"]: r["Name"] for r in table(DATA, "legacy_CourseBonusPointRegime") if r["CourseId"] == COURSE}
REG_CH = {}
for rid, name in regimes.items():
    n = name.lower()
    REG_CH[rid] = "cond" if "leitung" in n else "conv" if "konvektion" in n else "rad" if "strahlung" in n else \
        "mass" if "stoff" in n else None
relations = [r for r in table(DATA, "legacy_CourseBonusPointRegimeRelation") if r["RegimeId"] in REG_CH]
elements = table(DATA, "legacy_CourseMapElement")
maps = {r["Id"]: r["Title"] for r in table(DATA, "legacy_CourseMap")}
rule_rows = []
for r in sorted(relations, key=lambda r: r["EndDate"]):
    sids = [e["QuestionSeriesId"] for e in elements if e["MapId"] == r["MapId"] and e["QuestionSeriesId"]]
    rule_rows.append({"chapter": REG_CH[r["RegimeId"]], "map": maps[r["MapId"]], "series": len(sids),
                      "end": r["EndDate"][:10], "pct": int(r["Percentage"]), "start": r["StartDate"][:10],
                      "sids": sids, "start_s": sec(r["StartDate"]), "end_s": sec(r["EndDate"]) + DAY + 4 * 3600})
CH_NAME = {"cond": "Conduction", "conv": "Convection", "rad": "Radiation", "mass": "Mass transfer"}
lines = []
for ch in ("cond", "conv", "rad", "mass"):
    rs = [x for x in rule_rows if x["chapter"] == ch]
    names = "; ".join(x["map"].replace("Practice Map: ", "") for x in rs)
    end = dt.datetime.strptime(rs[0]["end"], "%Y-%m-%d")
    lines.append(f"{CH_NAME[ch]} & {names} & {sum(x['series'] for x in rs)} & {rs[0]['pct']}\\,\\% & "
                 f"{end.day} {end.strftime('%B %Y')} & {per_ch[ch]} \\\\")
open(os.path.join(TAB, "tab_bonus_rules.tex"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
R["deadlines"] = {ch: [x["end"] for x in rule_rows if x["chapter"] == ch][0] for ch in CH}

best = collections.defaultdict(dict)         # reg -> (series id, relation idx) -> best success
best_slow = collections.defaultdict(dict)    # the same without runs faster than FAST seconds per question
for r in ser_rows:
    rg = key_reg.get(norm_key(r["MapKey"]))
    if not rg and r["Player"] in player_regs and r["Player"] not in shared:
        rg = next(iter(player_regs[r["Player"]]))
    if not rg or not r["SuccessRate"]:
        continue
    m_ = re.match(r"\s*(\d+)\s*/\s*(\d+)", r["SuccessRate"])
    if not m_ or int(m_.group(2)) == 0:
        continue
    ts = sec(r["DateCreated"][:19])
    sr_ = int(m_.group(1)) / int(m_.group(2))
    slow = int(r["TotalTime"]) / int(m_.group(2)) >= FAST
    for j, x in enumerate(rule_rows):
        if r["SeriesId"] in x["sids"] and x["start_s"] <= ts <= x["end_s"]:
            key = (r["SeriesId"], j)
            best[rg][key] = max(best[rg].get(key, 0), sr_)
            if slow:
                best_slow[rg][key] = max(best_slow[rg].get(key, 0), sr_)
agree = {}
pooled_under, pooled_none = [], []
fast_dependent, fast_dependent_official = 0, 0
for ch in CH:
    pairs, share_under, share_noofficial = [], [], []
    for rg in linked_regs & set(bonus) | (linked_regs & set(students)):
        passed = [best[rg].get((sid, j), 0) * 100 >= x["pct"] for j, x in enumerate(rule_rows)
                  if x["chapter"] == ch for sid in x["sids"]]
        ok = all(passed)
        ok_slow = all(best_slow[rg].get((sid, j), 0) * 100 >= x["pct"] for j, x in enumerate(rule_rows)
                      if x["chapter"] == ch for sid in x["sids"])
        official = bonus.get(rg, {}).get(ch, 0)
        if ok and not ok_slow:
            fast_dependent += 1
            fast_dependent_official += official
        pairs.append((int(ok), official))
        if official and not ok:
            share_under.append(np.mean(passed))
        if not official:
            share_noofficial.append(np.mean(passed))
    pooled_under.extend(share_under)
    pooled_none.extend(share_noofficial)
    R.setdefault("near_miss", {})[ch] = {
        "under_median_share": float(np.median(share_under)) if share_under else None,
        "under_share_ge_80": float(np.mean(np.array(share_under) >= 0.8)) if share_under else None,
        "under_share_zero": float(np.mean(np.array(share_under) == 0)) if share_under else None,
        "noofficial_median_share": float(np.median(share_noofficial)) if share_noofficial else None}
    pairs = np.array(pairs)
    agree[ch] = float((pairs[:, 0] == pairs[:, 1]).mean())
    R.setdefault("agreement", {})[ch] = {"agree": agree[ch], "n": len(pairs),
                                         "recomputed": int(pairs[:, 0].sum()), "official": int(pairs[:, 1].sum()),
                                         "under": int(((pairs[:, 0] == 0) & (pairs[:, 1] == 1)).sum()),
                                         "over": int(((pairs[:, 0] == 1) & (pairs[:, 1] == 0)).sum())}
macro("exNFastDependentDecisions", fint(fast_dependent))
macro("exNFastDependentOfficial", fint(fast_dependent_official))
macro("exNearMissMedian", fpct(np.median(pooled_under)))
macro("exNearMissEighty", fpct(np.mean(np.array(pooled_under) >= 0.8)))
macro("exNoBonusMedianShare", fpct(np.median(pooled_none)))
ag = R["agreement"].values()
macro("exNAgreeStudents", fint(len(linked_regs & set(bonus) | (linked_regs & set(students)))))
macro("exNAgreeDecisions", fint(sum(a["n"] for a in ag)))
macro("exNOver", fint(sum(a["over"] for a in ag)))
macro("exNUnder", fint(sum(a["under"] for a in ag)))
macro("exAgreeMin", fpct(min(agree.values())))
macro("exAgreeMax", fpct(max(agree.values())))
macro("exAgreeMean", fpct(np.mean(list(agree.values()))))

# activity vs exam among linked sitters
rows_l = [(feat[r], sat[r]) for r in feat if r in sat]
fa = np.array([f["attempts"] for f, _ in rows_l], float)
fd = np.array([f["days"] for f, _ in rows_l], float)
fw = np.array([f["weeks"] for f, _ in rows_l], float)
fl = np.array([f["late"] for f, _ in rows_l], float)
fe = np.array([f["early"] for f, _ in rows_l], float)
rr = np.array([s["raw"] for _, s in rows_l], float)
nbl = np.array([s["nb"] for _, s in rows_l], float)
macro("exNLinkedActive", fint(len(rows_l)))
macro("exMedianAttemptsLinked", fint(np.median(fa)))
macro("exMedianDaysLinked", fint(np.median(fd)))
macro("exMedianWeeksLinked", fint(np.median(fw)))
for name, x in (("Attempts", fa), ("Days", fd), ("Weeks", fw), ("Late", fl), ("Early", fe)):
    r_, p_ = stats.spearmanr(x, rr)
    macro(f"exRho{name}", fnum(r_))
    macro(f"exP{name}", fp(p_))
facl = [(f["facility"], s["raw"], s["nb"], f["attempts"]) for f, s in rows_l if f["facility"] is not None]
fac = np.array(facl, float)
r_, p_ = stats.spearmanr(fac[:, 0], fac[:, 1])
macro("exNFacility", fint(len(fac)))
macro("exRhoFacility", fnum(r_))
macro("exPFacility", fp(p_))
r_, p_ = stats.spearmanr(fac[:, 0], fac[:, 3])
macro("exRhoFacVolume", fnum(r_))
macro("exPFacVolume", fp(p_))
r_, p_ = stats.spearmanr(fac[:, 3], fac[:, 1])
macro("exRhoVolumeFacSample", fnum(r_))
R["facility_vs_raw"] = fac[:, :2].tolist()
# partial association: OLS of raw points on standardized platform facility, log attempts and bonus count
X = np.column_stack([np.ones(len(fac)), (fac[:, 0] - fac[:, 0].mean()) / fac[:, 0].std(),
                     (np.log(fac[:, 3]) - np.log(fac[:, 3]).mean()) / np.log(fac[:, 3]).std(), fac[:, 2]])
y = fac[:, 1]
coef = np.linalg.lstsq(X, y, rcond=None)[0]
bc = []
for _ in range(4000):
    idx = rng.integers(0, len(y), len(y))
    bc.append(np.linalg.lstsq(X[idx], y[idx], rcond=None)[0])
bc = np.array(bc)
for j, name in ((1, "Fac"), (2, "LogAtt"), (3, "Bonus")):
    macro(f"exB{name}", fnum(coef[j], 1))
    macro(f"exB{name}Lo", fnum(np.percentile(bc[:, j], 2.5), 1))
    macro(f"exB{name}Hi", fnum(np.percentile(bc[:, j], 97.5), 1))
resid = y - X @ coef
macro("exRSquared", fnum(1 - resid.var() / y.var()))
# quartiles of platform facility
qs = np.percentile(fac[:, 0], [25, 50, 75])
R["facility_quartiles"] = []
for qi, (a, b) in enumerate(zip([-1, *qs], [*qs, 2])):
    m = (fac[:, 0] > a) & (fac[:, 0] <= b)
    R["facility_quartiles"].append({"q": qi + 1, "n": int(m.sum()), "raw": float(fac[m, 1].mean()),
                                    "pass": float((fac[m, 1] >= PASS).mean())})
macro("exRawTopQuartile", fnum(R["facility_quartiles"][3]["raw"], 1))
macro("exRawBottomQuartile", fnum(R["facility_quartiles"][0]["raw"], 1))
macro("exPassTopQuartile", fpct(R["facility_quartiles"][3]["pass"]))
macro("exPassBottomQuartile", fpct(R["facility_quartiles"][0]["pass"]))
# selection: linked vs unlinked sitters
lk = np.array([s["raw"] for r, s in sat.items() if r in linked_regs])
ul = np.array([s["raw"] for r, s in sat.items() if r not in linked_regs])
macro("exMeanRawLinked", fnum(lk.mean(), 1))
macro("exMeanRawUnlinked", fnum(ul.mean(), 1))
macro("exPLinked", fp(stats.mannwhitneyu(lk, ul).pvalue))
macro("exMeanBonusLinked", fnum(np.mean([s["nb"] for r, s in sat.items() if r in linked_regs]), 1))
macro("exMeanBonusUnlinked", fnum(np.mean([s["nb"] for r, s in sat.items() if r not in linked_regs]), 1))

# ------------------------------------------------------------------ early indicator: practice up to a cut-off date
exam_day = sec("2026-02-18 00:00:00")
early, lines = [], []
for cut in CUTOFFS:
    tcut = t1 if cut == CUTOFFS[-1] else sec(cut + " 00:00:00")
    rows_c = []
    for rg in sat:
        if rg not in stud_att:
            continue
        tq, ttm, tc = stud_att[rg]
        m = tq < tcut
        if m.sum() == 0:
            continue
        ttm_m, tc_m = ttm[m], tc[m]
        first = np.ones(len(ttm_m), bool)
        first[1:] = ttm_m[1:] != ttm_m[:-1]
        if first.sum() >= 20:
            rows_c.append((tc_m[first].mean(), m.sum(), sat[rg]["raw"] < PASS))
    arr = np.array(rows_c, float)
    fail = arr[:, 2] > 0
    a_ = auc(-arr[:, 0], fail)
    bs_ = []
    for _ in range(2000):
        idx = rng.integers(0, len(arr), len(arr))
        if 0 < fail[idx].sum() < len(idx):
            bs_.append(auc(-arr[idx, 0], fail[idx]))
    lo, hi = np.percentile(bs_, [2.5, 97.5])
    cva, cvlo, cvhi = cv_auc(np.column_stack([arr[:, 0], np.log(arr[:, 1])]), fail)
    cvf = cv_auc(arr[:, [0]], fail)[0]
    weeks = (exam_day - tcut) / (7 * DAY)
    early.append({"cut": cut, "weeks": weeks, "n": len(arr), "coverage": len(arr) / len(sat),
                  "fail": float(fail.mean()), "auc": a_, "lo": float(lo), "hi": float(hi), "cv_auc": cva,
                  "cv_auc_fac": cvf})
    d_ = dt.datetime.strptime(cut, "%Y-%m-%d")
    label = "Exam day" if cut == CUTOFFS[-1] else f"{d_.day} {d_.strftime('%b')} {d_.year}"
    lines.append(f"{label} & {max(weeks, 0):.0f} & {len(arr)} ({100 * len(arr) / len(sat):.0f}) & "
                 f"{100 * fail.mean():.0f} & {a_:.2f} ({lo:.2f}--{hi:.2f}) & {cva:.2f} \\\\")
open(os.path.join(TAB, "tab_early.tex"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
R["early"] = early
for e, name in zip(early, ("NovOne", "NovFifteen", "DecOne", "DecFifteen", "JanFifteen", "Exam")):
    macro(f"earlyAuc{name}", fnum(e["auc"]))
    macro(f"earlyAuc{name}Lo", fnum(e["lo"]))
    macro(f"earlyAuc{name}Hi", fnum(e["hi"]))
    macro(f"earlyCv{name}", fnum(e["cv_auc"]))
    macro(f"earlyN{name}", fint(e["n"]))
    macro(f"earlyCov{name}", fpct(e["coverage"]))

# ------------------------------------------------------------------ Rasch ability of linked students (item b fixed)
rasch = json.load(open(os.path.join(DATA, "rasch_items.json"), encoding="utf-8"))
b_item = {int(k): v for k, v in rasch["b"].items()}
xn, wn = np.polynomial.hermite_e.hermegauss(41)
th_nodes = rasch["mu"] + rasch["sigma"] * xn
logw_n = np.log(wn / wn.sum())


def eap(items_, ys):
    bb = np.array([b_item[i] for i in items_])
    eta = th_nodes[None, :] - bb[:, None]
    ll = logw_n + (ys[:, None] * eta - np.logaddexp(0, eta)).sum(0)
    w_ = np.exp(ll - ll.max())
    return float((w_ * th_nodes).sum() / w_.sum())


th_rows = []
for rg in sat:
    if rg not in stud_att:
        continue
    tq, ttm, tc = stud_att[rg]
    first = np.ones(len(ttm), bool)
    first[1:] = ttm[1:] != ttm[:-1]
    keep = first & np.array([int(i) in b_item for i in ttm])
    if keep.sum() >= 20:
        th_rows.append((eap(ttm[keep].astype(int), tc[keep].astype(float)), tc[first].mean(), sat[rg]["raw"]))
th = np.array(th_rows)
macro("exNTheta", fint(len(th)))
r_, p_ = stats.spearmanr(th[:, 0], th[:, 2])
macro("exRhoTheta", fnum(r_))
macro("exPTheta", fp(p_))
r_, _ = stats.spearmanr(th[:, 0], th[:, 1])
macro("exRhoThetaFacility", fnum(r_))
r_, _ = stats.spearmanr(th[:, 1], th[:, 2])
macro("exRhoFacilityThetaSample", fnum(r_))

# ------------------------------------------------------------------ chapter-specific practice within students
CH3 = ("cond", "conv", "rad")
sat_rows = {rg: i for i, rg in enumerate(sat)}                  # row of each sitter in Z / B
lsat = [rg for rg in sat if rg in feat]
Zl = np.array([Zc[sat_rows[rg]] for rg in lsat])
Bl = np.array([B[sat_rows[rg]] for rg in lsat])
att_l = np.array([[feat[rg]["chapters"][c]["attempts"] for c in CH3] for rg in lsat], float)
fac_l = np.array([[feat[rg]["chapters"][c]["facility"] if feat[rg]["chapters"][c]["facility"] is not None else np.nan
                   for c in CH3] for rg in lsat], float)
zs = lambda M: (M - np.nanmean(M)) / np.nanstd(M)
L_att = zs(np.log1p(att_l))
complete = ~np.isnan(fac_l).any(1)
F_fac = zs(fac_l)


def fe_models(idx):
    m2 = twfe_multi(Zl[idx], [Bl[idx], L_att[idx]])
    ci = idx[complete[idx]]
    m3 = twfe_multi(Zl[ci], [Bl[ci], L_att[ci], F_fac[ci]])
    return np.r_[m2, m3]


all_idx = np.arange(len(lsat))
est = fe_models(all_idx)
boot_fe = np.array([fe_models(rng.integers(0, len(lsat), len(lsat))) for _ in range(2000)])
for j, name in enumerate(("BonusTwo", "AttTwo", "BonusThree", "AttThree", "FacThree")):
    macro(f"fe{name}", fnum(est[j]))
    macro(f"fe{name}Lo", fnum(np.percentile(boot_fe[:, j], 2.5)))
    macro(f"fe{name}Hi", fnum(np.percentile(boot_fe[:, j], 97.5)))
macro("feNStudents", fint(len(lsat)))
macro("feNComplete", fint(complete.sum()))
# contamination of the bonus flag: chapters practised without earning their bonus
no_b = Bl == 0
macro("exPctNoBonusPractised", fpct((att_l[no_b] >= 20).mean()))
macro("exPctBonusPractised", fpct((att_l[~no_b] >= 20).mean()))
macro("exMedianChapterAttNoBonus", fint(np.median(att_l[no_b])))
macro("exMedianChapterAttBonus", fint(np.median(att_l[~no_b])))
R["chapter_fe"] = {"estimates": est.tolist(), "n": len(lsat), "n_complete": int(complete.sum())}

# ------------------------------------------------------------------ repetition to the bonus threshold
runs = collections.defaultdict(list)            # (student identity, series, rule) -> [(time, success, time/item)]
for r in ser_rows:
    m_ = re.match(r"\s*(\d+)\s*/\s*(\d+)", r["SuccessRate"] or "")
    if not m_ or int(m_.group(2)) == 0 or r["Player"] in staff_keys:
        continue
    ts = sec(r["DateCreated"][:19])
    for j, x in enumerate(rule_rows):
        if r["SeriesId"] in x["sids"] and x["start_s"] <= ts <= x["end_s"]:
            ident = norm_key(r["MapKey"]) or ("player:" + r["Player"])
            runs[(ident, r["SeriesId"], j)].append((ts, int(m_.group(1)) / int(m_.group(2)),
                                                    int(r["TotalTime"]) / int(m_.group(2))))
to_thr, reached, per_pair = [], [], []
fast_runs, thr_runs, decisive = 0, 0, set()
for (ident, sid, j), rs in runs.items():
    rs.sort()
    pct = rule_rows[j]["pct"] / 100
    hits = [i for i, (_, s_, _) in enumerate(rs) if s_ >= pct]
    per_pair.append(len(rs))
    reached.append(bool(hits))
    if hits:
        to_thr.append(hits[0] + 1)
        thr = [rs[i] for i in hits]
        thr_runs += len(thr)
        nf = sum(1 for _, _, tpi in thr if tpi < FAST)
        fast_runs += nf
        if nf == len(thr):
            decisive.add(ident)
to_thr = np.array(to_thr)
macro("exNSeriesPairs", fint(len(per_pair)))
macro("exPctPairsReached", fpct(np.mean(reached)))
macro("exMedianRunsToThreshold", fint(np.median(to_thr)))
macro("exMeanRunsToThreshold", fnum(to_thr.mean(), 1))
macro("exPctFirstRunThreshold", fpct((to_thr == 1).mean()))
macro("exPctThreePlusRuns", fpct((to_thr >= 3).mean()))
macro("exMeanRunsPerPair", fnum(np.mean(per_pair), 1))
macro("exNThresholdRuns", fint(thr_runs))
macro("exPctFastRuns", fpct(fast_runs / thr_runs, 1))
macro("exNFastDecisive", fint(len(decisive)))
macro("exFastSeconds", f"{FAST:.0f}")
R["runs_to_threshold"] = np.bincount(np.minimum(to_thr, 10)).tolist()

# ------------------------------------------------------------------ summer exam 2026 (no bonus) and retakes
def window_features(start, end):
    m = (dp == HT) & bank_att & (A["t"] >= sec(start)) & (A["t"] < sec(end)) & (pl >= 0)
    regs = np.array([code_reg.get(int(p), "") for p in pl[m]], dtype=object)
    tq_, q_, c_ = A["t"][m], A["qid"][m], A["correct"][m]
    out = {}
    for rg in set(regs.tolist()) - {""}:
        mm = regs == rg
        o = np.lexsort((tq_[mm], q_[mm]))
        first = np.ones(len(o), bool)
        first[1:] = q_[mm][o][1:] != q_[mm][o][:-1]
        fc = c_[mm][o][first]
        out[rg] = {"attempts": int(mm.sum()), "days": int(len(np.unique(tq_[mm] // DAY))),
                   "facility": float(fc.mean()) if len(fc) >= 20 else None}
    return out


def pass_rate(mask):
    return fpct(pas[mask].mean()) if mask.sum() >= MIN_CELL else "\\textit{n}\\,<\\,10"


summer_feat = window_features("2026-02-19 00:00:00", "2026-08-07 00:00:00")
sg = []
for r in ss:
    g = float(r["GRADE"].replace(",", "."))
    reg = r["REGISTRATION_NUMBER"].strip()
    st_ = "none"
    if reg in students:
        st_ = "absent" if not students[reg]["sat"] else ("failed" if students[reg]["raw"] < PASS else "passed")
    sg.append({"grade": g, "attempt": int(r["GUEL_U_AKTUELLE_ANTRITTE_SPO"] or 0),
               "bonus": sum(bonus.get(reg, {}).values()), "status": st_,
               "raw": students[reg]["raw"] if st_ in ("failed", "passed") else None,
               "linked": reg in reg_players, "summer": summer_feat.get(reg), "winter": feat.get(reg)})
macro("ssN", fint(len(sg)))
pas = np.array([x["grade"] <= 4.0 for x in sg])
macro("ssPassRate", fpct(pas.mean()))
macro("ssMeanGradePassed", fnum(np.mean([x["grade"] for x in sg if x["grade"] <= 4.0]), 1))
wb = np.array([x["bonus"] > 0 for x in sg])
macro("ssNBonus", fint(wb.sum()))
macro("ssPassBonus", pass_rate(wb))
macro("ssPassNoBonus", pass_rate(~wb))
ct = np.array([[(pas & wb).sum(), (~pas & wb).sum()], [(pas & ~wb).sum(), (~pas & ~wb).sum()]])
macro("ssPBonus", fp(stats.fisher_exact(ct)[1]))
rep = np.array([x["attempt"] >= 2 for x in sg])
macro("ssNRepeat", fint(rep.sum()))
macro("ssPassRepeat", pass_rate(rep))
macro("ssPassFirst", pass_rate(~rep & np.array([x["attempt"] == 1 for x in sg])))
status = np.array([x["status"] for x in sg])
ws_failed = {r for r, v in sat.items() if v["raw"] < PASS}
macro("exNFailedWinter", fint(len(ws_failed)))
macro("exNFailedWinterBonus", fint(sum(1 for r in ws_failed if sat[r]["nb"] > 0)))
macro("ssPctFailersResat", fpct((status == "failed").sum() / len(ws_failed)))
for s_, nm in (("failed", "Failed"), ("absent", "Absent"), ("passed", "Passed"), ("none", "None")):
    macro(f"ssNWinter{nm}", fint((status == s_).sum()))
    macro(f"ssPassWinter{nm}", pass_rate(status == s_))
# winter failers who re-sat in summer
fl = status == "failed"
fl_b = fl & wb
fl_nb = fl & ~wb
macro("ssNFailedBonus", fint(fl_b.sum()))
macro("ssNFailedNoBonus", fint(fl_nb.sum()))
macro("ssPassFailedBonus", pass_rate(fl_b))
macro("ssPassFailedNoBonus", pass_rate(fl_nb))
if fl_b.sum() and fl_nb.sum():
    ct = np.array([[(pas & fl_b).sum(), (~pas & fl_b).sum()], [(pas & fl_nb).sum(), (~pas & fl_nb).sum()]])
    macro("ssPFailedBonus", fp(stats.fisher_exact(ct)[1]))
    d_, lo, hi = newcombe((pas & fl_b).sum(), fl_b.sum(), (pas & fl_nb).sum(), fl_nb.sum())
    macro("ssDiffFailedBonus", fnum(100 * d_, 0))
    macro("ssDiffFailedBonusLo", fnum(100 * lo, 0))
    macro("ssDiffFailedBonusHi", fnum(100 * hi, 0))
    macro("ssKFailedBonus", fint((pas & fl_b).sum()))
    macro("ssKFailedNoBonus", fint((pas & fl_nb).sum()))
rw = np.array([x["raw"] for x in sg if x["status"] == "failed"], float)
gr = np.array([x["grade"] for x in sg if x["status"] == "failed"], float)
pf = np.array([x["grade"] <= 4.0 for x in sg if x["status"] == "failed"])
macro("ssMeanRawFailedPassed", fnum(rw[pf].mean(), 1) if pf.sum() >= MIN_CELL else "--")
macro("ssMeanRawFailedFailed", fnum(rw[~pf].mean(), 1) if (~pf).sum() >= MIN_CELL else "--")
u_, p_ = stats.mannwhitneyu(rw[pf], rw[~pf]) if pf.sum() and (~pf).sum() else (0, 1)
macro("ssPRawFailed", fp(p_))
macro("ssRbRawFailed", fnum(2 * u_ / (pf.sum() * (~pf).sum()) - 1) if pf.sum() and (~pf).sum() else "--")
R["retake_raw"] = {"passed": rw[pf].tolist() if pf.sum() >= MIN_CELL else [],
                   "failed": rw[~pf].tolist() if (~pf).sum() >= MIN_CELL else []}
# practice between the two exams (linked summer candidates)
lk_ = np.array([x["linked"] for x in sg])
pr_ = np.array([bool(x["summer"]) and x["summer"]["attempts"] >= 20 for x in sg])
macro("ssNLinked", fint(lk_.sum()))
macro("ssNPractised", fint((lk_ & pr_).sum()))
macro("ssPctPractised", fpct((lk_ & pr_).sum() / max(lk_.sum(), 1)))
macro("ssPassPractised", pass_rate(lk_ & pr_))
macro("ssPassNotPractised", pass_rate(lk_ & ~pr_))
if (lk_ & pr_).sum() and (lk_ & ~pr_).sum():
    ct = np.array([[(pas & lk_ & pr_).sum(), (~pas & lk_ & pr_).sum()],
                   [(pas & lk_ & ~pr_).sum(), (~pas & lk_ & ~pr_).sum()]])
    macro("ssPPractised", fp(stats.fisher_exact(ct)[1]))
macro("ssNFailedPractised", fint((fl & lk_ & pr_).sum()))
macro("ssNFailedLinked", fint((fl & lk_).sum()))
macro("ssPassFailedPractised", pass_rate(fl & lk_ & pr_))
macro("ssPassFailedNotPractised", pass_rate(fl & lk_ & ~pr_))
sp = [(x["summer"]["facility"], x["grade"]) for x in sg if x["summer"] and x["summer"]["facility"] is not None]
if len(sp) >= MIN_CELL:
    r_, p_ = stats.spearmanr([a for a, _ in sp], [b for _, b in sp])
    macro("ssNSummerFacility", fint(len(sp)))
    macro("ssRhoSummerFacility", fnum(r_))
    macro("ssPSummerFacility", fp(p_))
sa = [(x["summer"]["attempts"], x["grade"]) for x in sg if x["summer"] and x["summer"]["attempts"] >= 20]
if len(sa) >= MIN_CELL:
    r_, p_ = stats.spearmanr([a for a, _ in sa], [b for _, b in sa])
    macro("ssRhoSummerAttempts", fnum(r_))
    macro("ssPSummerAttempts", fp(p_))
macro("ssMedianSummerAttempts", fint(np.median([x["summer"]["attempts"] for x in sg if x["summer"]
                                                and x["summer"]["attempts"] >= 20] or [0])))
def row(label, mask):
    n_ = int(mask.sum())
    pr = f"{100 * pas[mask].mean():.0f}" if n_ >= MIN_CELL else "--"
    return f"{label} & {n_ if n_ >= MIN_CELL else '$<$10'} & {pr} \\\\"


lines = [row("Failed the winter exam", fl),
         row("\\quad with winter bonus points", fl_b),
         row("\\quad without winter bonus points", fl_nb),
         row("Registered in winter but absent", status == "absent"),
         row("Not registered for the winter exam", status == "none"),
         "\\midrule",
         row("All summer candidates", np.ones(len(sg), bool))]
open(os.path.join(TAB, "tab_summer.tex"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
R["summer"] = {"n": len(sg), "pass": float(pas.mean()),
               "groups": {s_: {"n": int((status == s_).sum()),
                               "pass": float(pas[status == s_].mean()) if (status == s_).sum() >= MIN_CELL else None}
                          for s_ in ("failed", "absent", "passed", "none")},
               "failed_bonus": {"bonus": [int(fl_b.sum()), float(pas[fl_b].mean()) if fl_b.sum() >= MIN_CELL else None],
                                "no_bonus": [int(fl_nb.sum()), float(pas[fl_nb].mean()) if fl_nb.sum() >= MIN_CELL else None]},
               "practice": {"practised": [int((lk_ & pr_).sum()), float(pas[lk_ & pr_].mean()) if (lk_ & pr_).sum() >= MIN_CELL else None],
                            "not": [int((lk_ & ~pr_).sum()), float(pas[lk_ & ~pr_].mean()) if (lk_ & ~pr_).sum() >= MIN_CELL else None]}}

# ------------------------------------------------------------------ introduction of the bonus scheme (all keys)
not_staff = ~np.isin(pl, np.array([pidx[k] for k in staff_keys if k in pidx], dtype=int))
dpm = (dp == HT) & not_staff                               # staff activity excluded, as everywhere else
tt_all, pl_all = A["t"][dpm], A["player"][dpm]
terms = {}
EXAMS = {"WS24": "2025-02-13", "WS25": "2026-02-18"}          # written exams of the two winter terms
for name, start, end in (("WS24", "2024-10-01", "2025-03-01"), ("WS25", "2025-10-01", "2026-03-01")):
    m = (tt_all >= sec(start + " 00:00:00")) & (tt_all < sec(end + " 00:00:00"))
    wk = ((tt_all[m] - sec(start + " 00:00:00")) // (7 * DAY)).astype(int)
    ex = sec(EXAMS[name] + " 00:00:00")
    pre = m & (tt_all < ex)
    terms[name] = {"attempts": int(m.sum()), "keys": int(len(np.unique(pl_all[m][pl_all[m] >= 0]))),
                   "pre_exam": int(pre.sum()), "pre_exam_keys": int(len(np.unique(pl_all[pre][pl_all[pre] >= 0]))),
                   "weekly": np.bincount(wk, minlength=22)[:22].tolist(),
                   "before_dec": float((tt_all[m] < sec(start[:4] + "-12-01 00:00:00")).mean()),
                   "last14": float((tt_all[pre] >= ex - 14 * DAY).mean()),
                   "exam": EXAMS[name], "exam_week": (ex - sec(start + " 00:00:00")) / (7 * DAY)}
R["terms"] = terms
for name, nm in (("WS24", "Prev"), ("WS25", "Bonus")):
    macro(f"term{nm}Attempts", fint(terms[name]["attempts"]))
    macro(f"term{nm}Keys", fint(terms[name]["keys"]))
    macro(f"term{nm}PerKey", fint(terms[name]["attempts"] / terms[name]["keys"]))
    macro(f"term{nm}BeforeDec", fpct(terms[name]["before_dec"]))
    macro(f"term{nm}LastTwoWeeks", fpct(terms[name]["last14"]))
macro("termRatio", fnum(terms["WS25"]["attempts"] / terms["WS24"]["attempts"], 1))
# The window to the end of February contains the start of the Twente course (February to April). Up to the day of the
# RWTH exam the comparison is not affected by it.
macro("termPreBonusAttempts", fint(terms["WS25"]["pre_exam"]))
macro("termPrePrevAttempts", fint(terms["WS24"]["pre_exam"]))
macro("termPreRatio", fnum(terms["WS25"]["pre_exam"] / terms["WS24"]["pre_exam"], 1))
macro("termPreBonusKeys", fint(terms["WS25"]["pre_exam_keys"]))
macro("termPrePrevKeys", fint(terms["WS24"]["pre_exam_keys"]))
# comparison without a change of incentives: other subjects in the same weeks, Twente heat-transfer paths in their term
cmp_ = {}
w24 = (A["t"] >= sec("2024-10-01 00:00:00")) & (A["t"] < sec("2025-03-01 00:00:00"))
w25 = (A["t"] >= sec("2025-10-01 00:00:00")) & (A["t"] < sec("2026-03-01 00:00:00"))
for pool in (5, 10, 6, 4, 8, 16):
    cmp_[pool] = [int(((dp == pool) & w24 & not_staff).sum()), int(((dp == pool) & w25 & not_staff).sum())]
R["comparison_pools"] = cmp_
macro("termThermoPrev", fint(cmp_[5][0]))
macro("termThermoBonus", fint(cmp_[5][1]))
macro("termRatioThermo", fnum(cmp_[5][1] / cmp_[5][0], 1))
oth = [sum(v[0] for v in cmp_.values()), sum(v[1] for v in cmp_.values())]
macro("termRatioOtherPools", fnum(oth[1] / oth[0], 1))
tw = collections.Counter()
for r in ser_rows:
    if (r["MapName"] or "").startswith("Twente") and r["DateCreated"][5:7] in ("02", "03", "04") \
            and r["Player"] not in staff_keys:
        tw[r["DateCreated"][:4]] += 1
macro("twenteRunsPrev", fint(tw["2025"]))
macro("twenteRunsBonus", fint(tw["2026"]))
macro("twenteRatio", fnum(tw["2026"] / tw["2025"], 1) if tw["2025"] else "--")
R["twente_spring_runs"] = dict(tw)

# Per-student values (no identifiers) are needed only for the scatter/strip plots; keep them outside the paper folder.
private = {"by_bonus_values": {b["k"]: b.pop("values") for b in R["by_bonus"]},
           "facility_vs_raw": R.pop("facility_vs_raw")}
with open(os.path.join(DATA, "grades_private.json"), "w", encoding="utf-8") as fh:
    json.dump(private, fh)
with open(os.path.join(GEN, "grades.json"), "w", encoding="utf-8") as fh:
    json.dump(R, fh, indent=1)
with open(os.path.join(GEN, "grades.tex"), "w", encoding="utf-8") as fh:
    fh.write("% Generated by analysis/grades.py from linked exam data -- aggregates only, do not edit.\n")
    for k, v in sorted(N.items()):
        fh.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
for k, v in sorted(N.items()):
    print(f"{k:28s} {v}")
