"""Learning-analytics study of the Heat Quiz production data (2020-2026).

Usage:
    python -I analyze.py <data_dir> <paper_dir>

Writes:
    <paper_dir>/generated/results.json   aggregates for plots.py
    <paper_dir>/generated/numbers.tex    one LaTeX macro per number quoted in the text
    <paper_dir>/tables/*.tex             booktabs tables
Only aggregates leave the data directory; no player key is written.
"""
import collections
import datetime as dt
import json
import math
import os
import re
import sys
import zlib

import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hqdata import load_attempts, rows, table, to_seconds
import symbolic as SYM

DATA, PAPER = sys.argv[1], sys.argv[2]
GEN = os.path.join(PAPER, "generated")
TAB = os.path.join(PAPER, "tables")
os.makedirs(GEN, exist_ok=True)
os.makedirs(TAB, exist_ok=True)

HT = 2                               # Heat Transfer data pool
TEST_POOLS = {7, 9, 11, 18}          # test / pilot pools without teaching use
SURVEYS = {22, 23, 28, 31}           # questionnaires used in teaching (others are tests)
IDLE_CAP = 1800                      # s; longer per-question times are treated as idle
SESSION_GAP = 1800                   # s of inactivity that ends a session
DAY = 86400

R = {}
N = {}


def macro(name, value):
    assert re.fullmatch(r"[A-Za-z]+", name), name
    assert name not in N, f"macro defined twice: {name}"
    N[name] = value


def fint(x):
    return f"{int(round(x)):,}"


def fpct(x, d=1):
    return f"{100 * x:.{d}f}\\,\\%"


def fnum(x, d=2):
    return f"{x:.{d}f}"


def fp(p):
    return "$p < 0.001$" if p < 0.001 else f"$p = {p:.3f}$"


def tex_escape(s):
    return (s.replace("\\", "\\textbackslash{}").replace("&", "\\&").replace("%", "\\%")
             .replace("_", "\\_").replace("#", "\\#").replace("$", "\\$"))


def write_table(name, body):
    with open(os.path.join(TAB, name + ".tex"), "w", encoding="utf-8") as fh:
        fh.write(body)


def year_of(t):
    return t.astype("datetime64[s]").astype("datetime64[Y]").astype(int) + 1970


def month_of(t):
    return t.astype("datetime64[s]").astype("datetime64[M]").astype(int) % 12 + 1


def eps2(h, n):
    return h / (n - 1)


def sec(s):
    return int(np.datetime64(s).astype("datetime64[s]").astype(int))


BASELINE = (sec("2021-09-01"), sec("2025-09-01"))   # four academic years with keys, before the bonus scheme
AY2526 = (sec("2025-09-01"), sec("2026-09-01"))     # academic year of the bonus scheme


# ---------------------------------------------------------------- content metadata
TYPE_LABEL = {
    "SimpleClickableQuestion": "Clickable image",
    "KeyboardQuestion": "Symbolic (keyboard)",
    "MultipleChoiceQuestion": "Multiple choice",
    "EnergyBalanceQuestionUpdated": "Energy balance",
    "DiagramQuestion": "Diagram sketch",
    "FreebodyDiagramQuestion": "Free-body diagram",
    "PVDiagramQuestion": "p-v diagram",
}
qbase = table(DATA, "legacy_QuestionBase")
subtopics = {r["Id"]: r for r in table(DATA, "legacy_Subtopics")}
topics = {r["Id"]: r for r in table(DATA, "legacy_Topics")}
levels = {r["Id"]: r["Name"] for r in table(DATA, "legacy_LevelsOfDifficulty")}
qinfo = {}
for r in qbase:
    s = subtopics.get(r["SubtopicId"])
    t = topics.get(s["TopicId"]) if s else None
    qinfo[int(r["Id"])] = {
        "code": r["Code"],
        "type": TYPE_LABEL.get(r["Discriminator"], r["Discriminator"]),
        "level": levels.get(r["LevelOfDifficultyId"], "n/a"),
        "topic": (t["Name"].strip() if t else "n/a"),
        "subtopic": (s["Name"].strip() if s else "n/a"),
        "dp": int(r["DataPoolId"]) if r["DataPoolId"] else -1,
        "pdf": bool(r["PDFURL"]),
    }
TOPIC_LABEL = {"Heat Mass Transfer": "General", "Radiation Heat Transfer": "Radiation", "Conduction": "Conduction",
               "Mass Transfer": "Mass transfer", "Convection": "Convection", "Fundamentals": "Fundamentals"}
item_pool = np.full(max(qinfo) + 1, -1, dtype=int)     # data pool of the bank an item belongs to
for q_, v_ in qinfo.items():
    item_pool[q_] = v_["dp"]


def pool_of(q):
    return np.where(q < len(item_pool), item_pool[np.minimum(q, len(item_pool) - 1)], -1)

legacy_ht = [q for q in qinfo.values() if q["dp"] == HT]
R["legacy_bank"] = {
    "by_type": collections.Counter(q["type"] for q in legacy_ht),
    "by_level": collections.Counter(q["level"] for q in legacy_ht),
    "by_topic": collections.Counter(q["topic"] for q in legacy_ht),
}
macro("nLegacyItemsHT", fint(len(legacy_ht)))
macro("pctLegacyItemsWithPdf", fpct(np.mean([q["pdf"] for q in legacy_ht]), 0))
RARE_TYPES = ("Energy balance", "Diagram sketch", "Free-body diagram", "p-v diagram")
bt_ = R["legacy_bank"]["by_type"]
macro("nItemsMCbank", fint(bt_["Multiple choice"]))
macro("nItemsKBbank", fint(bt_["Symbolic (keyboard)"]))
macro("nItemsCIbank", fint(bt_["Clickable image"]))
macro("nItemsRareTypes", fint(sum(bt_[t_] for t_ in RARE_TYPES)))
macro("pctBankConstructive", fpct((bt_["Symbolic (keyboard)"] + bt_["Clickable image"]) / len(legacy_ht), 0))
macro("pctBankMC", fpct(bt_["Multiple choice"] / len(legacy_ht), 0))

# ---------------------------------------------------------------- attempts
A = load_attempts(DATA)
staff_keys = {r["PlayerKey"] for r in table(DATA, "legacy_UserLinkedPlayerKeys") if r["PlayerKey"]}
pnames = A["player_names"]
staff_codes = np.array([i for i, p in enumerate(pnames) if p in staff_keys], dtype=int)
is_staff = np.isin(A["player"], staff_codes)
dp = A["dp"]
macro("nAttemptsAll", fint(len(dp)))
macro("nStaffKeys", fint(len(staff_keys)))

# ---- platform adoption (all teaching pools)
pools = {int(r["Id"]): r["Name"] for r in table(DATA, "legacy_DataPools")}
courses_by_pool = collections.defaultdict(list)
for r in table(DATA, "legacy_Courses"):
    if r["DataPoolId"]:
        courses_by_pool[int(r["DataPoolId"])].append(r["Name"])
years = year_of(A["t"])


def first_attempt_facility(mask):
    """Share of correct first attempts over (key, item) pairs of the keyed attempts in mask."""
    m = mask & (A["player"] >= 0)
    p, q, c = A["player"][m], A["qid"][m], A["correct"][m]
    o = np.lexsort((A["id"][m], A["t"][m], q, p))
    st = np.ones(len(o), dtype=bool)
    st[1:] = (p[o][1:] != p[o][:-1]) | (q[o][1:] != q[o][:-1])
    return float(c[o][st].mean()), int(st.sum())


adoption = []
for p in sorted(set(dp.tolist())):
    if p in TEST_POOLS or p < 0:
        continue
    m = (dp == p) & ~is_staff
    keyed = m & (A["player"] >= 0)
    adoption.append({
        "pool": p, "name": pools.get(p, str(p)), "attempts": int(m.sum()),
        "keys": int(len(np.unique(A["player"][keyed]))), "items": int(len(np.unique(A["qid"][m]))),
        "success": float(A["correct"][m].mean()), "first": int(years[m].min()), "last": int(years[m].max()),
        "p_first": first_attempt_facility(m)[0],
        "by_year": {int(y): int(c) for y, c in zip(*np.unique(years[m], return_counts=True))},
    })
adoption.sort(key=lambda a: -a["attempts"])
R["adoption"] = adoption
macro("nPoolsTeaching", str(len(adoption)))
macro("nAttemptsTeaching", fint(sum(a["attempts"] for a in adoption)))
macro("nAttemptsOtherPools", fint(sum(a["attempts"] for a in adoption if a["pool"] != HT)))

POOL_DESC = {
    2: ("Heat and mass transfer", "RWTH Aachen (WSÜ), Univ.\\ of Twente, public maps"),
    5: ("Thermodynamics", "Engineering Thermodynamics; RWTH Thermodynamik"),
    10: ("Energy \\& heat transfer", "Univ.\\ of Twente (EHT)"),
    6: ("Elasticity theory", "Univ.\\ of Twente"),
    8: ("Continuous assessment", "Escape-room courses (semesters 1--6)"),
    4: ("Fluid mechanics", "Univ.\\ of Twente"),
    16: ("Dynamics (MechQuiz)", "MechQuiz"),
}
lines = []
for a in adoption:
    subject, where = POOL_DESC.get(a["pool"], (tex_escape(a["name"]), ""))
    lines.append(f"{subject} & {where} & {a['first']}--{a['last']} & {fint(a['attempts'])} & "
                 f"{fint(a['keys'])} & {fint(a['items'])} & {100 * a['success']:.0f} & {100 * a['p_first']:.0f} \\\\")
write_table("tab_adoption", "\n".join(lines) + "\n")
by_pool = {a["pool"]: a for a in adoption}
macro("pctFirstThermo", fpct(by_pool[5]["p_first"], 0))
macro("pctFirstPoolHT", fpct(by_pool[HT]["p_first"], 0))
macro("pctCorrectThermo", fpct(by_pool[5]["success"], 0))
other_p1 = [a["p_first"] for a in adoption if a["pool"] != HT and a["attempts"] >= 2000]
macro("pctFirstOtherLow", fpct(min(other_p1), 0))
macro("pctFirstOtherHigh", fpct(max(other_p1), 0))

# ---- Heat Transfer data set
ht = (dp == HT) & ~is_staff
macro("nStaffAttemptsHT", fint(((dp == HT) & is_staff).sum()))
idx = np.nonzero(ht)[0]
t = A["t"][idx]
qid = A["qid"][idx]
cor = A["correct"][idx]
num, den = A["num"][idx], A["den"][idx]
player = A["player"][idx]
ckey = A["ckey"][idx]
ttime = A["ttime"][idx]
aid = A["id"][idx]

# exact duplicates (same key, item, second and outcome) are double submissions
order = np.lexsort((aid, cor, t, qid, player))
dup = np.zeros(len(order), dtype=bool)
same = ((player[order][1:] == player[order][:-1]) & (qid[order][1:] == qid[order][:-1])
        & (t[order][1:] == t[order][:-1]) & (cor[order][1:] == cor[order][:-1]) & (player[order][1:] >= 0))
dup[order[1:][same]] = True
macro("nDuplicatesHT", fint(dup.sum()))
keep = ~dup
t, qid, cor, num, den, player, ckey, ttime, aid = (x[keep] for x in (t, qid, cor, num, den, player, ckey, ttime, aid))
yr = year_of(t)
n_ht = len(t)
macro("nAttemptsHT", fint(n_ht))
macro("nAttemptsHTmillions", f"{n_ht / 1e6:.2f}")
macro("pctCorrectHT", fpct(cor.mean()))
macro("nItemsHT", fint(len(np.unique(qid))))
keyed = player >= 0
macro("pctKeyedHT", fpct(keyed.mean()))
macro("nKeysHT", fint(len(np.unique(player[keyed]))))
macro("pctCustomKeyHT", fpct((ckey >= 0).mean()))
macro("pctWithTimeHT", fpct((~np.isnan(ttime)).mean()))
first_day = t.min().astype("datetime64[s]").astype("datetime64[D]")
last_day = t.max().astype("datetime64[s]").astype("datetime64[D]")
macro("firstDayHT", str(first_day))
macro("lastDayHT", str(last_day))
macro("firstMonthHT", np.datetime_as_string(first_day, unit="M"))
macro("lastMonthHT", np.datetime_as_string(last_day, unit="M"))
burst = (t >= np.datetime64("2021-02-08").astype("datetime64[s]").astype(int)) &         (t < np.datetime64("2021-02-22").astype("datetime64[s]").astype(int))
macro("nBurstAttempts", fint(burst.sum()))
macro("pctBurstOfAll", fpct(burst.mean(), 0))
macro("pctBurstOfTwentyOne", fpct(burst.sum() / (year_of(t) == 2021).sum(), 0))
macro("firstKeyedMonth", np.datetime_as_string(t[player >= 0].min().astype("datetime64[s]").astype("datetime64[M]")))
macro("firstTimedMonth", np.datetime_as_string(t[~np.isnan(ttime)].min().astype("datetime64[s]").astype("datetime64[M]")))
macro("pctKeyedAfterBurst", fpct((player[t >= np.datetime64("2021-10-01").astype("datetime64[s]").astype(int)] >= 0).mean(), 1))
# items of other banks that heat-transfer series embedded (logged under the heat-transfer pool)
qpool = pool_of(qid)
bank = qpool == HT
macro("nItemsBankPlayed", fint(len(np.unique(qid[bank]))))
macro("nItemsForeign", fint(len(np.unique(qid[~bank]))))
macro("nItemsForeignThermo", fint(len(np.unique(qid[qpool == 5]))))
macro("nAttemptsForeign", fint((~bank).sum()))
macro("pctAttemptsForeign", fpct((~bank).mean(), 1))
assert (qpool >= 0).all(), "attempt on an item without bank metadata"
uq_ht, inv_ht = np.unique(qid, return_inverse=True)
rare_att = np.array([qinfo[int(x)]["type"] in RARE_TYPES for x in uq_ht])[inv_ht] & bank
macro("nAttemptsRareTypes", fint(rare_att.sum()))
macro("nItemsRareTypesPlayed", fint(len(np.unique(qid[rare_att]))))

# browser keys versus learners: custom keys (entered by learners) seen with several browser keys and vice versa
ck_m = (ckey >= 0) & keyed
ck_pairs = np.unique(ckey[ck_m].astype(np.int64) * 10**7 + player[ck_m])
ck_of, pl_of = ck_pairs // 10**7, ck_pairs % 10**7
ck_att = np.bincount(ckey[ck_m])
busy = np.nonzero(ck_att >= 20)[0]
keys_per_ck = np.bincount(ck_of)[busy]
macro("nCustomKeysBusy", fint(len(busy)))
macro("medianBrowserKeysPerCustom", fint(np.median(keys_per_ck)))
macro("meanBrowserKeysPerCustom", fnum(keys_per_ck.mean(), 1))
macro("pctCustomKeysSeveralBrowsers", fpct((keys_per_ck >= 2).mean(), 0))
ck_per_pl = np.bincount(pl_of.astype(int))
ck_per_pl = ck_per_pl[ck_per_pl > 0]
macro("pctBrowserKeysSeveralCustom", fpct((ck_per_pl >= 2).mean(), 0))

per_year = []
for y in sorted(set(yr.tolist())):
    m = yr == y
    km = m & keyed
    per_year.append({"year": int(y), "attempts": int(m.sum()), "keys": int(len(np.unique(player[km]))),
                     "keyed": float(km.sum() / m.sum()), "success": float(cor[m].mean()),
                     "items": int(len(np.unique(qid[m]))), "with_time": float((~np.isnan(ttime[m])).mean())})
R["per_year"] = per_year
for e in per_year:
    word = {2020: "Twenty", 2021: "TwentyOne", 2022: "TwentyTwo", 2023: "TwentyThree", 2024: "TwentyFour",
            2025: "TwentyFive", 2026: "TwentySix"}[e["year"]]
    macro(f"nAttemptsYear{word}", fint(e["attempts"]))
    macro(f"nKeysYear{word}", fint(e["keys"]))

# ---- temporal rhythm (RQ1)
day = t // DAY
week = (day + 3) // 7                      # Monday-based weeks (1970-01-01 was a Thursday)
wk, wc = np.unique(week, return_counts=True)
R["weekly"] = {"week_start_day": (wk * 7 - 3).tolist(), "attempts": wc.tolist()}
months = t.astype("datetime64[s]").astype("datetime64[M]")
mk, mc = np.unique(months, return_counts=True)
R["monthly"] = {"month": [str(m) for m in mk], "attempts": mc.tolist()}
# baseline = academic years 2021/22-2024/25 (keyed, before the bonus scheme); 2025/26 is reported separately
base = (t >= BASELINE[0]) & (t < BASELINE[1])
ay = (t >= AY2526[0]) & (t < AY2526[1])
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
          "November", "December"]
R["month_of_year_share"] = {}
for m_, name in ((base, ""), (ay, "Ay")):
    moy_counts = np.bincount(month_of(t[m_]), minlength=13)[1:]
    tot_m = moy_counts.sum()
    R["month_of_year_share"]["baseline" if not name else "ay2526"] = (moy_counts / tot_m).tolist()
    macro(f"pctSpringMonths{name}", fpct(moy_counts[[1, 2]].sum() / tot_m, 0))            # Feb-Mar
    macro(f"pctLectureMonths{name}", fpct(moy_counts[[9, 10, 11, 0]].sum() / tot_m, 0))    # Oct-Jan
    macro(f"pctSummerMonths{name}", fpct(moy_counts[3:9].sum() / tot_m, 0))               # Apr-Sep
    macro(f"pctAugSep{name}", fpct(moy_counts[[7, 8]].sum() / tot_m, 1))
    macro(f"peakMonthName{name}", MONTHS[int(np.argmax(moy_counts))])
    macro(f"pctPeakMonth{name}", fpct(moy_counts.max() / tot_m, 0))
macro("nAttemptsBaselineMean", fint(base.sum() / 4))
macro("nAttemptsAyTwentyFive", fint(ay.sum()))
macro("ratioAyBaseline", fnum(ay.sum() / (base.sum() / 4), 1))
nov = month_of(t) == 11
macro("pctNovemberBaseline", fpct((nov & base).sum() / base.sum(), 0))
macro("pctNovemberAy", fpct((nov & ay).sum() / ay.sum(), 0))
# hour/weekday profile from the keyed period only (the Feb-2021 burst would dominate otherwise)
hour_all = (t % DAY) // 3600
wday_all = (day + 3) % 7                    # 0 = Monday
for m_, name in ((base, ""), (ay, "Ay")):
    heat = np.zeros((7, 24), dtype=int)
    np.add.at(heat, (wday_all[m_], hour_all[m_]), 1)
    R["hour_weekday" if not name else "hour_weekday_2526"] = heat.tolist()
    macro(f"pctWeekend{name}", fpct(heat[5:].sum() / heat.sum()))
    macro(f"pctEvening{name}", fpct(heat[:, 18:24].sum() / heat.sum()))
    macro(f"pctNight{name}", fpct(heat[:, 0:6].sum() / heat.sum()))
    macro(f"peakHour{name}", str(int(np.argmax(heat.sum(axis=0)))))
macro("maxWeeklyAttempts", fint(wc.max()))
wk_post = wk >= (np.datetime64("2021-09-01").astype("datetime64[D]").astype(int) + 3) // 7
top_post = wk[wk_post][np.argmax(wc[wk_post])]
macro("maxWeeklyAttemptsPost", fint(wc[wk_post].max()))
macro("maxWeekPostStart", str(np.datetime64(int(top_post * 7 - 3), "D")))
nov25 = (months == np.datetime64("2025-11"))
macro("nAttemptsNovTwentyFive", fint(nov25.sum()))
macro("medianWeeklyAttempts", fint(np.median(wc)))

# ---- engagement per browser key (RQ1)
kp = player[keyed]
kt = t[keyed]
counts = np.bincount(kp)
counts = counts[counts > 0]
R["attempts_per_key"] = counts.tolist()
macro("medianAttemptsPerKey", fint(np.median(counts)))
macro("meanAttemptsPerKey", fnum(counts.mean(), 0))
macro("pNinetyAttemptsPerKey", fint(np.percentile(counts, 90)))
srt = np.sort(counts)[::-1]
top10 = srt[: max(1, len(srt) // 10)].sum() / srt.sum()
macro("pctAttemptsTopTenKeys", fpct(top10, 0))
lor = np.cumsum(np.sort(counts)) / counts.sum()
gini = 1 - 2 * lor.mean() + 1 / len(counts)
macro("giniAttempts", fnum(gini))
pd_pairs = np.unique(kp.astype(np.int64) * 100000 + (kt // DAY - kt.min() // DAY))
active_days = np.bincount((pd_pairs // 100000).astype(int))
active_days = active_days[active_days > 0]
R["active_days_per_key"] = active_days.tolist()
macro("medianActiveDays", fint(np.median(active_days)))
macro("pctKeysOneDay", fpct((active_days == 1).mean(), 0))
macro("pctKeysFivePlusDays", fpct((active_days >= 5).mean(), 0))
o = np.lexsort((kt, kp))
sp, st_ = kp[o], kt[o]
first_t = np.full(sp.max() + 1, np.iinfo(np.int64).max)
last_t = np.zeros(sp.max() + 1, dtype=np.int64)
np.minimum.at(first_t, sp, st_)
np.maximum.at(last_t, sp, st_)
present = np.bincount(sp) > 0
span = (last_t - first_t)[present] / DAY
macro("pctKeysSpanMonth", fpct((span >= 30).mean(), 0))
new_sess = np.ones(len(sp), dtype=bool)
new_sess[1:] = (sp[1:] != sp[:-1]) | (st_[1:] - st_[:-1] > SESSION_GAP)
sess_id = np.cumsum(new_sess) - 1
sess_n = np.bincount(sess_id)
sess_start = st_[new_sess]
sess_end = np.zeros(len(sess_n), dtype=np.int64)
np.maximum.at(sess_end, sess_id, st_)
sess_dur = sess_end - sess_start
R["session_attempts"] = np.bincount(np.minimum(sess_n, 100)).tolist()
macro("nSessions", fint(len(sess_n)))
macro("medianSessionAttempts", fint(np.median(sess_n)))
macro("meanSessionAttempts", fnum(sess_n.mean(), 1))
macro("medianSessionMinutes", fnum(np.median(sess_dur[sess_n > 1]) / 60, 1))
macro("pNinetySessionMinutes", fnum(np.percentile(sess_dur[sess_n > 1], 90) / 60, 0))
macro("medianSessionsPerKey", fint(np.median(np.bincount(sp[new_sess])[present])))

# ---------------------------------------------------------------- item analysis (RQ2)
ko = np.nonzero(keyed & bank)[0]                  # keyed attempts on items of the heat-transfer bank
macro("nKeyedAttemptsBank", fint(len(ko)))
o = ko[np.lexsort((aid[ko], t[ko], qid[ko], player[ko]))]
P, Q, C, T, TT = player[o], qid[o], cor[o], t[o], ttime[o]
NUM, DEN = num[o], den[o]
start = np.ones(len(o), dtype=bool)
start[1:] = (P[1:] != P[:-1]) | (Q[1:] != Q[:-1])
pair = np.cumsum(start) - 1
pair_start = np.nonzero(start)[0]
k = np.arange(len(o)) - pair_start[pair]          # attempt index within (key, item)
n_pairs = len(pair_start)
macro("nPairs", fint(n_pairs))
pair_len = np.bincount(pair)
macro("meanAttemptsPerPair", fnum(pair_len.mean(), 2))
macro("pctPairsSingleAttempt", fpct((pair_len == 1).mean(), 0))
first = k == 0
pair_first_correct = C[first]
pair_ever = np.maximum.reduceat(C.astype(int), pair_start).astype(bool)
macro("pctFirstAttemptCorrect", fpct(pair_first_correct.mean()))
macro("pctEventuallyCorrect", fpct(pair_ever.mean()))
wrong_first = ~pair_first_correct
retried = wrong_first & (pair_len > 1)
macro("pctRetryAfterWrong", fpct(retried.sum() / wrong_first.sum(), 0))
macro("pctRecoverAfterWrong", fpct(pair_ever[wrong_first].mean(), 0))
macro("pctRecoverGivenRetry", fpct(pair_ever[retried].mean(), 0))
pk = []
for kk in range(8):
    m = k == kk
    pk.append({"k": kk + 1, "n": int(m.sum()), "p": float(C[m].mean())})
R["p_correct_by_attempt"] = pk
# later attempts split by the outcome of the preceding attempt on the same item and by the time since it
prev_c = np.zeros(len(C), dtype=bool)
prev_c[1:] = C[:-1]
gap_prev = np.zeros(len(T), dtype=np.int64)
gap_prev[1:] = T[1:] - T[:-1]
later = ~first
after_wrong, after_right = later & ~prev_c, later & prev_c
quick, next_day = gap_prev < 600, gap_prev >= DAY
second = k == 1
macro("pctSecondAfterCorrect", fpct(prev_c[second].mean(), 0))
macro("pctCorrectAfterWrong", fpct(C[after_wrong].mean(), 0))
macro("pctCorrectAfterRight", fpct(C[after_right].mean(), 0))
macro("pctSecondCorrectAfterWrong", fpct(C[second & ~prev_c].mean(), 0))
macro("pctSecondCorrectAfterRight", fpct(C[second & prev_c].mean(), 0))
macro("pctRetriesQuick", fpct(quick[after_wrong].mean(), 0))
macro("pctAfterWrongQuick", fpct(C[after_wrong & quick].mean(), 0))
macro("pctAfterWrongLaterDay", fpct(C[after_wrong & next_day].mean(), 0))
macro("pctAfterRightLaterDay", fpct(C[after_right & next_day].mean(), 0))
macro("pctReplaysLaterDay", fpct(next_day[after_right].mean(), 0))
R["persistence"] = {"first": float(C[first].mean()), "k": list(range(2, 9)),
                    "after_wrong": [float(C[(k == kk) & ~prev_c].mean()) for kk in range(1, 8)],
                    "after_right": [float(C[(k == kk) & prev_c].mean()) for kk in range(1, 8)],
                    "n_after_wrong": [int(((k == kk) & ~prev_c).sum()) for kk in range(1, 8)],
                    "n_after_right": [int(((k == kk) & prev_c).sum()) for kk in range(1, 8)],
                    "after_wrong_quick": float(C[after_wrong & quick].mean()),
                    "after_wrong_later_day": float(C[after_wrong & next_day].mean()),
                    "after_right_later_day": float(C[after_right & next_day].mean())}
# by question type (only the three types with enough data)
uq_, inv_ = np.unique(Q, return_inverse=True)
q_type = np.array([qinfo[int(x)]["type"] for x in uq_])[inv_]
for typ, name in (("Multiple choice", "MC"), ("Symbolic (keyboard)", "KB"), ("Clickable image", "CI")):
    mt_ = q_type == typ
    macro(f"pctAfterWrong{name}", fpct(C[after_wrong & mt_].mean(), 0))
    macro(f"pctAfterWrongLaterDay{name}", fpct(C[after_wrong & next_day & mt_].mean(), 0))
# attempts needed until first success (pairs that succeed)
first_success_k = np.full(n_pairs, -1)
cs = np.nonzero(C)[0]
cs_pairs, cs_first = np.unique(pair[cs], return_index=True)
first_success_k[cs_pairs] = k[cs][cs_first]
fsk = first_success_k[first_success_k >= 0] + 1
R["attempts_to_success"] = np.bincount(np.minimum(fsk, 10)).tolist()
macro("pctSuccessFirstTry", fpct((fsk == 1).mean(), 0))

# time on task
valid_t = ~np.isnan(TT) & (TT <= IDLE_CAP) & (TT >= 0)
macro("pctTimesIdle", fpct((TT[~np.isnan(TT)] > IDLE_CAP).mean(), 1))
macro("medianTimeFirst", fint(np.median(TT[valid_t & first])))
macro("medianTimeFirstCorrect", fint(np.median(TT[valid_t & first & C])))
macro("medianTimeFirstWrong", fint(np.median(TT[valid_t & first & ~C])))
macro("medianTimeRetry", fint(np.median(TT[valid_t & ~first])))
rapid = valid_t & (TT < 5)
macro("pctRapidFirst", fpct(rapid[first].sum() / (valid_t & first).sum(), 0))
macro("pctRapidRetry", fpct(rapid[~first].sum() / (valid_t & ~first).sum(), 0))
macro("pctCorrectRapidRetry", fpct(C[rapid & ~first].mean(), 0))
macro("pctCorrectSlowRetry", fpct(C[valid_t & ~first & (TT >= 5)].mean(), 0))
R["time_first_correct"] = np.percentile(TT[valid_t & first & C], np.arange(0, 101)).tolist()
R["time_first_wrong"] = np.percentile(TT[valid_t & first & ~C], np.arange(0, 101)).tolist()

# partial credit (multi-part items)
multi = DEN > 1
macro("pctMultiPart", fpct(multi.mean(), 0))
partial = multi & ~C & (NUM > 0) & (NUM < DEN)
macro("pctPartialAmongWrongMulti", fpct(partial.sum() / (multi & ~C).sum(), 0))

# per-item statistics
items = {}
uq = np.unique(Q)
fq = Q[first]
n_first = np.bincount(fq)
s_first = np.bincount(fq, weights=pair_first_correct.astype(float))
pq = Q[pair_start]
s_ever = np.bincount(pq, weights=pair_ever.astype(float))
n_all = np.bincount(Q)
s_all = np.bincount(Q, weights=C.astype(float))
ot = np.argsort(Q[valid_t & first], kind="stable")
tq = Q[valid_t & first][ot]
tv = TT[valid_t & first][ot]
bounds = np.searchsorted(tq, uq)
bounds_end = np.searchsorted(tq, uq, side="right")
for i, q in enumerate(uq):
    info = qinfo.get(int(q), {"code": f"#{q}", "type": "Deleted item", "level": "n/a", "topic": "n/a",
                              "subtopic": "n/a", "pdf": False})
    times = tv[bounds[i]:bounds_end[i]]
    items[int(q)] = {**info, "n_first": int(n_first[q]), "n_all": int(n_all[q]),
                     "p_first": float(s_first[q] / n_first[q]) if n_first[q] else math.nan,
                     "p_all": float(s_all[q] / n_all[q]), "p_ever": float(s_ever[q] / n_first[q]) if n_first[q] else math.nan,
                     "attempts_per_pair": float(n_all[q] / n_first[q]) if n_first[q] else math.nan,
                     "median_time": float(np.median(times)) if len(times) >= 10 else math.nan}

# corrected item-rest correlation (keys with at least 20 different items)
fp_ = P[first]
fc = pair_first_correct.astype(float)
n_key = np.bincount(fp_)
s_key = np.bincount(fp_, weights=fc)
elig = n_key[fp_] >= 20
rest = (s_key[fp_] - fc) / np.maximum(n_key[fp_] - 1, 1)
x, y, qq = fc[elig], rest[elig], fq[elig]
sn = np.bincount(qq)
sx, sy = np.bincount(qq, x), np.bincount(qq, y)
sxx, syy, sxy = np.bincount(qq, x * x), np.bincount(qq, y * y), np.bincount(qq, x * y)
with np.errstate(invalid="ignore", divide="ignore"):
    cov = sxy / sn - (sx / sn) * (sy / sn)
    r_ir = cov / np.sqrt((sxx / sn - (sx / sn) ** 2) * (syy / sn - (sy / sn) ** 2))
for q in items:
    items[q]["r_ir"] = float(r_ir[q]) if q < len(sn) and sn[q] >= 50 and np.isfinite(r_ir[q]) else math.nan
macro("nKeysTwentyItems", fint((n_key >= 20).sum()))

MIN_N = 30
analysed = {q: v for q, v in items.items() if v["n_first"] >= MIN_N}
macro("minFirstAttempts", str(MIN_N))
macro("nItemsAnalysed", fint(len(analysed)))
macro("pctAttemptsAnalysedItems", fpct(sum(v["n_all"] for v in analysed.values()) / len(Q), 1))
pf = np.array([v["p_first"] for v in analysed.values()])
macro("medianItemFacility", fpct(np.median(pf), 0))
macro("iqrItemFacilityLow", fpct(np.percentile(pf, 25), 0))
macro("iqrItemFacilityHigh", fpct(np.percentile(pf, 75), 0))
macro("nItemsBelowThirty", fint((pf < 0.3).sum()))
macro("nItemsAboveNinety", fint((pf > 0.9).sum()))
rir = np.array([v["r_ir"] for v in analysed.values()])
rir = rir[np.isfinite(rir)]
macro("nItemsWithRir", fint(len(rir)))
macro("medianRir", fnum(np.median(rir)))
macro("pctRirBelowTwo", fpct((rir < 0.2).mean(), 0))
macro("pctRirAboveThree", fpct((rir >= 0.3).mean(), 0))
macro("nRirNegative", fint((rir < 0).sum()))
R["r_ir"] = rir.tolist()
tm = np.array([(v["median_time"], v["p_first"]) for v in analysed.values() if np.isfinite(v["median_time"])])
rho, pval = stats.spearmanr(tm[:, 0], tm[:, 1])
macro("rhoTimeFacility", fnum(rho))
macro("pTimeFacility", fp(pval))

# by type, level, topic
def group_stats(key, min_items=3):
    groups = collections.defaultdict(list)
    for v in analysed.values():
        groups[v[key]].append(v)
    out = {}
    for g, vs in groups.items():
        p1 = np.array([v["p_first"] for v in vs])
        pe = np.array([v["p_ever"] for v in vs])
        mt = np.array([v["median_time"] for v in vs if np.isfinite(v["median_time"])])
        ri = np.array([v["r_ir"] for v in vs if np.isfinite(v["r_ir"])])
        app = np.array([v["attempts_per_pair"] for v in vs])
        out[g] = {"items": len(vs), "attempts": int(sum(v["n_all"] for v in vs)),
                  "p_first_median": float(np.median(p1)), "p_first_q1": float(np.percentile(p1, 25)),
                  "p_first_q3": float(np.percentile(p1, 75)), "p_ever_median": float(np.median(pe)),
                  "time_median": float(np.median(mt)) if len(mt) else math.nan,
                  "r_ir_median": float(np.median(ri)) if len(ri) else math.nan,
                  "attempts_per_pair": float(np.median(app)), "p_first_all": p1.tolist()}
    big = [np.array(o["p_first_all"]) for g, o in out.items() if o["items"] >= min_items and g not in ("n/a", "Deleted item")]
    h, p = stats.kruskal(*big)
    n = sum(len(b) for b in big)
    return out, h, p, eps2(h, n), len(big), n


by_type, h, p, e2, kg, kn = group_stats("type")
R["by_type"] = by_type
macro("kwTypeH", fnum(h, 1))
macro("kwTypeP", fp(p))
macro("kwTypeEps", fnum(e2))
macro("kwTypeDf", str(kg - 1))
by_level, h, p, e2, kg, kn = group_stats("level")
R["by_level"] = by_level
macro("kwLevelH", fnum(h, 1))
macro("kwLevelP", fp(p))
macro("kwLevelEps", fnum(e2))
lv = [(v["level"], v["p_first"]) for v in analysed.values() if v["level"] in ("Easy", "Medium", "Hard")]
rho, pval = stats.spearmanr([{"Easy": 1, "Medium": 2, "Hard": 3}[a] for a, _ in lv], [b for _, b in lv])
macro("rhoLevelFacility", fnum(rho))
macro("pLevelFacility", fp(pval))
macro("nItemsLabelled", fint(len(lv)))
for lvl in ("Easy", "Medium", "Hard"):
    macro(f"medFacility{lvl}", fpct(by_level[lvl]["p_first_median"], 0))
    macro(f"nItems{lvl}", fint(by_level[lvl]["items"]))
# label disagreement: "Easy" items below the "Hard" median and vice versa
hard_med = by_level["Hard"]["p_first_median"]
easy_med = by_level["Easy"]["p_first_median"]
easy_below = np.mean([b < hard_med for a, b in lv if a == "Easy"])
hard_above = np.mean([b > easy_med for a, b in lv if a == "Hard"])
macro("pctEasyBelowHardMedian", fpct(easy_below, 0))
macro("pctHardAboveEasyMedian", fpct(hard_above, 0))
by_topic, h, p, e2, kg, kn = group_stats("topic")
R["by_topic"] = by_topic
macro("kwTopicH", fnum(h, 1))
macro("kwTopicP", fp(p))
macro("kwTopicEps", fnum(e2))

TYPE_ORDER = ["Multiple choice", "Symbolic (keyboard)", "Clickable image", "Energy balance", "Diagram sketch",
              "Free-body diagram", "p-v diagram", "Deleted item"]
for g, name in (("Multiple choice", "MC"), ("Symbolic (keyboard)", "KB"), ("Clickable image", "CI"),
                ("Energy balance", "EB"), ("Diagram sketch", "DS")):
    if g in by_type:
        macro(f"medFacility{name}", fpct(by_type[g]["p_first_median"], 0))
        macro(f"nItems{name}", fint(by_type[g]["items"]))
        macro(f"medTime{name}", fint(by_type[g]["time_median"]))

# hardest items with substantial use
hard = sorted([v for v in analysed.values() if v["n_first"] >= 300 and v["type"] != "Deleted item"],
              key=lambda v: v["p_first"])[:12]
lines = []
for v in hard:
    tm_ = "--" if not np.isfinite(v["median_time"]) else f"{v['median_time']:.0f}"
    short_type = {"Symbolic (keyboard)": "Symbolic", "Multiple choice": "MC", "Clickable image": "Clickable"}
    lines.append(f"{tex_escape(v['code'])} & {short_type.get(v['type'], v['type'])} & "
                 f"{TOPIC_LABEL.get(v['topic'], tex_escape(v['topic']))} & "
                 f"{v['level']} & {fint(v['n_first'])} & {100 * v['p_first']:.0f} & {100 * v['p_ever']:.0f} & {tm_} \\\\")
write_table("tab_hardest", "\n".join(lines) + "\n")
macro("pctPairsEventuallyPooled", fpct(pair_ever.mean(), 0))


# ---------------------------------------------------------------- Rasch model of first attempts (keys x items)
def rasch_mml(pp, ii, yy, n_p, n_i, nodes=21, cycles=200, tol=1e-6, prior_sd=3.0):
    """Rasch model by marginal maximum likelihood (EM; Bock & Aitkin 1981) with a normal ability distribution.

    pp, ii: person and item indices, yy: 0/1 responses. A weak N(0, prior_sd^2) prior keeps the difficulty of items
    without any correct (or wrong) first attempt finite. The EM iterations are accelerated with SQUAREM.
    Returns the item difficulties (mean 0), the mean and SD of the ability distribution, every person's posterior mean
    (EAP) and posterior SD, and the number of SQUAREM cycles.
    """
    x, w = np.polynomial.hermite_e.hermegauss(nodes)
    logw = np.log(w / w.sum())
    y = yy.astype(float)
    tau2 = prior_sd ** 2

    def posterior(b, mu, sigma):
        theta = mu + sigma * x
        L = np.tile(logw, (n_p, 1))
        for qn in range(nodes):
            eta = theta[qn] - b[ii]
            L[:, qn] += np.bincount(pp, weights=y * eta - np.logaddexp(0, eta), minlength=n_p)
        mx = L.max(1, keepdims=True)
        W = np.exp(L - mx)
        s = W.sum(1, keepdims=True)
        objective = float((mx[:, 0] + np.log(s[:, 0])).sum()) - float((b ** 2).sum()) / (2 * tau2)
        return theta, W / s, objective

    def em(par):
        b, mu, sigma = par[:n_i], par[n_i], math.exp(par[n_i + 1])
        theta, W, objective = posterior(b, mu, sigma)
        g, h = np.zeros(n_i), np.zeros(n_i)
        for qn in range(nodes):
            p_ = 1 / (1 + np.exp(-(theta[qn] - b[ii])))
            wq = W[pp, qn]
            g += np.bincount(ii, weights=wq * (y - p_), minlength=n_i)
            h += np.bincount(ii, weights=wq * p_ * (1 - p_), minlength=n_i)
        b = b - (g + b / tau2) / (h + 1 / tau2)       # Newton step of the penalised M-step
        m1 = W @ theta
        mu = float(m1.mean())
        sigma = math.sqrt(max(float((W @ theta ** 2).mean()) - mu ** 2, 1e-6))
        shift = b.mean()                               # identification: mean item difficulty 0
        return np.r_[b - shift, mu - shift, math.log(sigma)], objective

    par = np.r_[np.zeros(n_i), 0.0, 0.0]
    for cycle in range(cycles):                        # SQUAREM (Varadhan & Roland 2008) with a fallback to plain EM
        p1, obj = em(par)
        p2, _ = em(p1)
        r, v = p1 - par, p2 - 2 * p1 + par
        alpha = min(-1.0, -np.linalg.norm(r) / max(np.linalg.norm(v), 1e-12))
        p3, obj3 = em(par - 2 * alpha * r + alpha ** 2 * v)
        new = p3 if obj3 >= obj - 1e-6 else p2
        step = np.abs(new - par).max()
        par = new
        if step < tol:
            break
    b, mu, sigma = par[:n_i], par[n_i], math.exp(par[n_i + 1])
    theta, W, _ = posterior(b, mu, sigma)
    eap = W @ theta
    return b, mu, sigma, eap, np.sqrt(np.maximum(W @ theta ** 2 - eap ** 2, 0)), cycle + 1


r_items = sorted(analysed)
r_index = {q: i for i, q in enumerate(r_items)}
in_r = np.isin(fq, r_items)
r_keys, r_pp = np.unique(fp_[in_r], return_inverse=True)
r_ii = np.array([r_index[int(q)] for q in fq[in_r]])
r_y = pair_first_correct[in_r]
b_r, mu_r, sigma_r, eap_r, psd_r, n_iter = rasch_mml(r_pp, r_ii, r_y, len(r_keys), len(r_items))
print(f"Rasch MML: {n_iter} SQUAREM cycles, sigma {sigma_r:.2f}")
macro("raschCycles", str(n_iter))
r_n = np.bincount(r_ii, minlength=len(r_items))
r_s = np.bincount(r_ii, weights=r_y.astype(float), minlength=len(r_items))
macro("nRaschExtreme", fint(((r_s == 0) | (r_s == r_n)).sum()))
for q, i in r_index.items():
    analysed[q]["b"] = float(b_r[i])
    items[q]["b"] = float(b_r[i])
macro("nRaschItems", fint(len(r_items)))
macro("nRaschKeys", fint(len(r_keys)))
macro("nRaschResponses", fint(in_r.sum()))
macro("raschSigma", fnum(sigma_r))
rb = np.array([analysed[q]["b"] for q in r_items])
rp = np.array([analysed[q]["p_first"] for q in r_items])
rho, _ = stats.spearmanr(rb, rp)
macro("rhoRaschFacility", fnum(rho))
# do the items differ in who attempts them? mean ability (EAP) of an item's respondents vs its facility
resp_ability = np.bincount(r_ii, weights=eap_r[r_pp], minlength=len(r_items)) / np.bincount(r_ii, minlength=len(r_items))
rho, pval = stats.spearmanr(resp_ability, rp)
macro("rhoItemAbility", fnum(rho))
macro("pItemAbility", fp(pval))
macro("sdRespondentAbility", fnum(resp_ability.std(ddof=1)))
r_type = np.array([analysed[q]["type"] for q in r_items])
groups_b = [rb[r_type == g] for g in ("Multiple choice", "Symbolic (keyboard)", "Clickable image")]
h, p = stats.kruskal(*groups_b)
macro("kwTypeRaschH", fnum(h, 1))
macro("kwTypeRaschP", fp(p))
macro("kwTypeRaschEps", fnum(eps2(h, sum(len(g_) for g_ in groups_b))))
for g_, name in zip(groups_b, ("MC", "KB", "CI")):
    macro(f"medRasch{name}", fnum(np.median(g_)))
lvl_b = [(analysed[q]["level"], analysed[q]["b"]) for q in r_items if analysed[q]["level"] in ("Easy", "Medium", "Hard")]
rho, pval = stats.spearmanr([{"Easy": 1, "Medium": 2, "Hard": 3}[a] for a, _ in lvl_b], [b_ for _, b_ in lvl_b])
macro("rhoLevelRasch", fnum(rho))
macro("pLevelRasch", fp(pval))
h, p = stats.kruskal(*[[b_ for a, b_ in lvl_b if a == lv] for lv in ("Easy", "Medium", "Hard")])
macro("kwLevelRaschEps", fnum(eps2(h, len(lvl_b))))
lines = []
for g in TYPE_ORDER:
    if g not in by_type:
        continue
    o_ = by_type[g]
    tm_ = "--" if not np.isfinite(o_["time_median"]) else f"{o_['time_median']:.0f}"
    ri_ = "--" if not np.isfinite(o_["r_ir_median"]) else f"{o_['r_ir_median']:.2f}"
    bb_ = rb[r_type == g]
    lines.append(f"{g} & {o_['items']} & {fint(o_['attempts'])} & {100 * o_['p_first_median']:.0f} "
                 f"({100 * o_['p_first_q1']:.0f}--{100 * o_['p_first_q3']:.0f}) & {100 * o_['p_ever_median']:.0f} & "
                 f"{o_['attempts_per_pair']:.2f} & {tm_} & {ri_} & {np.median(bb_):.2f} \\\\")
write_table("tab_types", "\n".join(lines) + "\n")
R["rasch"] = {"mu": mu_r, "sigma": sigma_r, "iterations": n_iter,
              "b_by_type": {g: rb[r_type == g].tolist() for g in set(r_type.tolist())}}
json.dump({"b": {str(q): float(b_r[i]) for q, i in r_index.items()}, "mu": mu_r, "sigma": sigma_r},
          open(os.path.join(DATA, "rasch_items.json"), "w", encoding="utf-8"))

R["items"] = [{"type": v["type"], "level": v["level"], "topic": v["topic"], "p_first": v["p_first"],
               "p_ever": v["p_ever"], "median_time": v["median_time"], "n_first": v["n_first"], "r_ir": v["r_ir"],
               "b": v.get("b", math.nan)}
              for v in analysed.values()]

# ---------------------------------------------------------------- worked-solution sheets
ht_items = set(np.unique(qid).tolist())
pdf_rows = [r for r in rows(DATA, "legacy_QuestionPDFStatistic")
            if r["DataPoolId"] == str(HT) or (not r["DataPoolId"] and int(r["QuestionId"]) in ht_items)]
pidx = {name: i for i, name in enumerate(pnames)}
pdf_t = to_seconds([r["DateCreated"] for r in pdf_rows])
pdf_p = np.array([pidx.get(r["Player"], -1) for r in pdf_rows])
pdf_q = np.array([int(r["QuestionId"]) for r in pdf_rows])
pdf_c = np.array([r["Correct"] == "true" for r in pdf_rows])
pdf_keep = ~np.isin(pdf_p, staff_codes)
pdf_t, pdf_p, pdf_q, pdf_c = pdf_t[pdf_keep], pdf_p[pdf_keep], pdf_q[pdf_keep], pdf_c[pdf_keep]
macro("nPdfOpens", fint(len(pdf_t)))
macro("pctPdfAfterWrong", fpct((~pdf_c).mean(), 0))
macro("nPdfOpensPerThousand", fnum(1000 * len(pdf_t) / n_ht, 0))
pdf_by_pair = collections.defaultdict(list)
for tt_, pp_, qq_ in zip(pdf_t, pdf_p, pdf_q):
    if pp_ >= 0:
        pdf_by_pair[(int(pp_), int(qq_))].append(int(tt_))
for v in pdf_by_pair.values():
    v.sort()
# for every wrong attempt that is followed by another attempt on the same item:
# was the worked solution opened in between, and was the next attempt correct?
nxt_with, nxt_without = [], []
gap_with, gap_without = [], []
pair_end = np.r_[pair_start[1:], len(o)]
wrong_rows = np.nonzero(~C & (k < pair_len[pair] - 1))[0]
opened_any_after_wrong_first = 0
wf_pairs = np.nonzero(wrong_first)[0]
for pr in wf_pairs:
    opens = pdf_by_pair.get((int(P[pair_start[pr]]), int(Q[pair_start[pr]])))
    if opens and opens[-1] >= T[pair_start[pr]]:
        opened_any_after_wrong_first += 1
macro("pctWrongFirstOpenedPdf", fpct(opened_any_after_wrong_first / len(wf_pairs), 0))
for i in wrong_rows:
    opens = pdf_by_pair.get((int(P[i]), int(Q[i])))
    t0, t1 = T[i], T[i + 1]
    opened = False
    if opens:
        j = np.searchsorted(opens, t0)
        opened = j < len(opens) and opens[j] <= t1
    (nxt_with if opened else nxt_without).append(C[i + 1])
    (gap_with if opened else gap_without).append(t1 - t0)
nxt_with, nxt_without = np.array(nxt_with), np.array(nxt_without)
macro("nRetriesWithPdf", fint(len(nxt_with)))
macro("nRetriesWithoutPdf", fint(len(nxt_without)))
macro("pctNextCorrectWithPdf", fpct(nxt_with.mean(), 0))
macro("pctNextCorrectWithoutPdf", fpct(nxt_without.mean(), 0))
macro("medianGapWithPdf", fint(np.median(gap_with)))
macro("medianGapWithoutPdf", fint(np.median(gap_without)))
ct = np.array([[nxt_with.sum(), len(nxt_with) - nxt_with.sum()], [nxt_without.sum(), len(nxt_without) - nxt_without.sum()]])
chi2, pchi, _, _ = stats.chi2_contingency(ct)
odds = (ct[0, 0] * ct[1, 1]) / (ct[0, 1] * ct[1, 0])
macro("oddsPdf", fnum(odds))
macro("chiPdfP", fp(pchi))
R["pdf_retry"] = {"with": float(nxt_with.mean()), "without": float(nxt_without.mean()),
                  "n_with": int(len(nxt_with)), "n_without": int(len(nxt_without))}
pdf_year = year_of(pdf_t)
R["pdf_per_year"] = {int(y): int(c) for y, c in zip(*np.unique(pdf_year, return_counts=True))}

# ---------------------------------------------------------------- learning-path materials and series
maps = {r["Id"]: r for r in table(DATA, "legacy_CourseMap")}
courses = {r["Id"]: r for r in table(DATA, "legacy_Courses")}
elements = {r["Id"]: r for r in table(DATA, "legacy_CourseMapElement")}
series_pool = {r["Id"]: r["DataPoolId"] for r in table(DATA, "legacy_QuestionSeries")}


def map_course(map_id):
    m = maps.get(map_id)
    if not m:
        return "unknown"
    c = courses.get(m["CourseId"])
    return c["Name"] if c else "unknown"


def course_group(name):
    n = (name or "").lower()
    if "rwth" in n:
        return "RWTH Aachen"
    if "twente" in n or "utwente" in n or n.startswith("ut"):
        return "University of Twente"
    if "public" in n:
        return "Public maps"
    return "Other"


ht_maps = {k_ for k_, m in maps.items() if m["DataPoolId"] == str(HT)}
macro("nMapsHT", fint(len(ht_maps)))
ht_elements = [e for e in elements.values() if e["MapId"] in ht_maps]
macro("nMapElementsHT", fint(len(ht_elements)))
macro("nMapSeriesElementsHT", fint(sum(bool(e["QuestionSeriesId"]) for e in ht_elements)))
macro("nMapVideoElementsHT", fint(sum(bool(e["ExternalVideoLink"] or e["VideoURL"]) for e in ht_elements)))
macro("nMapPdfElementsHT", fint(sum(bool(e["PDFURL"]) for e in ht_elements)))
mat = collections.Counter()
mat_mobile = collections.Counter()
mat_year = collections.defaultdict(collections.Counter)
for r in rows(DATA, "legacy_CourseMapPDFStatistics"):
    e = elements.get(r["ElementId"])
    if e and e["MapId"] in ht_maps:
        y = int(r["DateCreated"][:4])
        mat["pdf"] += 1
        mat_mobile["pdf"] += r["OnMobile"] == "true"
        mat_year["pdf"][y] += 1
for r in rows(DATA, "legacy_CourseMapLinkStatistics"):
    e = elements.get(r["ElementId"])
    if e and e["MapId"] in ht_maps:
        y = int(r["DateCreated"][:4])
        mat["link"] += 1
        mat_year["link"][y] += 1
macro("nMapPdfOpens", fint(mat["pdf"]))
macro("nMapLinkClicks", fint(mat["link"]))
R["materials_per_year"] = {k_: dict(v) for k_, v in mat_year.items()}
# logging periods of the map statistics (link clicks were only logged from 2025 on)
macro("firstMapPdfMonth", min(r["DateCreated"][:7] for r in rows(DATA, "legacy_CourseMapPDFStatistics")))
macro("firstMapLinkMonth", min(r["DateCreated"][:7] for r in rows(DATA, "legacy_CourseMapLinkStatistics")))

map_by_title = collections.defaultdict(set)
for k_, m in maps.items():
    map_by_title[(m["Title"] or "").strip()].add(k_)
ser = []
for r in rows(DATA, "legacy_QuestionSeriesStatistic"):
    pool = r["DataPoolId"] or series_pool.get(r["SeriesId"], "")
    if pool != str(HT) or r["Player"] in staff_keys:
        continue
    sr = re.match(r"\s*(\d+)\s*/\s*(\d+)", r["SuccessRate"] or "")
    mids = map_by_title.get((r["MapName"] or "").strip(), set())
    group = course_group(map_course(next(iter(mids)))) if mids else ("No map recorded" if not r["MapName"] else "Other")
    ser.append((int(r["DateCreated"][:4]), r["OnMobile"] == "true", int(r["TotalTime"]),
                (int(sr.group(1)) / int(sr.group(2))) if sr and int(sr.group(2)) > 0 else math.nan, group,
                r["SeriesId"], r["Player"], r["DateCreated"]))
ser_y = np.array([s[0] for s in ser])
ser_m = np.array([s[1] for s in ser])
ser_tt = np.array([s[2] for s in ser], dtype=float)
ser_sr = np.array([s[3] for s in ser])
macro("nSeriesRuns", fint(len(ser)))
# Logging defects of series runs found by a month-by-month audit of every field: the device flag is false for every
# run from October 2025 on, and the duration was recorded as zero for about half of the runs from October 2024 to
# March 2025. Device shares therefore use January 2023 to September 2025; durations use runs with a recorded time.
ser_d = np.array([s[7][:7] for s in ser])
mobile_ok = (ser_d >= "2023-01") & (ser_d <= "2025-09")
macro("pctSeriesMobile", fpct(ser_m[mobile_ok].mean(), 0))
macro("nSeriesMobileBroken", fint((ser_d >= "2025-10").sum()))
macro("nSeriesMobileBrokenTrue", fint(ser_m[ser_d >= "2025-10"].sum()))
gap_t = (ser_d >= "2024-10") & (ser_d <= "2025-03")
macro("pctSeriesTimeMissingGap", fpct((ser_tt[gap_t] <= 0).mean(), 0))
macro("pctSeriesTimeMissingElse", fpct((ser_tt[~gap_t] <= 0).mean(), 1))
macro("medianSeriesMinutes", fnum(np.median(ser_tt[(ser_tt > 0) & (ser_tt < 4 * 3600)]) / 60, 1))
okr = np.isfinite(ser_sr)
macro("medianSeriesSuccess", fpct(np.median(ser_sr[okr]), 0))
macro("pctSeriesPerfect", fpct((ser_sr[okr] >= 1).mean(), 0))
R["series_success_hist"] = np.histogram(ser_sr[okr], bins=np.linspace(0, 1, 11))[0].tolist()
R["series_per_year"] = {int(y): {"runs": int((ser_y == y).sum()), "mobile": float(ser_m[ser_y == y].mean())}
                        for y in np.unique(ser_y)}
in_base = [x for x in ser if "2021-09-01" <= x[7][:10] < "2025-09-01"]
fm = [x for x in in_base if x[7][5:7] in ("02", "03", "04")]
macro("pctFebAprSeriesUT", fpct(sum(x[4] == "University of Twente" for x in fm) / len(fm), 0))
om = [x for x in in_base if x[7][5:7] in ("10", "11", "12", "01")]
macro("pctOctJanSeriesUT", fpct(sum(x[4] == "University of Twente" for x in om) / len(om), 0))
grp = collections.Counter(s[4] for s in ser)
R["series_by_group"] = dict(grp)
for g, name in (("RWTH Aachen", "RWTH"), ("University of Twente", "UT"), ("Public maps", "Public"),
                ("No map recorded", "NoMap")):
    macro(f"pctSeriesRuns{name}", fpct(grp[g] / len(ser), 0))

# ---------------------------------------------------------------- symbolic answers (RQ3)
kb_all = [r for r in rows(DATA, "legacy_KeyboardQuestionAnswerStatistic")
          if r["DataPoolId"] == str(HT) or (not r["DataPoolId"] and int(r["QuestionId"]) in ht_items)]
kb_t = to_seconds([r["DateCreated"] for r in kb_all])
kb_q = np.array([int(r["QuestionId"]) for r in kb_all])
# match each stored answer to the attempt logged at the same moment on the same item (within 2 s)
all_ht = np.nonzero(dp == HT)[0]
so = all_ht[np.lexsort((A["t"][all_ht], A["qid"][all_ht]))]
aq, at_ = A["qid"][so], A["t"][so]
kb_match = np.full(len(kb_all), -1)                  # index into the attempt arrays A
for q in np.unique(kb_q):
    lo, hi = np.searchsorted(aq, q), np.searchsorted(aq, q, side="right")
    if hi == lo:
        continue
    times = at_[lo:hi]
    m = np.nonzero(kb_q == q)[0]
    if len(times) > 1:
        j = np.clip(np.searchsorted(times, kb_t[m]), 1, len(times) - 1)
        best = np.where(np.abs(kb_t[m] - times[j - 1]) <= np.abs(kb_t[m] - times[j]), j - 1, j)
    else:
        best = np.zeros(len(m), dtype=int)
    ok = np.abs(kb_t[m] - times[best]) <= 2
    kb_match[m[ok]] = so[lo + best[ok]]
kb_label = np.where(kb_match >= 0, A["correct"][np.maximum(kb_match, 0)].astype(int), -1)
macro("pctKbLinked", fpct((kb_label >= 0).mean(), 0))
macro("pctKbCorrectLinked", fpct((kb_label[kb_label >= 0] == 1).mean(), 1))
# The table has no key column; the matched attempt identifies the browser key, so staff answers can be removed.
kb_staff = (kb_match >= 0) & np.isin(A["player"][np.maximum(kb_match, 0)], staff_codes)
macro("nKbStaff", fint(kb_staff.sum()))
macro("pctKbStaff", fpct(kb_staff.mean(), 1))
kb_rows = [r for r, s_ in zip(kb_all, kb_staff) if not s_]
kb_t, kb_q, kb_match = kb_t[~kb_staff], kb_q[~kb_staff], kb_match[~kb_staff]
kb_year = year_of(kb_t)
macro("nKbAnswers", fint(len(kb_rows)))
# Logging defect: from October 2024 the client sent many rejected answers without their text (NULL in the database).
# Such rows are not empty answers; they are excluded from every analysis of answer content.
kb_logged = np.array([r.get("AnswerLogged", "1") == "1" for r in kb_rows])
macro("nKbNotLogged", fint((~kb_logged).sum()))
macro("pctKbNotLogged", fpct((~kb_logged).mean(), 0))
macro("nKbLogged", fint(kb_logged.sum()))
kb_month = kb_t.astype("datetime64[s]").astype("datetime64[M]")
months_u, inv_m = np.unique(kb_month, return_inverse=True)
n_month = np.bincount(inv_m)
share_logged = np.bincount(inv_m, weights=kb_logged.astype(float)) / n_month
R["kb_logged_by_month"] = {"month": [str(m) for m in months_u], "logged": share_logged.tolist(), "n": n_month.tolist()}
gap_start = next(str(m) for m, s_, n_ in zip(months_u, share_logged, n_month) if str(m) >= "2024-01" and n_ >= 200
                 and s_ < 0.9)
macro("kbGapStart", gap_start)


def share_not_logged(a, b):
    m_ = (kb_t >= sec(a)) & (kb_t < sec(b))
    return 1 - kb_logged[m_].mean()


macro("pctKbNotLoggedFirstYear", fpct(share_not_logged("2024-10-01", "2025-10-01"), 0))
def fpct_nearly_all(x):
    # a share such as 99.95 % must not print as 100.0 %, which would read as "all"
    return "100\\,\\%" if x == 1 else "more than 99.9\\,\\%" if x >= 0.999 else fpct(x, 1)


macro("pctKbNotLoggedFromOct", fpct_nearly_all(share_not_logged("2025-10-01", "2026-10-01")))
macro("pctKbNotLoggedBonus", fpct_nearly_all(share_not_logged("2025-10-01", "2026-03-01")))
macro("pctKbLoggedBeforeGap", fpct(kb_logged[kb_t < sec("2024-10-01")].sum() / kb_logged.sum(), 0))

# accepted solutions come from the audited v3 answer keys (joined on the question code)
v3_by_code = {r["Code"]: r for r in table(DATA, "v3_Questions") if r["DatapoolId"] == str(HT)}
solutions = {}
for q, info in qinfo.items():
    v = v3_by_code.get(info["code"])
    if info["dp"] == HT and v and v["AnswerDefinitionJson"]:
        sols = [s_["latex"] for s_ in json.loads(v["AnswerDefinitionJson"]).get("solutions", []) if s_.get("latex")]
        if sols:
            solutions[q] = sols
kb_counts = collections.defaultdict(collections.Counter)
kb_year_counts = collections.defaultdict(lambda: collections.defaultdict(collections.Counter))
for r, y, lg in zip(kb_rows, kb_year, kb_logged):
    if not lg:
        continue                                      # answer text not logged
    kb_counts[int(r["QuestionId"])][r["AnswerLatex"].strip()] += 1
    kb_year_counts[int(r["QuestionId"])][int(y)][r["AnswerLatex"].strip()] += 1
with_key = {q: c for q, c in kb_counts.items() if q in solutions}
n_rej = sum(sum(c.values()) for c in with_key.values())
n_rej_all = int(np.isin(kb_q, list(solutions)).sum())
macro("nKbItemsWithKey", fint(len(with_key)))
macro("nKbRejectedWithKey", fint(n_rej_all))
macro("nKbLoggedWithKey", fint(n_rej))
macro("pctKbRejectedWithKey", fpct(n_rej_all / len(kb_rows), 0))
KB_PRIORITY = ["Equivalent to an accepted answer", "Missing term(s)", "Sign error", "View factor error",
               "Black-body assumption (emissivity omitted)", "Reflectance and transmittance confused",
               "Extra term(s)", "Complement error (1 - F)", "Decimal approximation", "Simple-fraction guess",
               "Other numeric value"]
def answer_class(raw, names):
    """Identity of an answer up to algebraic equivalence: its values at three fixed points (equations up to a constant
    factor), or the normalised string if the answer cannot be evaluated. names is shared by all answers of an item."""
    a = SYM.normalise(raw)
    try:
        kind, e = SYM.compile_answer(raw, names)
        vals = []
        for k in range(3):
            env = {ident: 1.3 + 2.4 * (zlib.crc32(f"{full}|{k}".encode()) / 2 ** 32) for full, ident in names.items()}
            v = SYM._evaluate(e, env)
            if isinstance(v, complex) or not math.isfinite(v):
                return ("str", a)
            vals.append(v)
    except (SYM.Unsupported, RecursionError, ZeroDivisionError, OverflowError, ValueError, TypeError, SyntaxError):
        return ("str", a)
    if kind == "eq":
        if abs(vals[0]) < 1e-12:
            return ("str", a)
        vals = [v / vals[0] for v in vals]
    return (kind, tuple(f"{v:.6g}" for v in vals))


KB_CACHE = os.path.join(DATA, "kb_categories.json")
kb_cache = json.load(open(KB_CACHE, encoding="utf-8")) if os.path.exists(KB_CACHE) else {}
composition = collections.Counter()
taxonomy = collections.Counter()
undecidable = 0
examples = []
kb_class = {}                        # (item, raw answer) -> (kind, category, normalised answer, equivalence class)
top_classes = {}                     # item -> equivalence class of its most frequent substantive wrong answer
for q, cnt in with_key.items():
    sols = solutions[q]
    item_cls = collections.Counter()                 # equivalence class -> substantive answers
    cls_rep = collections.defaultdict(collections.Counter)   # class -> normalised strings
    cls_cat = collections.defaultdict(collections.Counter)   # class -> categories
    names_q = {}
    for raw, c in cnt.items():
        a = SYM.normalise(raw)
        if not a:
            composition["Empty submission"] += c
            kb_class[(q, raw)] = ("empty", None, a, None)
            continue
        if any(SYM.is_fragment(raw, s_) for s_ in sols) and all(SYM.is_fragment(raw, s_) for s_ in sols):
            composition["Fragment or probe"] += c
            kb_class[(q, raw)] = ("fragment", None, a, None)
            continue
        composition["Substantive"] += c
        ck = f"{q}|{raw}"
        if ck in kb_cache:
            cat, und = kb_cache[ck]
        else:
            cats = [SYM.algebraic_category(raw, s_) for s_ in sols]
            cat = next((x for x in KB_PRIORITY if x in cats), None)
            und = False
            if cat is None:
                und = all(SYM.equivalent(raw, s_) is None for s_ in sols)
                sc = SYM.structural_category(raw, SYM.closest(raw, sols))
                cat = sc if sc in ("Index (subscript) confusion", "Exponent or power", "One quantity substituted") else "Other"
            kb_cache[ck] = (cat, und)
        if und:
            undecidable += c
            if cat == "Other":                       # could not be parsed or evaluated at all
                cat = "Outside parser grammar"
        taxonomy[cat] += c
        cl = answer_class(raw, names_q)
        item_cls[cl] += c
        cls_rep[cl][a] += c
        cls_cat[cl][cat] += c
        kb_class[(q, raw)] = ("substantive", cat, a, cl)
    if item_cls:
        n_sub = sum(item_cls.values())
        ranked = item_cls.most_common(4)

        def describe(cl_, c_):
            return (cls_rep[cl_].most_common(1)[0][0], c_ / n_sub, cls_cat[cl_].most_common(1)[0][0], len(cls_rep[cl_]))

        top = describe(*ranked[0])
        top_classes[q] = ranked[0][0]
        info = qinfo.get(q, {})
        examples.append({"q": q, "code": info.get("code", str(q)), "topic": info.get("topic", "n/a"),
                         "solution": sols[0], "wrong": top[0], "category": top[2], "share": top[1],
                         "variants": top[3], "n_sub": n_sub, "n_rej": sum(cnt.values()), "distinct": len(item_cls),
                         "second": [describe(cl_, c_)[:3] for cl_, c_ in ranked[1:]],
                         "p_first": items.get(q, {}).get("p_first", math.nan)})
json.dump(kb_cache, open(KB_CACHE, "w", encoding="utf-8"))
tot_c = sum(composition.values())                   # logged answers on items with an audited key
for k_, name in (("Fragment or probe", "Fragment"), ("Substantive", "Substantive")):
    macro(f"pctKb{name}", fpct(composition[k_] / tot_c, 0))
macro("nKbEmptyLogged", fint(composition["Empty submission"]))
tot = sum(taxonomy.values())
R["kb_composition"] = {k_: v / tot_c for k_, v in composition.items()}
R["kb_taxonomy"] = {k_: v / tot for k_, v in taxonomy.most_common()}
macro("nKbSubstantive", fint(tot))
macro("pctKbUndecidable", fpct(undecidable / tot, 0))
for cat, name in (("Equivalent to an accepted answer", "Equivalent"), ("Missing term(s)", "Missing"),
                  ("Extra term(s)", "Extra"), ("Sign error", "Sign"), ("Exponent or power", "Exponent"),
                  ("Index (subscript) confusion", "Index"), ("One quantity substituted", "Subst"),
                  ("View factor error", "ViewFactor"), ("Black-body assumption (emissivity omitted)", "BlackBody"),
                  ("Reflectance and transmittance confused", "RhoTau"), ("Complement error (1 - F)", "Complement"),
                  ("Simple-fraction guess", "Guess"), ("Other numeric value", "OtherNumeric"),
                  ("Decimal approximation", "Decimal"), ("Other", "Other"), ("Outside parser grammar", "Unparsed")):
    macro(f"pctKbCat{name}", fpct(taxonomy[cat] / tot, 0))
radiation_like = sum(taxonomy[c_] for c_ in ("View factor error", "Black-body assumption (emissivity omitted)",
                                             "Reflectance and transmittance confused", "Complement error (1 - F)"))
macro("pctKbCatRadiation", fpct(radiation_like / tot, 0))
classified = tot - taxonomy["Other"] - taxonomy["Outside parser grammar"]
macro("pctKbClassified", fpct(classified / tot, 0))
macro("pctKbNotCaptured", fpct((taxonomy["Other"] + taxonomy["Outside parser grammar"]) / tot, 0))
numeric_cats = ("Complement error (1 - F)", "Simple-fraction guess", "Other numeric value", "Decimal approximation")
macro("pctKbNumeric", fpct(sum(taxonomy[c_] for c_ in numeric_cats) / tot, 0))
top_share = np.array([e["share"] for e in examples if e["n_sub"] >= 100])
macro("medianTopWrongShare", fpct(np.median(top_share), 0))
macro("nKbItemsHundred", fint(len(top_share)))

# stability over the years: taxonomy per calendar year and the dominant wrong answer of each item per year
tax_year = collections.defaultdict(collections.Counter)
for q in with_key:
    for y, cnt in kb_year_counts[q].items():
        for raw, c in cnt.items():
            kind, cat, _, _ = kb_class[(q, raw)]
            if kind == "substantive":
                tax_year[y][cat] += c
R["kb_taxonomy_by_year"] = {int(y): {c_: v / sum(cnt.values()) for c_, v in cnt.items()}
                            for y, cnt in sorted(tax_year.items()) if sum(cnt.values()) >= 1000}
R["kb_substantive_by_year"] = {y: sum(tax_year[y].values()) for y in R["kb_taxonomy_by_year"]}
yrs_ok = sorted(R["kb_taxonomy_by_year"])
macro("kbFirstYear", str(yrs_ok[0]))
macro("kbLastYear", str(yrs_ok[-1]))
for cat, name in (("Simple-fraction guess", "Guess"), ("View factor error", "ViewFactor"), ("Missing term(s)", "Missing"),
                  ("Other", "Other"), ("Outside parser grammar", "Unparsed")):
    shares = [R["kb_taxonomy_by_year"][y].get(cat, 0) for y in yrs_ok]
    macro(f"kbYearMin{name}", fpct(min(shares), 0))
    macro(f"kbYearMax{name}", fpct(max(shares), 0))
# Why answers outside the grammar grew from 2023 on: unit entries such as [-], and items for which the parser could
# compare no answer at all (every substantive answer outside the grammar).
unparsed_items = set()
for q, cnt in with_key.items():
    sub_cats = [kb_class[(q, raw)][1] for raw in cnt if kb_class[(q, raw)][0] == "substantive"]
    if sub_cats and all(c_ == "Outside parser grammar" for c_ in sub_cats):
        unparsed_items.add(q)
unparsed_late = collections.Counter()
for q in with_key:
    for y, cnt in kb_year_counts[q].items():
        if y >= 2023 and y in R["kb_taxonomy_by_year"]:
            for raw, c in cnt.items():
                if kb_class[(q, raw)][:2] == ("substantive", "Outside parser grammar"):
                    unparsed_late[q in unparsed_items or "[" in raw] += c
macro("nKbUnparsedItems", fint(len(unparsed_items)))
macro("pctKbUnparsedLateExplained", fpct(unparsed_late[True] / sum(unparsed_late.values()), 0))
MIN_YEAR_ANSWERS = 20
same_top, item_years = 0, 0
for e in examples:
    years_top = []
    top_cl = top_classes[e["q"]]
    for y, cnt in sorted(kb_year_counts[e["q"]].items()):
        sub = collections.Counter()
        for raw, c in cnt.items():
            kind, _, _, cl = kb_class[(e["q"], raw)]
            if kind == "substantive":
                sub[cl] += c
        if sum(sub.values()) >= MIN_YEAR_ANSWERS:
            years_top.append((y, sub.most_common(1)[0][0] == top_cl))
    e["years_top"] = [int(sum(s_ for _, s_ in years_top)), len(years_top)]
    if e["n_sub"] >= 100 and len(years_top) >= 2:
        same_top += sum(s_ for _, s_ in years_top)
        item_years += len(years_top)
macro("nKbItemYears", fint(item_years))
macro("pctKbTopSameYear", fpct(same_top / item_years, 0))
macro("minYearAnswers", str(MIN_YEAR_ANSWERS))
examples.sort(key=lambda e: -e["n_sub"])
R["kb_examples"] = [e for e in examples if e["n_sub"] >= 100]
# items listed in the table of dominant wrong answers: a fixed rule instead of a hand-picked list
TABLE_MIN_N, TABLE_MIN_SHARE = 500, 0.25
R["kb_table"] = sorted([e for e in examples if e["n_sub"] >= TABLE_MIN_N and e["share"] >= TABLE_MIN_SHARE],
                       key=lambda e: -e["share"])
macro("nKbItemsTableMinN", fint(sum(e["n_sub"] >= TABLE_MIN_N for e in examples)))
# input-notation slips: the dominant wrong answer is an accepted solution typed without its brackets, where dropping
# the brackets changes the value (otherwise it is an equivalent answer that v2 rejected)
bracket_slips = [e for e in examples if e["n_sub"] >= 300 and
                 any(SYM.normalise(re.sub(r"[()]", "", s_)) == e["wrong"] and SYM.equivalent(e["wrong"], s_) is False
                     for s_ in solutions[e["q"]])]
macro("nKbBracketItems", fint(len(bracket_slips)))
macro("nKbTopEquivalent", fint(sum(e["category"] == "Equivalent to an accepted answer" for e in examples
                                   if e["n_sub"] >= 100)))
R["kb_bracket_items"] = [(e["code"], e["solution"], e["wrong"], e["share"], e["n_sub"]) for e in bracket_slips]
macro("nKbTableItems", fint(len(R["kb_table"])))
macro("kbTableMinN", str(TABLE_MIN_N))
macro("kbTableMinShare", fpct(TABLE_MIN_SHARE, 0))

# distinct substantive answers for the validation of the v3 grader (analysis/grader_validation.mjs)
distinct = [{"q": q, "answer": raw, "n": int(kb_counts[q][raw]), "category": cat, "solutions": solutions[q]}
            for (q, raw), (kind, cat, _, _) in kb_class.items() if kind == "substantive"]
json.dump(distinct, open(os.path.join(DATA, "kb_distinct.json"), "w", encoding="utf-8"))
macro("nKbDistinctSubstantive", fint(len(distinct)))

# which cohorts do the analysed answers represent? (dates of the logged substantive answers)
sub_dates = np.array([t_ for r, t_, lg in zip(kb_rows, kb_t, kb_logged)
                      if lg and kb_class.get((int(r["QuestionId"]), r["AnswerLatex"].strip()), ("none",))[0] == "substantive"])
macro("pctKbSubstBeforeGap", fpct((sub_dates < sec("2024-10-01")).mean(), 0))
macro("pctKbSubstBonusTerm", fpct(((sub_dates >= sec("2025-10-01")) & (sub_dates < sec("2026-03-01"))).mean(), 1))
macro("kbFirstMonth", str(kb_t.min().astype("datetime64[s]").astype("datetime64[M]")))

# ---------------------------------------------------------------- self-reports (RQ4)
qq_rows = {r["Id"]: r for r in table(DATA, "legacy_QuestionnaireQuestion")}
choices = {r["Id"]: r for r in table(DATA, "legacy_QuestionnaireQuestionChoice")}
bases = {r["Id"]: r for r in table(DATA, "legacy_QuestionnaireStatisticInstanceBase")
         if int(r["QuestionnaireId"]) in SURVEYS and r["Player"] not in staff_keys}
inst = {r["Id"]: r for r in table(DATA, "legacy_QuestionnaireStatisticInstance") if r["BaseId"] in bases}
answers = collections.defaultdict(lambda: collections.defaultdict(list))
for r in rows(DATA, "legacy_QuestionnaireQuestionChoiceStatistic"):
    i = inst.get(r["InstanceId"])
    if i:
        answers[i["BaseId"]][i["QuestionId"]].append(r["ChoiceId"])
macro("nSurveyResponses", fint(len(bases)))
per_q = collections.Counter(r["QuestionnaireId"] for r in bases.values())
for qn, name in (("22", "Reflection"), ("23", "Final"), ("28", "TaskConfidence"), ("31", "TaskSolutions")):
    macro(f"nSurvey{name}", fint(per_q[qn]))
s_year = collections.Counter(r["DateCreated"][:4] for r in bases.values())
macro("surveyFirstMonth", min(r["DateCreated"][:7] for r in bases.values()))
macro("surveyLastMonth", max(r["DateCreated"][:7] for r in bases.values()))
# context of each questionnaire (learning-path element -> map -> course)
ctx = collections.defaultdict(collections.Counter)
for r in bases.values():
    e = elements.get(r["MapElementId"])
    ctx[r["QuestionnaireId"]][course_group(map_course(e["MapId"])) if e else "via series"] += 1
R["survey_context"] = {k_: dict(v) for k_, v in ctx.items()}

dist = {}
for b, qa in answers.items():
    for qn, cl in qa.items():
        dist.setdefault(qn, collections.Counter()).update(cl)
survey_table = []
for qn in sorted(dist, key=lambda x: (qq_rows[x]["QuestionnaireId"], int(qq_rows[x]["Order"]))):
    qr = qq_rows[qn]
    total = sum(1 for b in answers.values() if qn in b)
    opts = sorted(dist[qn].items(), key=lambda kv: int(choices[kv[0]]["Order"]) if kv[0] in choices else 0)
    survey_table.append({"questionnaire": qr["QuestionnaireId"], "question": qr["Body"], "title": qr["Title"].strip(),
                         "single": qr["IsSingleChoice"] == "true", "n": total,
                         "options": [(choices[c]["LaTex"].strip() if c in choices else c, n_) for c, n_ in opts]})
R["survey"] = survey_table


def option_share(questionnaire, title, *needles):
    q_ = next(s for s in survey_table if s["questionnaire"] == questionnaire and s["title"].startswith(title))
    hit = sum(n_ for o, n_ in q_["options"] if any(nd.lower() in o.lower() for nd in needles))
    return hit / q_["n"], q_["n"]


share, n_ = option_share("22", "Preparation", "Nothing")
macro("pctPrepNoMaterial", fpct(share, 0))
macro("nPrepAnswered", fint(n_))
macro("pctPrepNoTime", fpct(option_share("22", "Learning time", "Nothing")[0], 0))
macro("pctPrepVideo", fpct(option_share("22", "Preparation", "video")[0], 0))
macro("pctPrepSlides", fpct(option_share("22", "Preparation", "slides")[0], 0))
macro("pctPrepReader", fpct(option_share("22", "Preparation", "reader")[0], 0))
macro("pctNextSeries", fpct(option_share("22", "Next steps", "next question series")[0], 0))
macro("pctNextVideo", fpct(option_share("22", "Next steps", "next video")[0], 0))
macro("pctTwenteVideos", fpct(option_share("28", "Prep", "watched most of the videos")[0], 0))
share, n_ = option_share("23", "Confidence", "lower")
macro("pctFinalConfLower", fpct(share, 0))
macro("nFinalAnswered", fint(n_))
macro("pctFinalConfHigher", fpct(option_share("23", "Confidence", "higher")[0], 0))


def choice_value(cid):
    s = choices[cid]["LaTex"].strip().lower()
    m = re.match(r"(\d+(?:\.\d+)?)", s)
    if "nothing" in s and "minute" not in s:
        return 0.0
    if "more than 40" in s:
        return 45.0
    return float(m.group(1)) if m else None


def single_value(base_id, question_id):
    cl = answers[base_id].get(question_id)
    return choice_value(cl[0]) if cl else None


# Q22 reflection after a series: self-estimated learning vs. the series score just obtained
ser_index = collections.defaultdict(list)
for s in ser:
    ser_index[(s[5], s[6])].append((to_seconds([s[7]])[0], s[3]))
pairs = []
for b, r in bases.items():
    if r["QuestionnaireId"] != "22" or not r["SeriesId"] or not r["Player"]:
        continue
    cand = ser_index.get((r["SeriesId"], r["Player"]))
    if not cand:
        continue
    tb = to_seconds([r["DateCreated"]])[0]
    tc, srv = min(cand, key=lambda c: abs(c[0] - tb))
    if abs(tc - tb) > 6 * 3600 or not np.isfinite(srv):
        continue
    skill = single_value(b, "42")
    prep = single_value(b, "41")
    watched = "112" in answers[b].get("40", [])
    pairs.append((skill, prep, watched, srv))
pairs = [p_ for p_ in pairs if p_[0] is not None]
sk = np.array([p_[0] for p_ in pairs])
sv = np.array([p_[3] for p_ in pairs])
macro("nReflectionLinked", fint(len(pairs)))
rho, pval = stats.spearmanr(sk, sv)
macro("rhoSkillScore", fnum(rho))
macro("pSkillScore", fp(pval))
R["calibration"] = {"self": sk.tolist(), "score": sv.tolist()}
macro("meanSelfEstimate", fpct(np.mean(sk) / 100, 0))
macro("meanSeriesScoreLinked", fpct(np.mean(sv), 0))
macro("pctSelfBelowScore", fpct(np.mean(sk / 100 < sv), 0))
macro("pctSelfAboveScore", fpct(np.mean(sk / 100 > sv), 0))
pr = np.array([p_[1] if p_[1] is not None else np.nan for p_ in pairs])
okp = np.isfinite(pr)
rho, pval = stats.spearmanr(pr[okp], sv[okp])
macro("rhoPrepScore", fnum(rho))
macro("pPrepScore", fp(pval))
w = np.array([p_[2] for p_ in pairs])
u, pu = stats.mannwhitneyu(sv[w], sv[~w])
macro("medScoreWatched", fpct(np.median(sv[w]), 0))
macro("medScoreNotWatched", fpct(np.median(sv[~w]), 0))
macro("meanScoreWatched", fpct(np.mean(sv[w]), 0))
macro("meanScoreNotWatched", fpct(np.mean(sv[~w]), 0))
macro("rbWatched", fnum(2 * u / (w.sum() * (~w).sum()) - 1))
macro("pWatched", fp(pu))
macro("nWatched", fint(w.sum()))
macro("nNotWatched", fint((~w).sum()))

# Q28 / Q31: confidence vs. the key's measured first-attempt facility before answering
fpk, fqt, fcc = P[first], T[first], pair_first_correct
ko2 = np.lexsort((fqt, fpk))
fpk, fqt, fcc = fpk[ko2], fqt[ko2], fcc[ko2]
csum = np.r_[0, np.cumsum(fcc)]


def prior_facility(player_name, when):
    pi = pidx.get(player_name)
    if pi is None:
        return None, 0
    lo, hi = np.searchsorted(fpk, pi), np.searchsorted(fpk, pi, side="right")
    cut = lo + np.searchsorted(fqt[lo:hi], when, side="right")
    n_ = cut - lo
    return ((csum[cut] - csum[lo]) / n_ if n_ else None), n_


conf = {"28": [], "31": []}
for b, r in bases.items():
    qn = r["QuestionnaireId"]
    if qn not in conf:
        continue
    v = single_value(b, "56" if qn == "28" else "59")
    if v is None or v == 0:
        continue
    fac, n_ = prior_facility(r["Player"], to_seconds([r["DateCreated"]])[0])
    if fac is not None and n_ >= 20:
        conf[qn].append((v, fac, n_))
for qn, name in (("28", "TaskConfidence"), ("31", "TaskSolutions")):
    arr = np.array(conf[qn])
    rho, pval = stats.spearmanr(arr[:, 0], arr[:, 1])
    macro(f"nConf{name}", fint(len(arr)))
    macro(f"rhoConf{name}", fnum(rho))
    macro(f"pConf{name}", fp(pval))
    R[f"confidence_{qn}"] = arr[:, :2].tolist()
# difficulty judgement of the T-tasks (Q31/60) vs prior facility
diff_groups = collections.defaultdict(list)
for b, r in bases.items():
    if r["QuestionnaireId"] != "31":
        continue
    cl = answers[b].get("60")
    if not cl:
        continue
    label = choices[cl[0]]["LaTex"].strip()
    if "not done" in label:
        continue
    fac, n_ = prior_facility(r["Player"], to_seconds([r["DateCreated"]])[0])
    if fac is not None and n_ >= 20:
        diff_groups[label].append(fac)
R["difficulty_groups"] = {k_: v for k_, v in diff_groups.items()}
if len(diff_groups) >= 2:
    h, p = stats.kruskal(*diff_groups.values())
    macro("kwDifficultyH", fnum(h, 1))
    macro("kwDifficultyP", fp(p))
    macro("nDifficulty", fint(sum(len(v) for v in diff_groups.values())))

# ---------------------------------------------------------------- feedback
fb = [r for r in table(DATA, "legacy_QuestionFeedback")
      if (r["DataPoolId"] == str(HT) or (not r["DataPoolId"] and int(r["QuestionId"]) in ht_items))
      and r["Player"] not in staff_keys]
macro("nFeedback", fint(len(fb)))
macro("nFeedbackItems", fint(len({r["QuestionId"] for r in fb})))
# Content of the messages: one category per message, coded by hand (analysis/feedback_coding.csv, ids only).
FB_CATS = ["solution", "answer", "unclear", "technical", "question", "request", "other"]
fb_code = dict(line.strip().split(",") for line in open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
               "feedback_coding.csv"), encoding="utf-8") if line[0].isdigit())
fb_cat = collections.Counter(fb_code[r["Id"]] for r in fb)
assert set(fb_cat) <= set(FB_CATS)
R["feedback"] = {c: fb_cat[c] for c in FB_CATS}
for c in FB_CATS:
    macro("fbN" + c.capitalize(), fint(fb_cat[c]))
    macro("fbPct" + c.capitalize(), fpct(fb_cat[c] / len(fb), 0))
macro("fbPctProblem", fpct((fb_cat["solution"] + fb_cat["unclear"] + fb_cat["technical"]) / len(fb), 0))
fb_per_item = collections.Counter(int(r["QuestionId"]) for r in fb)
macro("fbItemsThreePlus", fint(sum(1 for n_ in fb_per_item.values() if n_ >= 3)))
macro("fbPctMsgsThreePlus", fpct(sum(n_ for n_ in fb_per_item.values() if n_ >= 3) / len(fb), 0))
macro("fbFirstMonth", min(r["DateCreated"] for r in fb)[:7])
macro("fbPerTenThousand", fnum(1e4 * len(fb) / int((A["t"][ht] >= sec(min(r["DateCreated"] for r in fb)[:10])).sum()), 1))
fb_ans = [r for r in fb if fb_code[r["Id"]] == "answer"]
macro("fbPctAnswerKeyboard", fpct(np.mean([qinfo.get(int(r["QuestionId"]), {}).get("type") == "Symbolic (keyboard)"
                                           for r in fb_ans]), 0))
# Two questions whose accepted answers the content review of 2026 found physically wrong
# (docs/LEGACY-HEAT-TRANSFER-REMAINING-QUESTION-PROPOSALS.md: 2221 has alpha in place of the length a,
# 2197 multiplies two heat flows). How many messages had learners sent about them?
macro("fbNMsgsAlphaItem", fint(fb_per_item[2221]))
macro("fbNMsgsBalanceItem", fint(fb_per_item[2197]))
macro("fbFirstMsgAlphaItem", min(r["DateCreated"] for r in fb if r["QuestionId"] == "2221")[:7])
# do the questions that learners report as wrong differ in their statistics?
fb_sol_items = {int(r["QuestionId"]) for r in fb if fb_code[r["Id"]] in ("solution", "unclear")}
p_rep = [v["p_first"] for q, v in analysed.items() if q in fb_sol_items]
p_not = [v["p_first"] for q, v in analysed.items() if q not in fb_sol_items]
macro("fbNItemsReported", fint(len(p_rep)))
macro("fbMedFacilityReported", fpct(np.median(p_rep), 0))
macro("fbMedFacilityNotReported", fpct(np.median(p_not), 0))
u_fb = stats.mannwhitneyu(p_rep, p_not)
macro("fbRbReported", fnum(2 * u_fb.statistic / (len(p_rep) * len(p_not)) - 1, 2))
macro("fbPReported", fp(u_fb.pvalue))

# ---------------------------------------------------------------- v3 corpus
v3q = [r for r in table(DATA, "v3_Questions") if r["DatapoolId"] == str(HT)]
V3_TYPE = {"2": "Symbolic (keyboard)", "3": "Multiple choice", "4": "Free-body diagram", "5": "Energy balance",
           "6": "Profile sketch", "7": "Box selectable"}
v3lev = {r["Id"]: r["Name"] for r in table(DATA, "v3_LevelsOfDifficulty")}
v3sub = {r["Id"]: r for r in table(DATA, "v3_Subtopic")}
v3top = {r["Id"]: r["Name"] for r in table(DATA, "v3_Topics")}
corpus = {
    "questions": len(v3q),
    "by_type": collections.Counter(V3_TYPE.get(r["Type"], r["Type"]) for r in v3q),
    "by_level": collections.Counter(v3lev.get(r["LevelOfDifficultyId"], "unlabelled") for r in v3q),
    "by_topic": collections.Counter(v3top.get(v3sub[r["SubtopicId"]]["TopicId"], "n/a") if r["SubtopicId"] in v3sub
                                    else "n/a" for r in v3q),
}
v3s = [r for r in table(DATA, "v3_Series") if r["DatapoolId"] == str(HT)]
v3sq = [r for r in table(DATA, "v3_SeriesQuestions") if r["DatapoolId"] == str(HT)]
v3lp = [r for r in table(DATA, "v3_LearningPaths") if r["DatapoolId"] == str(HT)]
v3pe = [r for r in table(DATA, "v3_PathElements") if r["DatapoolId"] == str(HT)]
v3b = [r for r in table(DATA, "v3_LearningPathBadges") if r["DatapoolId"] == str(HT)]
v3kb = [r for r in table(DATA, "v3_Keyboards") if r["DatapoolId"] == str(HT)]
v3mk = [r for r in table(DATA, "v3_MathKeys") if r["DatapoolId"] == str(HT)]
v3mc = [r for r in table(DATA, "v3_MultipleChoiceOptions")]
v3sv = [r for r in table(DATA, "v3_Surveys") if r["DatapoolId"] == str(HT)]
v3f = [r for r in table(DATA, "v3_Files") if r["DatapoolId"] == str(HT)]
corpus.update({
    "series": len(v3s), "random_series": sum(r["IsRandom"] == "t" for r in v3s), "series_items": len(v3sq),
    "paths": len(v3lp), "path_elements": len(v3pe), "badges": len(v3b),
    "el_series": sum(bool(r["SeriesId"]) for r in v3pe), "el_pdf": sum(bool(r["PdfId"]) for r in v3pe),
    "el_video": sum(bool(r["VideoId"]) or "youtu" in (r["LinkUrl"] or "") for r in v3pe),
    "el_link": sum(bool(r["LinkUrl"]) for r in v3pe), "el_survey": sum(bool(r["SurveyId"]) for r in v3pe),
    "el_text": sum(bool(r["RichTextContentInfo"]) for r in v3pe), "el_audio": sum(bool(r["AudioId"]) for r in v3pe),
    "keyboards": len(v3kb), "math_keys": len(v3mk), "surveys": len(v3sv), "files": len(v3f),
    "mc_options": len(v3mc),
    "with_pdf": sum(bool(r["PdfId"]) for r in v3q),
})
R["corpus"] = corpus
for key_, name in (("questions", "Questions"), ("series", "Series"), ("series_items", "SeriesItems"),
                   ("paths", "Paths"), ("path_elements", "PathElements"), ("badges", "Badges"),
                   ("keyboards", "Keyboards"), ("math_keys", "MathKeys"), ("surveys", "Surveys"),
                   ("files", "Files"), ("with_pdf", "QuestionsWithPdf"), ("random_series", "RandomSeries")):
    macro(f"vThree{name}", fint(corpus[key_]))
for typ, name in (("Multiple choice", "MC"), ("Symbolic (keyboard)", "KB"), ("Box selectable", "BS"),
                  ("Energy balance", "EB"), ("Free-body diagram", "FBD"), ("Profile sketch", "PS")):
    macro(f"vThreeType{name}", fint(corpus["by_type"].get(typ, 0)))
for lvl in ("Easy", "Medium", "Hard"):
    macro(f"vThreeLevel{lvl}", fint(corpus["by_level"].get(lvl, 0)))

# ---------------------------------------------------------------- output
def default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, collections.Counter):
        return dict(o)
    raise TypeError(type(o))


with open(os.path.join(GEN, "results.json"), "w", encoding="utf-8") as fh:
    json.dump(R, fh, default=default, indent=1)
with open(os.path.join(GEN, "numbers.tex"), "w", encoding="utf-8") as fh:
    fh.write("% Generated by analysis/analyze.py -- do not edit by hand.\n")
    for k_, v in sorted(N.items()):
        if re.fullmatch(r"\d{4}-\d{2}", v):
            v = dt.datetime.strptime(v, "%Y-%m").strftime("%B %Y")
        elif re.fullmatch(r"\d{4}-\d{2}-\d{2}", v):
            d_ = dt.datetime.strptime(v, "%Y-%m-%d")
            v = f"{d_.day} {d_.strftime('%B %Y')}"
        fh.write(f"\\newcommand{{\\{k_}}}{{{v}}}\n")
print(f"{len(N)} macros written")
for k_, v in sorted(N.items()):
    print(f"{k_:32s} {v}")
