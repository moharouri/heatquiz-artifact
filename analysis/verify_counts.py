"""Independent recomputation of headline numbers (plain csv, no code shared with analyze.py)."""
import collections
import csv
import statistics
import sys

D = sys.argv[1]
csv.field_size_limit(10**9)
staff = {r["PlayerKey"] for r in csv.DictReader(open(D + "/legacy_UserLinkedPlayerKeys.csv", encoding="utf-8"))}
print("staff keys", len(staff))

n = n_correct = n_keyed = n_timed = burst = 0
by_year = collections.Counter()
per_key = collections.Counter()
days = collections.defaultdict(set)
first = {}                       # (player, question) -> (time, id, correct)
all_total = 0
term = collections.Counter()
for r in csv.DictReader(open(D + "/legacy_QuestionStatistic.csv", encoding="utf-8")):
    all_total += 1
    if r["DataPoolId"] != "2" or r["Player"] in staff:
        continue
    n += 1
    c = r["Correct"] == "true"
    n_correct += c
    t = r["DateCreated"]
    by_year[t[:4]] += 1
    if "2021-02-08" <= t[:10] <= "2021-02-21":
        burst += 1
    if "2025-10-01" <= t[:10] <= "2026-02-18":
        term["2025/26"] += 1
    if "2024-10-01" <= t[:10] <= "2025-02-13":
        term["2024/25"] += 1
    if r["TotalTime"] not in ("", "0"):
        n_timed += 1
    p = r["Player"]
    if p:
        n_keyed += 1
        per_key[p] += 1
        days[p].add(t[:10])
        k = (p, r["QuestionId"])
        v = (t, int(r["Id"]), c)
        if k not in first or v < first[k]:
            first[k] = v
print("all attempts in table", f"{all_total:,}")
print("HT attempts (no staff)", f"{n:,}", "| correct %.1f %%" % (100 * n_correct / n))
print("keys", f"{len(per_key):,}", "| keyed %.1f %%" % (100 * n_keyed / n), "| timed %.1f %%" % (100 * n_timed / n))
print("by year", dict(sorted(by_year.items())))
print("8-21 Feb 2021", f"{burst:,}", "= %.0f %% of 2021" % (100 * burst / by_year["2021"]))
print("first attempts correct (all keyed pairs) %.1f %%" % (100 * sum(v[2] for v in first.values()) / len(first)),
      "| pairs", f"{len(first):,}")
cnt = sorted(per_key.values())
print("attempts per key: median", statistics.median(cnt), "mean %.0f" % statistics.mean(cnt),
      "| top 10 %% of keys make %.0f %% of attempts" % (100 * sum(cnt[-len(cnt) // 10:]) / sum(cnt)))
nd = [len(v) for v in days.values()]
print("keys active on one day %.0f %%" % (100 * sum(x == 1 for x in nd) / len(nd)),
      "| five or more days %.0f %%" % (100 * sum(x >= 5 for x in nd) / len(nd)))
print("term attempts", dict(term), "ratio %.2f" % (term["2025/26"] / term["2024/25"]))

kb = collections.Counter()
for r in csv.DictReader(open(D + "/legacy_KeyboardQuestionAnswerStatistic.csv", encoding="utf-8")):
    if r["DataPoolId"] == "2":
        kb["all"] += 1
        kb["text"] += r["AnswerLogged"] == "1"
print("wrong keyboard answers incl. staff", dict(kb))
fb = [r for r in csv.DictReader(open(D + "/legacy_QuestionFeedback.csv", encoding="utf-8"))
      if r["DataPoolId"] == "2" and r["Player"] not in staff]
print("feedback messages", len(fb), "on", len({r["QuestionId"] for r in fb}), "questions")
