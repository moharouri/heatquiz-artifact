"""Loaders for the CSV extracts written by extract.py (cached as .npz for speed)."""
import csv
import os
import re

import numpy as np

csv.field_size_limit(10 ** 9)

SCORE = re.compile(r"(\d+)\s*/\s*(\d+)")


def rows(data, name):
    with open(os.path.join(data, name + ".csv"), encoding="utf-8", newline="") as fh:
        yield from csv.DictReader(fh)


def table(data, name):
    return list(rows(data, name))


def to_seconds(stamps):
    """'2021-10-23 20:06:01.563119' -> int64 seconds since epoch (naive server time)."""
    arr = np.array([s[:19].replace(" ", "T") if s else "NaT" for s in stamps], dtype="datetime64[s]")
    return arr.astype("int64")


class Codes:
    """Maps strings to dense integer codes; '' -> -1."""

    def __init__(self):
        self.index = {}
        self.values = []

    def __call__(self, s):
        if not s:
            return -1
        i = self.index.get(s)
        if i is None:
            i = len(self.values)
            self.index[s] = i
            self.values.append(s)
        return i


def _parse_score(s):
    m = SCORE.search(s or "")
    return (int(m.group(1)), int(m.group(2))) if m else (-1, -1)


def load_attempts(data):
    """QuestionStatistic: one row per answered question."""
    cache = os.path.join(data, "attempts.npz")
    if os.path.exists(cache):
        z = np.load(cache, allow_pickle=True)
        return {k: z[k] for k in z.files}
    players, ckeys = Codes(), Codes()
    cols = {k: [] for k in ("id", "t", "qid", "correct", "num", "den", "player", "ckey", "dp", "ttime")}
    stamps = []
    for r in rows(data, "legacy_QuestionStatistic"):
        cols["id"].append(int(r["Id"]))
        stamps.append(r["DateCreated"])
        cols["qid"].append(int(r["QuestionId"]))
        cols["correct"].append(r["Correct"] == "true")
        n, d = _parse_score(r["Score"])
        cols["num"].append(n)
        cols["den"].append(d)
        cols["player"].append(players(r["Player"]))
        cols["ckey"].append(ckeys(r["Key"]))
        cols["dp"].append(int(r["DataPoolId"]) if r["DataPoolId"] else -1)
        cols["ttime"].append(float(r["TotalTime"]) if r["TotalTime"] else np.nan)
    out = {k: np.array(v) for k, v in cols.items()}
    out["t"] = to_seconds(stamps)
    out["correct"] = out["correct"].astype(bool)
    out["player_names"] = np.array(players.values, dtype=object)
    out["ckey_names"] = np.array(ckeys.values, dtype=object)
    np.savez(cache, **out)
    return out
