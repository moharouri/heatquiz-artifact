"""Extract tables from the Heat Quiz pg_dump archives into CSV files.

Usage:
    python -I extract.py <legacy_dump> <v3_dump> <out_dir>

The legacy archive (QUIZDB, production 2020-2026) stores rows as INSERT statements;
the v3 archive (hq_db) stores rows as COPY blocks. Neither database is restored:
pg_restore streams the data section and this script parses it.
"""
import csv
import os
import re
import subprocess
import sys

PG_RESTORE = r"C:\Program Files\PostgreSQL\15\bin\pg_restore.exe"

LEGACY_TABLES = [
    "QuestionStatistic", "QuestionSeriesStatistic", "KeyboardQuestionAnswerStatistic",
    "QuestionPDFStatistic", "CourseMapPDFStatistics", "CourseMapLinkStatistics",
    "QuestionFeedback", "QuestionBase", "Subtopics", "Topics", "LevelsOfDifficulty",
    "DataPools", "Courses", "CourseMap", "CourseMapElement", "CourseMapKeys",
    "QuestionSeries", "QuestionSeriesElement", "KeyboardQuestionAnswer",
    "KeyboardQuestionAnswerElement", "MultipleChoiceQuestionChoice", "UserLinkedPlayerKeys",
    "Questionnaires", "QuestionnaireQuestion", "QuestionnaireQuestionChoice",
    "QuestionnaireStatisticInstanceBase", "QuestionnaireStatisticInstance",
    "QuestionnaireQuestionChoiceStatistic", "CourseMapElementBadge", "ImageAnswers",
    "ClickImage", "ClickChart", "ClickEquation", "Keyboards", "NumericKeys", "VariableKeys",
    "EB_Question", "EnergyBalanceQuestion_EBTerm", "FreebodyDiagramQuestion_VectorTerm",
    "DiagramQuestionPlot", "PVDiagramQuestion_Group", "CourseBonusPointRegime", "CourseBonusPointRegimeRelation",
]

V3_TABLES = [
    "Questions", "Series", "SeriesQuestions", "LearningPaths", "PathElements", "LearningPathBadges",
    "Keyboards", "KeyboardKeys", "MathKeys", "Topics", "Subtopic", "LevelsOfDifficulty",
    "Surveys", "SurveyQuestions", "Courses", "Datapools", "MultipleChoiceOptions", "Files",
    "ImageTrees", "ImageTreeRoots", "ImageTreeLeaves", "InterpretedImages", "InterpretedImageTrees",
]

HEAD = re.compile(r'^INSERT INTO public\."([^"]+)" \((.*?)\) VALUES \(', re.S)
COPY_ESC = re.compile(r"\\(.)", re.S)
COPY_MAP = {"n": "\n", "t": "\t", "r": "\r"}
TOKEN = re.compile(r"\s*(?:'((?:[^']|'')*)'|([^,']*?))\s*(,|$)", re.S)


def parse_values(body, keep_null=False):
    out = []
    pos = 0
    n = len(body)
    while pos < n:
        m = TOKEN.match(body, pos)
        if not m:
            raise ValueError("cannot parse: " + body[pos:pos + 80])
        if m.group(1) is not None:
            out.append(m.group(1).replace("''", "'"))
        else:
            raw = m.group(2).strip()
            out.append((None if keep_null else "") if raw == "NULL" else raw)
        pos = m.end()
        if m.group(3) == "":
            break
    return out


def stream(dump, table):
    proc = subprocess.Popen([PG_RESTORE, "-a", "-t", table, "-f", "-", dump],
                            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    return proc, (line.decode("utf-8") for line in proc.stdout)


def extract_inserts(dump, table, out_dir):
    proc, lines = stream(dump, table)
    path = os.path.join(out_dir, f"legacy_{table}.csv")
    rows = 0
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        header_written = False
        buf = None
        for line in lines:
            if buf is None:
                if not line.startswith("INSERT INTO"):
                    continue
                buf = line
            else:
                buf += line
            # A statement is complete when its quotes balance and it ends with ");"
            if buf.count("'") % 2 == 0 and buf.rstrip().endswith(");"):
                m = HEAD.match(buf)
                cols = [c.strip().strip('"') for c in m.group(2).split(",")]
                body = buf[m.end():].rstrip()
                body = body[:-2]  # drop ");"
                vals = parse_values(body, keep_null=True)
                if len(vals) != len(cols):
                    raise ValueError(f"{table}: {len(vals)} values for {len(cols)} columns: {buf[:200]}")
                extra = []
                if table == "KeyboardQuestionAnswerStatistic":
                    # NULL = the client sent no answer text (logging defect from October 2024), not an empty answer
                    extra = ["0" if vals[cols.index("AnswerLatex")] is None else "1"]
                vals = ["" if v is None else v for v in vals]
                if not header_written:
                    writer.writerow(cols + (["AnswerLogged"] if extra else []))
                    header_written = True
                writer.writerow(vals + extra)
                rows += 1
                buf = None
    proc.wait()
    return rows


def extract_copy(dump, table, out_dir):
    proc, lines = stream(dump, table)
    path = os.path.join(out_dir, f"v3_{table}.csv")
    rows = 0
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        inside = False
        for line in lines:
            if not inside:
                m = re.match(r'^COPY public\."?([^" ]+)"? \((.*?)\) FROM stdin;', line)
                if m:
                    writer.writerow([c.strip().strip('"') for c in m.group(2).split(",")])
                    inside = True
                continue
            if line.startswith("\\."):
                break
            vals = line.rstrip("\r\n").split("\t")
            vals = ["" if v == "\\N" else COPY_ESC.sub(lambda m: COPY_MAP.get(m.group(1), m.group(1)), v)
                    for v in vals]
            writer.writerow(vals)
            rows += 1
    proc.wait()
    return rows


def main():
    legacy, v3, out_dir = sys.argv[1:4]
    os.makedirs(out_dir, exist_ok=True)
    only = set(sys.argv[4:])
    for t in LEGACY_TABLES:
        if only and t not in only:
            continue
        print("legacy", t, extract_inserts(legacy, t, out_dir), flush=True)
    for t in V3_TABLES:
        if only and ("v3:" + t) not in only:
            continue
        print("v3", t, extract_copy(v3, t, out_dir), flush=True)


if __name__ == "__main__":
    main()
