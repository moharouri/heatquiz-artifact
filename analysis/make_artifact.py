"""Assemble the public artifact of the paper (scripts and aggregates only) in a target folder.

Usage:
    python -I make_artifact.py <target_dir>

Copies a fixed list of files from the paper folder. Raw records, the exam and bonus lists (auswertung/), the sample
of real answers (analysis/validation/) and the manuscript are never copied. Existing files in the target that are not
part of the artifact (for example LICENSE and .git) are left alone.
"""
import json
import os
import re
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PAPER = os.path.dirname(HERE)
TARGET = os.path.abspath(sys.argv[1])

SCRIPTS = ["alignment.py", "analyze.py", "exams.py", "extract.py", "grades.py", "hqdata.py", "make_tables.py",
           "make_artifact.py", "plots.py", "symbolic.py", "validate_classifier.py", "verify_counts.py", "xlsx.py",
           "grader_validation.mjs", "grader_worker.mjs", "screenshots.mjs",
           "exam_coding.csv", "feedback_coding.csv"]
GENERATED = ["results.json", "grades.json", "alignment.json", "classifier.json", "grader.json",
             "numbers.tex", "grades.tex", "alignment.tex", "classifier.tex", "grader.tex", "derived.tex"]
# values of single students that no figure or table uses
DROP_KEYS = {"grades.json": ["retake_raw"]}


def copy(src, dst):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.copyfile(src, dst)


# start from clean artifact folders so that files removed from the lists above disappear from the target
for folder in ("analysis", "generated", "tables", "figures"):
    shutil.rmtree(os.path.join(TARGET, folder), ignore_errors=True)

for name in SCRIPTS:
    copy(os.path.join(HERE, name), os.path.join(TARGET, "analysis", name))
for name in GENERATED:
    src, dst = os.path.join(PAPER, "generated", name), os.path.join(TARGET, "generated", name)
    if name in DROP_KEYS:
        data = json.load(open(src, encoding="utf-8"))
        for key in DROP_KEYS[name]:
            data.pop(key, None)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        json.dump(data, open(dst, "w", encoding="utf-8", newline="\n"), indent=1)
    else:
        copy(src, dst)
for name in sorted(os.listdir(os.path.join(PAPER, "tables"))):
    if name.endswith(".tex"):
        copy(os.path.join(PAPER, "tables", name), os.path.join(TARGET, "tables", name))
for name in sorted(os.listdir(os.path.join(PAPER, "figures"))):
    if re.fullmatch(r"fig_(?!ui_)\w+\.(pdf|png)", name):          # data figures; screenshots stay out
        copy(os.path.join(PAPER, "figures", name), os.path.join(TARGET, "figures", name))
copy(os.path.join(HERE, "artifact_readme.md"), os.path.join(TARGET, "README.md"))
with open(os.path.join(TARGET, ".gitignore"), "w", encoding="utf-8", newline="\n") as fh:
    fh.write("__pycache__/\n*.pyc\n")

# safety net: nothing that looks like an identifier may end up in the artifact
PATTERNS = {"e-mail address": r"[\w.+-]+@[\w-]+\.[a-z]{2,}", "key with HQ prefix": r"\bHQ\d{4,}\b",
            "UUID": r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-"}
problems, n_files, n_bytes = [], 0, 0
for root, dirs, files in os.walk(TARGET):
    dirs[:] = [d for d in dirs if d != ".git"]
    for name in files:
        path = os.path.join(root, name)
        n_files += 1
        n_bytes += os.path.getsize(path)
        if name.endswith((".pdf", ".png")) or name == "LICENSE":
            continue
        text = open(path, encoding="utf-8", errors="replace").read()
        for label, pattern in PATTERNS.items():
            if name == "make_artifact.py" and label == "e-mail address":
                continue
            if re.search(pattern, text):
                problems.append(f"{os.path.relpath(path, TARGET)}: {label}")
if problems:
    raise SystemExit("possible identifiers found, do not publish:\n  " + "\n  ".join(problems))
print(f"artifact written to {TARGET}: {n_files} files, {n_bytes / 1e6:.1f} MB, no identifiers found")
