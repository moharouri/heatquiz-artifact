# Heat Quiz artifact

Analysis scripts and aggregate results for the article

> M. Alarouri, W. Rohlfs: *Heat Quiz: six years of online practice in heat and mass transfer and its relation to
> exam results.* Institute of Heat and Mass Transfer (WSA), RWTH Aachen University.

Heat Quiz is a web platform for practising heat and mass transfer with multiple-choice questions, typed formulas
and clickable diagrams. The article analyses about 2.1 million answered questions recorded between December 2020
and September 2026 and relates the practice of one winter term to the results of the written exam.

## Contents

| Folder | Content |
| --- | --- |
| `analysis/` | The scripts that produce every number, table and figure of the article. |
| `analysis/exam_coding.csv` | Category and points of each sub-task of the course exams of 2014–2020 (no exam text). |
| `analysis/feedback_coding.csv` | Category of each message that learners sent about a question (ids only, no message text). |
| `generated/` | Aggregate results: `results.json`, `grades.json`, `alignment.json`, `classifier.json`, `grader.json`, and the LaTeX macros (`*.tex`) that hold every number quoted in the article. |
| `tables/` | The bodies of the tables of the article. |
| `figures/` | The data figures of the article (PDF and PNG). |

## What is not included

The raw records of the platform are not public. Browser keys, map keys and typed answers are pseudonymous personal
data, and the examination and bonus lists of the course are personal data. This repository therefore contains
aggregates only. Values that describe single learners appear only as unlabelled numbers behind the scatter plots and
distributions (for example the number of attempts per browser key), and no result is given for a group of fewer than
ten students. The exam papers and the text of the learners' messages are not included either.

## Scripts

The scripts were run in this order. `<data>` is a folder outside the repository that holds the extracted raw
records, and `<paper>` is the folder with `generated/`, `tables/` and `figures/`.

```bash
python -I analysis/extract.py <legacy dump> <current dump> <data>      # database dumps -> CSV files
python -I analysis/analyze.py <data> <paper>                           # use, questions, typed formulas, questionnaires, messages
python -I analysis/validate_classifier.py <data> <paper>               # test of the sorting of wrong formulas on artificial answers
node --experimental-transform-types analysis/grader_validation.mjs <data> <paper> shard 0 5   # ... shard 4 5
node --experimental-transform-types analysis/grader_validation.mjs <data> <paper> merge 5
python -I analysis/exams.py <exam folder> <data>/exam_subproblems.json # exam papers -> sub-tasks
python -I analysis/alignment.py <data>/exam_subproblems.json <data> <paper>
python -I analysis/grades.py <data> <exam lists> <paper>               # bonus points, practice and exam results
python -I analysis/make_tables.py <paper>
python -I analysis/plots.py <paper> <data>
```

Without the raw records, the last two steps can still be run on the files in `generated/`:
`python -I analysis/make_tables.py .` rebuilds the tables and `python -I analysis/plots.py .` redraws the data
figures. The exam figure is the exception, because it needs values per student.

| Script | Purpose |
| --- | --- |
| `extract.py`, `hqdata.py`, `xlsx.py` | Reading of the database dumps and of the course lists. |
| `analyze.py` | Main analysis; writes `generated/results.json` and `generated/numbers.tex`. |
| `symbolic.py` | Sorting of wrong typed formulas by the way they differ from the accepted solution (Appendix A of the article). `python -I analysis/symbolic.py` runs its self-test. |
| `validate_classifier.py` | Generates artificial wrong answers with one known error and tests the sorting on them. |
| `grader_validation.mjs`, `grader_worker.mjs` | Apply the mathematical comparison of answers of the current platform to the recorded wrong answers and to artificial answers (needs the source code of the platform). |
| `exams.py`, `alignment.py` | Kinds of task in the course exams and in the question bank. |
| `grades.py` | Links practice records to exam and bonus lists; writes aggregates only. |
| `verify_counts.py` | Independent recount of the main figures from the plain CSV files. |
| `make_tables.py`, `plots.py` | Tables and figures. |
| `screenshots.mjs` | Screenshots of the interface (needs a running local instance of the platform). |

Requirements: Python 3.12 or later with NumPy, SciPy and Matplotlib; Node.js 22 or later for the `.mjs` scripts.

## Terms

The scripts use some older names. A "player" or "key" is a random browser key, the "custom key" is the map key, a
"symbolic" question is a keyboard question, an "item" is a question, and "facility" is the first-attempt success
rate.

## Licence and contact

The scripts are released under the MIT licence (see `LICENSE`). Questions can be addressed to the authors at the
Institute of Heat and Mass Transfer, RWTH Aachen University.
