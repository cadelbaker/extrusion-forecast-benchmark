# Provenance: the freeze before the test run

This repository starts from a clean first commit. The study itself was developed on the `journal-study`
branch of `cadelbaker/extrusion-twin`. The commits that show the order of events are:

| Commit | Local time (US Central) | What it records |
|---|---|---|
| `55f703e` | 2026-12-18 14:58 | Scripts for stages 9-13, before stage 9 was run |
| `24d179e` | 2026-12-18 15:00 | Finalists frozen (`outputs/stage10/finalists.json`) |
| `697d4f2` | 2026-12-18 15:42 | Single test run and `outputs/test_log.csv` |

`provenance/journal-study.bundle` holds the original commits, with their original hashes, from the start of
the journal study onward. It builds on commit `f50a07e` of `extrusion-twin`. To inspect it:

```
git clone https://github.com/cadelbaker/extrusion-twin.git
cd extrusion-twin
git fetch <path-to>/journal-study.bundle journal-study:journal-study
git show 24d179e
git diff 24d179e 697d4f2 -- outputs/stage10/finalists.json
```

The last command prints nothing: the finalists did not change between the freeze and the test run.
Commit times are set by the author's computer, so they document the order of work; they are not an
independent timestamp.

# Earlier use of the test month

The test month (22 May to 25 June 2019) is also the test set of an earlier course project by the same author.
That project scored an NGBoost ensemble, LightGBM and simple baselines on it, and found that most interval
misses occurred around regime changes. Those predictions and scores were not used to fit models or to choose
settings, weights or finalists here. They appear for context, unedited, in:

- `outputs/stage1/frozen_test_*.csv` (rescored to check that the new code reproduces the old scores)
- `outputs/stage11/test_leaderboard.csv` and `outputs/stage13/table1_test_leaderboard.*` (rows "frozen (class paper)")

Validation-block comparisons with the same earlier models are in the stage 2 and stage 3 tables.
None of these rows is part of the journal results or of the tests H1 and H2.

# Post hoc run on the test month

One forecast was scored on the test month after the run recorded in `697d4f2`: the transition-table mixture (`mix|clf_regime`), by
`src/s21_test_table.py`, on 2026-12-23 at 23:20 US Central (2026-12-24 05:20 UTC). The script, with its plan, was written before the score
was seen and refuses to run twice; its hash is in the line it added to `outputs/test_log.csv`. The results of the six frozen finalists on
this month were already known, so the score is post hoc and is not part of H1 or H2. The pre-specified forecast is unchanged.

Stages 16, 21 (`s21b_where.py`) and 25 also read stored test forecasts to regroup scores or recompute intervals. They score no new forecast.
