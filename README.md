# extrusion-forecast-benchmark

Code and results for the journal study **"Regime-Change Prediction in Probabilistic Film-Thickness Forecasting: A Benchmark Against a No-Model Baseline on an Industrial Blown-Film Line"** (manuscript in preparation for MDPI *Processes*).

The study compares probabilistic 10-minute-ahead forecasts of the PLC-calculated average film thickness on a three-layer blown-film line: six learned models (LightGBM, NGBoost, quantile regression forest, XGBoost, CatBoost quantile and Gaussian, and their ensembles), regime-wise conformal corrections, and floor mixtures that switch to a learned model when a regime change is predicted, all against a no-model floor. Every choice is made on five rolling-origin folds; the finalists were frozen and committed before they were scored on the held-out test month (which earlier coursework had also used; see `PROVENANCE.md`).

## Data

The data are the public Kaggle dataset "Find a defect in the production extrusion line" (`extrusion.csv`). It is not redistributed here. Download it from
https://www.kaggle.com/datasets/podsyp/find-a-defect-in-the-production-extrusion-line
and place it at `data/extrusion.csv`.

## Setup (Windows, Python 3.11)

```
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Check the setup

Stages 1-3 overwrite their output tables, so check in a scratch clone: copy `outputs` to `outputs_ref`, run `s1_folds.py`, `s2_floors.py` and `s3_conformal.py`, then `python tools\check_rerun.py outputs_ref`.

## Run order

Each stage writes to `outputs\stageN\` and `artifacts_v2\` (not tracked). Most scripts accept `--quick` for a fast layout check; see each script's docstring.

| Stage | Script(s) | What it does |
|---|---|---|
| 1 | `s1_folds.py` | Rolling-origin folds 1-5 and the final split (fold 0) |
| 2 | `s2_floors.py` | No-model floors |
| 3 | `s3_conformal.py` | Conformal and recalibration variants |
| 4 | `s4_factorial.py`, `s4_analyze.py`, `s4b_switch.py`, `s4c_tuned.py` | LightGBM / NGBoost factorial, floor switch, tuned cells |
| 5 | `s5_anticipate.py`, `s5b_blend.py`, `s5c_extend.py` | Change classifier and floor mixtures |
| 6 | `s6_seeds.py`, `s6_analyze.py`, `s6_verify42.py` | Seed stability (42-46) |
| 7 | `s7_zoo.py`, `s7_analyze.py` | QRF, XGBoost, CatBoost (quantile and Gaussian) |
| 8 | `s8_horizon.py` | Horizon sweep, 2-20 min |
| 9 | `s9_ensemble.py` | All 26 candidates per fold |
| 10 | `s10_freeze.py` | Pre-declared selection rule; writes `outputs\stage10\finalists.json` |
| 11 | `s11_test.py` | **Single** test run of the frozen finalists, H1/H2 with Holm correction |
| 12 | `s12_ops.py` | Out-of-tolerance alerts and SHAP |
| 13 | `s13_figures.py`, `s13b_fig6_english.py` | Paper figures and tables |
| 14 | `s14_target_formula.py` | Checks that a material balance reproduces the reported thickness (training rows only) |
| 15 | `s15_classifier_floor.py`, `s15b_breakdown.py` | Post hoc, folds 1-5 only: mixtures driven by the change classifier with no learned thickness model (one of them was later scored on the test month, see stage 21) |
| 16 | `s16_alerts_groups.py` | Post hoc: alerts without stops, starts and setpoint changes; results by groups known at the forecast time (stored test forecasts, no new test forecast) |
| 17 | `s17_reliability_flag.py` | Post hoc: does the change classifier flag rows that are hard to forecast? |
| 18 | `s18_roll_map.py`, `s18b` to `s18d` | Descriptive: where on each roll the reported thickness left its tolerance |
| 19 | `s19_flag_rule.py`, `s19b_flag_tikz.py` | Post hoc example: flag film at a 25% estimated chance of leaving setpoint +/-0.5 um (folds only) |
| 20 | `s20_paper_facts.py` | Facts quoted in Sections 2.1 and 3.2 |
| 21 | `s21_test_table.py`, `s21b_where.py` | Post hoc: the transition-table mixture (`mix\|clf_regime`), which explains the gain of the pre-specified QRF mixture, scored once on the test month; plan written in the script beforehand. Do not run again |
| 22 | `s22_charts_tikz.py` | Fold chart and test chart with the transition-table mixture added, as LaTeX drawings |
| 23 | `s23_ablation.py`, `s23b_qrf_weights.py` | Post hoc, folds 1-5: the change classifier replaced by past transition rates, in the transition-table mixture and in the QRF mixture |
| 24 | `s24_classifier_skill.py` | Post hoc, folds 1-5: classifier skill with physical changes and timer expirations separated |
| 25 | `s25_block_length.py` | Post hoc: main intervals with 200-, 400- and 800-row bootstrap blocks (stored test forecasts, no new test forecast) |
| 26 | `s26_equal_flags.py` | Post hoc, folds 1-5: film flagged by the mixtures and the floor at equal flagged share |
| 27 | `s27_classifier_inputs.py` | Post hoc, folds 1-5: which inputs drive the change classifier, by kind of change |
| 28 | `s28_ceiling.py` | Post hoc, folds 1-5: error if the next regime, or part of the schedule, were known (not a usable forecast) |
| 29 | `s29_fair_models.py` | Post hoc, folds 1-5: QRF, XGBoost and CatBoost tuned with the budget LightGBM and NGBoost had; QRF with other seeds. Takes hours; `run_overnight.bat` starts it |
| 30 | `s30_neural.py` | Post hoc, folds 1-5: feed-forward and recurrent quantile networks (needs PyTorch, which `requirements.txt` does not list) |

## Test-set rule

The test month (fold 0 evaluation block) is refused by `v2_common.load_fold` unless `final=True`, and every access is logged to `outputs\test_log.csv`. `s11_test.py` was run once, after `finalists.json` was committed; it refuses to run again. Anything scored on the test set after that is post hoc.

The original freeze and test-run commits, and the earlier use of this month in a course project, are documented in `PROVENANCE.md`.

## Results

`outputs\stage1` to `outputs\stage30` hold the result tables, run configurations, figures and the test log used in the paper. A few tables also list models of an earlier course project for context; see `PROVENANCE.md`.

## Corrections after the test run

- 2026-12-23: false alarms per hour in `outputs\stage12\alerts.csv` were 8.3% too high, because the hours were counted at 2 min per row instead of 130 s. `s12_ops.py --alerts-only` recomputed them from the stored forecasts; nothing was refitted or rescored, and all other alert columns are unchanged.
- 2026-12-23: Figure 6 labels now follow the dataset's legend file.

## License

MIT (see `LICENSE`).
