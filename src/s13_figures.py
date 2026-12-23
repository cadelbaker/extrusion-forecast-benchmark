"""Stage 13: journal figures and tables from stages 8-12 (no fitting, no new test touch).

Run:  .venv\\Scripts\\python.exe src\\s13_figures.py             (after stage 12)
      .venv\\Scripts\\python.exe src\\s13_figures.py --dry-run   (reads the quick / dry-run outputs; layout check only)
Writes outputs\\stage13\\fig*.png (300 dpi) and fig*.pdf, and table*.csv / table*.tex (booktabs).
Style: grayscale-safe (identity by marker and line style, never by color alone), serif 8 pt,
widths for MDPI: one column 8.5 cm, full width 17 cm.
Figures:
  fig1_rolling_folds      eval CRPS by rolling fold: floor, LightGBM alone, NGBoost alone, primary forecast
  fig2_horizon_skill      skill over the floor vs lead time (all rows; running rows), 95% intervals
  fig3_test_vs_floor      test: each finalist minus the floor, by row group, 95% intervals
  fig4_reliability        test: observed share below each predicted quantile (all rows)
  fig5_test_example       test: the first line start in the test period, primary forecast bands vs observed
  fig6_shap_width         TreeSHAP: inputs that set the 95% width, steady vs startup
Tables: table1_test_leaderboard, table2_hypotheses, table3_candidates (rolling folds), table4_horizon, table5_alerts.
"""
import argparse

import joblib
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import v2_common as V  # noqa: E402

CM = 1 / 2.54
ONE, TWO = 8.5 * CM, 17 * CM
INK, MID, LIGHT = "0.0", "0.45", "0.72"
STYLES = [dict(color=INK, marker="o", ls="-"), dict(color=MID, marker="s", ls="--"),
          dict(color=INK, marker="^", ls=":"), dict(color=MID, marker="D", ls="-."), dict(color=LIGHT, marker="v", ls="-")]
NICE = {"floor": "Floor (no model)", "model|ngb_g1": "NGBoost alone", "model|lgb_g0": "LightGBM alone",
        "model|lgb_g1": "LightGBM, gated", "mix|lgb_g0": "Floor + LightGBM", "mix|lgb_g1": "Floor + gated LightGBM",
        "mix|vinc_top3": "Floor + top-3 ensemble", "mix|vinc_all": "Floor + 7-model ensemble", "vinc_all": "7-model ensemble",
        "vinc_top3": "Top-3 ensemble", "mix|qrf": "Floor + QRF", "model|qrf": "QRF alone", "mix|ngb_g1": "Floor + NGBoost",
        "mix|cat_mq": "Floor + CatBoost MQ", "mix|xgb_mq": "Floor + XGBoost MQ", "mix|cat_unc": "Floor + CatBoost Gauss.",
        "lgb": "LightGBM", "mix": "Floor + LightGBM"}


def nice(x):
    return NICE.get(x, x)


def setup():
    plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7,
                         "ytick.labelsize": 7, "legend.fontsize": 7, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": "0.9", "grid.linewidth": 0.5, "lines.linewidth": 1.2,
                         "lines.markersize": 4, "savefig.dpi": 300, "savefig.bbox": "tight", "axes.axisbelow": True})


def save(fig, out, name):
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}")
    plt.close(fig)


def tex(df, out, name, caption, floatfmt="%.3f"):
    df.to_csv(out / f"{name}.csv", index=False)
    body = df.to_latex(index=False, float_format=lambda v: floatfmt % v, escape=True)
    body = body.replace("\\toprule", "\\toprule").replace("|", "$|$")
    (out / f"{name}.tex").write_text(f"% {caption}\n{body}")


def fig1(src, out, primary):
    c = pd.read_csv(src["s9"] / "candidates.csv").set_index("forecast")
    folds = [x for x in c.columns if x.startswith("fold") and x[4:].isdigit()]
    show = [x for x in ["floor", "model|ngb_g1", "model|lgb_g0", primary] if x in c.index]
    fig, ax = plt.subplots(figsize=(ONE, 5.5 * CM))
    xs = [int(f[4:]) for f in folds]
    for st, m in zip(STYLES, dict.fromkeys(show)):
        ax.plot(xs, c.loc[m, folds].to_numpy(float), label=nice(m), **st)
    ax.set_xticks(xs)
    ax.set_xlabel("Rolling-origin fold")
    ax.set_ylabel("CRPS (µm)")
    ax.legend(frameon=False, ncol=1, loc="best")
    save(fig, out, "fig1_rolling_folds")


def fig2(src, out):
    p = pd.read_csv(src["s8"] / "horizon_paired.csv")
    fig, axs = plt.subplots(1, 2, figsize=(TWO, 5.5 * CM), sharey=False)
    for ax, g, title in zip(axs, ("all", "running"), ("All scored rows", "Line running (target > 0)")):
        for st, n in zip(STYLES, ("lgb", "mix")):
            t = p[(p.group == g) & (p.forecast == n)].sort_values("horizon_min")
            sk = 1 - t.crps / t.crps_floor
            lo, hi = -t.hi / t.crps_floor, -t.lo / t.crps_floor
            ax.errorbar(t.horizon_min, sk, yerr=[sk - lo, hi - sk], capsize=2, label=nice(n), **st)
        ax.axhline(0, color=INK, lw=0.6)
        ax.set_title(title)
        ax.set_xlabel("Forecast horizon (min)")
        ax.set_xticks(sorted(p.horizon_min.unique()))
    axs[0].set_ylabel("Skill over the floor (1 - CRPS/CRPS$_{floor}$)")
    axs[0].legend(frameon=False)
    save(fig, out, "fig2_horizon_skill")


def fig3(src, out):
    g = pd.read_csv(src["s11"] / "test_groups_vs_floor.csv")
    groups = [x for x in ("all", "running", "unchanged", "changing") if x in set(g.group)]
    names = list(dict.fromkeys(g.a))
    label = {"all": "All scored rows", "running": "Line running", "unchanged": "Regime unchanged",
             "changing": "Regime changes"}
    fig, axs = plt.subplots(2, 2, figsize=(TWO, (4 + 1.1 * len(names)) * CM), sharey=True)
    yy = np.arange(len(names))[::-1]
    for ax, grp in zip(axs.ravel(), groups):
        t = g[g.group == grp].set_index("a").loc[names]
        ax.errorbar(t["diff"], yy, xerr=[t["diff"] - t.ci_lo, t.ci_hi - t["diff"]], fmt="o", color=INK, capsize=2)
        ax.axvline(0, color=MID, lw=0.8, ls="--")
        ax.set_title(f"{label[grp]} (n = {int(t.n.iloc[0]):,})")
        ax.set_yticks(yy, [nice(n) for n in names])
    for ax in axs[1]:
        ax.set_xlabel("CRPS minus floor (µm)")
    for ax in axs.ravel()[len(groups):]:
        ax.set_visible(False)
    fig.tight_layout()
    save(fig, out, "fig3_test_vs_floor")


def fig4(src, out, names):
    r = pd.read_csv(src["s11"] / "test_reliability.csv")
    r = r[r.group == "all"]
    fig, ax = plt.subplots(figsize=(ONE, ONE))
    ax.plot([0, 1], [0, 1], color=LIGHT, lw=0.8)
    for st, n in zip(STYLES, names):
        t = r[r.model == n]
        ax.plot(t.tau, t.observed, label=nice(n), ms=3, **st)
    ax.set_xlabel("Nominal quantile level")
    ax.set_ylabel("Observed share below the quantile")
    ax.set_aspect("equal")
    ax.legend(frameon=False, loc="upper left")
    save(fig, out, "fig4_reliability")


def fig5(src, out, primary):
    d = joblib.load(src["a11"] / "final_forecasts.joblib")
    me, y = d["meta"], d["y"]
    rn = me["regime_now"].to_numpy()
    starts = np.flatnonzero((rn[1:] == "startup") & (rn[:-1] != "startup")) + 1
    if not len(starts):
        return
    s = starts[0]
    t = me["Datum"].to_numpy()
    w = np.flatnonzero((t >= t[s] - np.timedelta64(3, "h")) & (t <= t[s] + np.timedelta64(5, "h")) & (me.segment.to_numpy() == me.segment.iloc[s]))
    lag = pd.to_timedelta(me["lag_minutes"].to_numpy()[w], unit="m")
    tt = pd.to_datetime(t[w]) + lag                    # plot at the time the target refers to
    Qp, Qf = V.clean_q(d["finalists"][primary])[w], V.clean_q(d["finalists"]["floor"])[w]
    i025, i25, i50, i75, i975 = (V.tau_index(x) for x in (0.025, 0.25, 0.5, 0.75, 0.975))
    fig, ax = plt.subplots(figsize=(TWO, 6 * CM))
    ax.fill_between(tt, Qp[:, i025], Qp[:, i975], color="0.85", lw=0, label=f"{nice(primary)}: 95% interval", step="mid")
    ax.fill_between(tt, Qp[:, i25], Qp[:, i75], color="0.65", lw=0, label="50% interval", step="mid")
    ax.plot(tt, Qp[:, i50], color=MID, lw=1.0, label="Median")
    ax.plot(tt, Qf[:, i975], color=INK, lw=0.8, ls=":", label="Floor 95% bounds")
    ax.plot(tt, Qf[:, i025], color=INK, lw=0.8, ls=":")
    ax.plot(tt, y[w], color=INK, lw=0, marker=".", ms=2.5, label="Observed")
    ax.set_ylabel("Film thickness (µm)")
    ax.set_xlabel("Time (target time, 10-12 min after the forecast)")
    ax.legend(frameon=False, ncol=3, loc="upper left", bbox_to_anchor=(0, 1.22))
    fig.autofmt_xdate()
    save(fig, out, "fig5_test_example")


def fig6(src, out):
    s = pd.read_csv(src["s12"] / "shap_top.csv")
    s = s[s.ranked_by == "mean_abs_shap_width95"]
    regs = [r for r in ("steady", "startup") if r in set(s.regime_now)]
    fig, axs = plt.subplots(len(regs), 1, figsize=(TWO * 0.75, 5.2 * CM * len(regs)))
    for ax, rg in zip(np.atleast_1d(axs), regs):
        t = s[s.regime_now == rg].nlargest(8, "mean_abs_shap_width95")[::-1]
        ax.barh(range(len(t)), t.mean_abs_shap_width95, color=MID, height=0.6)
        ax.set_yticks(range(len(t)), [c.replace("ST110_VAR", "").replace("_", " ") for c in t.feature], fontsize=6)
        ax.set_title(f"regime now: {rg}")
        ax.set_xlabel("Mean |SHAP| on the 95% width (µm)")
        ax.grid(axis="y", visible=False)
    fig.tight_layout()
    save(fig, out, "fig6_shap_width")


def tables(src, out):
    lb = pd.read_csv(src["s11"] / "test_leaderboard.csv")
    lb["model"] = [nice(m) for m in lb.model]
    tex(lb[["model", "n", "crps_grid", "mae", "cov50", "cov80", "cov95", "width95", "winkler95"]]
        .rename(columns={"crps_grid": "CRPS"}), out, "table1_test_leaderboard", "Test set, all scored rows")
    h = pd.read_csv(src["s11"] / "test_hypotheses.csv")
    h["a"], h["b"] = [nice(x) for x in h.a], [nice(x) for x in h.b]
    tex(h[["hypothesis", "a", "b", "a_mean", "b_mean", "diff", "ci_lo", "ci_hi", "dm_p", "holm_p"]], out,
        "table2_hypotheses", "Pre-registered tests on the test set")
    c = pd.read_csv(src["s9"] / "candidates.csv")
    c["forecast"] = [nice(x) for x in c.forecast]
    tex(c.drop(columns=["family"]), out, "table3_candidates", "Rolling-origin folds 1-5, eval CRPS")
    hz = pd.read_csv(src["s8"] / "horizon_paired.csv")
    hz = hz[hz.group.isin(["all", "running", "changing"])]
    tex(hz[["horizon_min", "group", "forecast", "n", "crps", "crps_floor", "skill_vs_floor", "minus_floor", "lo", "hi"]],
        out, "table4_horizon", "Horizon sweep, folds 1-5 joined")
    a = pd.read_csv(src["s12"] / "alerts.csv")
    a["forecast"] = [nice(x) for x in a.forecast]
    tex(a[["r", "forecast", "events" if "events" in a else "event_rows", "episodes", "brier", "auprc", "auprc_lo", "auprc_hi",
           "fa_per_hour_at_recall80", "episodes_warned_at_0.5", "median_lead_min_at_0.5"]], out, "table5_alerts",
        "Out-of-tolerance alerts on the test set")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    q = args.dry_run
    src = {"s8": V.OUT / ("stage8_quick" if q else "stage8"), "s9": V.OUT / ("stage9_quick" if q else "stage9"),
           "s11": V.OUT / ("stage11_dry" if q else "stage11"), "s12": V.OUT / ("stage12_dry" if q else "stage12"),
           "a11": V.ART2 / ("stage11_dry" if q else "stage11")}
    out = V.stage_dir("stage13_dry" if q else "stage13")
    setup()
    d = joblib.load(src["a11"] / "final_forecasts.joblib")
    primary = d["primary"]
    names = [primary] + [n for n in ("floor", "model|ngb_g1", "model|lgb_g0") if n in d["finalists"] and n != primary]
    done = []
    for name, fn in (("fig1", lambda: fig1(src, out, primary)), ("fig2", lambda: fig2(src, out)), ("fig3", lambda: fig3(src, out)),
                     ("fig4", lambda: fig4(src, out, names)), ("fig5", lambda: fig5(src, out, primary)),
                     ("fig6", lambda: fig6(src, out)), ("tables", lambda: tables(src, out))):
        try:
            fn()
            done.append(name)
        except FileNotFoundError as e:
            print(f"{name} skipped: {e.filename} not found")
    V.save_run_config(out, "s13_figures.py", {"dry_run": q, "primary": primary, "made": done})
    print(f"wrote {', '.join(done)} to {out}")


if __name__ == "__main__":
    main()
