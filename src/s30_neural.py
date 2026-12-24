"""Stage 30: do neural networks change the picture? A feed-forward and a recurrent quantile network on the same folds.

Run:  python src\\s30_neural.py [--folds 1 2 3 4 5]     Needs PyTorch (not in requirements.txt; only this script uses it) and stages 1, 5, 7.
POST HOC robustness check, folds 1-5 only; the test set is not read. Design, written before anything was scored
  Inputs: every retained process input plus the state inputs, standardized with the fit block (mean, standard deviation) and clipped at +/-5.
  Target: thickness minus setpoint; 21 quantiles that cannot cross (lowest level plus positive steps); mean pinball loss.
  mlp   two hidden layers on the current row, as the tree models see it. Six settings (width 64 or 256; dropout 0 or 0.2; learning rate 1e-3,
        plus width 256 at 3e-4 with either dropout), chosen by mean pinball loss on the calibration block.
  gru   one recurrent layer over the last 30 rows (about 65 min) of the same segment, so it can see trends. Width 64 or 128, chosen the same way.
  Adam, batches of 1,024 (gru 512), early stopping on the last 10% of the fit block (20-row gap), patience 4, at most 40 epochs (gru 15), seed 42.
  Scored alone and inside the floor mixture, weights as in the paper. Differences with the 200-row block bootstrap.
Writes artifacts_v2\\stage30\\*.joblib and outputs\\stage30\\*.csv
"""
import argparse
import copy
import time

import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn

import v2_common as V
from s4b_switch import hybrid
from s5b_blend import choose_weights, mixture, p_bin
from s9_ensemble import p_change

TAU, L = torch.tensor(V.TAUS, dtype=torch.float32), 30
CFG = {"mlp": [(64, 0., 1e-3), (64, .2, 1e-3), (256, 0., 1e-3), (256, .2, 1e-3), (256, 0., 3e-4), (256, .2, 3e-4)], "gru": [(64, 0., 1e-3), (128, 0., 1e-3)]}


class Net(nn.Module):
    def __init__(self, kind, d, w, drop):
        super().__init__()
        self.kind = kind
        if kind == "mlp":
            self.body = nn.Sequential(nn.Linear(d, w), nn.ReLU(), nn.Dropout(drop), nn.Linear(w, w), nn.ReLU(), nn.Dropout(drop))
        else:
            self.inp, self.rnn = nn.Linear(d, w), nn.GRU(w, w, batch_first=True)
        self.out = nn.Linear(w, len(TAU))

    def forward(self, x):
        h = self.body(x) if self.kind == "mlp" else self.rnn(torch.relu(self.inp(x)))[0][:, -1]
        o = self.out(h)
        return o[:, :1] + torch.cat([torch.zeros_like(o[:, :1]), torch.cumsum(nn.functional.softplus(o[:, 1:]), 1)], 1)


def data(k):
    b, f = joblib.load(V.ART2 / "base.joblib"), joblib.load(V.ART2 / "folds" / f"fold{k}.joblib")
    X, M = b["X"], b["meta"]
    sp = X["ST110_VAREx_0_SDickeSoll"].fillna(f["median"]["ST110_VAREx_0_SDickeSoll"]).to_numpy(float)
    y, now = M["y_now"].to_numpy(float), np.asarray(f["regime_now"])
    y = np.where(np.isnan(y), sp, y)
    seg = M["segment"].to_numpy()
    st = np.column_stack([y, y - sp, np.log1p(np.nan_to_num(np.asarray(f["mins_in_regime"], float)))] + [(now == r) * 1.0 for r in V.REGIMES])
    Z = np.column_stack([X[f["features"]].fillna(f["median"]).to_numpy(np.float32), st.astype(np.float32)])
    fit = f["idx"]["fit"]
    mu, sd = Z[fit].mean(axis=0), Z[fit].std(axis=0)
    Z = np.clip((Z - mu) / np.where(sd > 1e-6, sd, 1), -5, 5).astype(np.float32)
    start = np.maximum.accumulate(np.where(np.r_[True, seg[1:] != seg[:-1]], np.arange(len(seg)), 0))
    return torch.from_numpy(Z), start, sp, f["idx"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    ap.add_argument("--kinds", nargs="+", default=["mlp", "gru"])
    a = ap.parse_args()
    if V.FINAL_FOLD in a.folds:
        raise SystemExit("fold 0 holds the test month; folds 1-5 only.")
    root, out = V.ART2 / "stage30", V.stage_dir("stage30")
    root.mkdir(parents=True, exist_ok=True)
    for kind in a.kinds:
        for k in a.folds:
            fp = root / f"fold{k}_{kind}.joblib"
            if fp.exists():
                continue
            t0 = time.time()
            Z, start, sp, idx = data(k)
            f = V.load_fold(k, need_X=False)
            tr, es = V.es_split(len(idx["fit"]))
            res = {p: f[p]["y"] - f[p]["meta"]["setpoint"].to_numpy(float) for p in V.FOLD_PARTS}
            s = float(np.std(res["fit"][tr]))
            T = {p: torch.tensor(res[p] / s, dtype=torch.float32) for p in V.FOLD_PARTS}
            off = np.arange(-L + 1, 1)

            def get(rows):
                return Z[rows] if kind == "mlp" else Z[np.maximum(rows[:, None] + off, start[rows][:, None])]

            def loss(q, y):
                d = y[:, None] - q
                return torch.maximum(TAU * d, (TAU - 1) * d).mean()

            def predict(m, rows):
                m.eval()
                with torch.no_grad():
                    return torch.cat([m(get(rows[i:i + 4096])) for i in range(0, len(rows), 4096)])
            ok, best, log = V.scored_mask(f["cal"]["meta"]), None, []
            for w, dr, lr in CFG[kind]:
                torch.manual_seed(V.SEED)
                rng = np.random.default_rng(V.SEED)
                m = Net(kind, Z.shape[1], w, dr)
                opt, bs = torch.optim.Adam(m.parameters(), lr=lr), 1024 if kind == "mlp" else 512
                top, keep, bad = np.inf, None, 0
                for ep in range(40 if kind == "mlp" else 15):
                    m.train()
                    pm = rng.permutation(tr)
                    for i in range(0, len(pm), bs):
                        j = pm[i:i + bs]
                        opt.zero_grad()
                        loss(m(get(idx["fit"][j])), T["fit"][j]).backward()
                        nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                        opt.step()
                    e = loss(predict(m, idx["fit"][es]), T["fit"][es]).item()
                    if e < top - 1e-5:
                        top, keep, bad = e, copy.deepcopy(m.state_dict()), 0
                    else:
                        bad += 1
                        if bad >= 4:
                            break
                m.load_state_dict(keep)
                qc = predict(m, idx["cal"])
                c = loss(qc[ok], T["cal"][ok]).item()
                log.append({"fold": k, "kind": kind, "width": w, "dropout": dr, "lr": lr, "epochs": ep + 1, "cal_pinball": c * s, "minutes": (time.time() - t0) / 60})
                print(log[-1], flush=True)
                if best is None or c < best[0]:
                    best = c, qc.numpy() * s, predict(m, idx["eval"]).numpy() * s
            pd.DataFrame(log).to_csv(out / "fit_log.csv", mode="a", header=not (out / "fit_log.csv").exists(), index=False)
            joblib.dump({p: V.clean_q(q + f[n]["meta"]["setpoint"].to_numpy(float)[:, None]).astype("float32") for p, n, q in (("cal_q", "cal", best[1]), ("eval_q", "eval", best[2]))}, fp, compress=3)
    if not all((root / f"fold{k}_{kind}.joblib").exists() for k in range(1, 6) for kind in ("mlp", "gru")):
        return
    J, M, F = {}, {}, []
    for k in range(1, 6):
        f = V.load_fold(k, need_X=False)
        mc, me, yc, ye = f["cal"]["meta"], f["eval"]["meta"], f["cal"]["y"], f["eval"]["y"]
        P = joblib.load(V.ART2 / "stage5" / f"fold{k}_proba.joblib")
        gc, ge = p_bin(p_change(P["proba_cal"]["full"], mc)), p_bin(p_change(P["proba"]["full"], me))
        Fc, Fe = V.clean_q(hybrid(f, "cal")), V.clean_q(hybrid(f, "eval"))
        Q = {"floor": Fe}
        for n, p in (("qrf", V.ART2 / "stage7" / f"fold{k}" / "qrf.joblib"), ("mlp", root / f"fold{k}_mlp.joblib"), ("gru", root / f"fold{k}_gru.joblib")):
            q = joblib.load(p)
            Mc, Me = V.clean_q(q["cal_q"]), V.clean_q(q["eval_q"])
            w = choose_weights(mixture, Fc, Mc, yc, V.scored_mask(mc), gc)
            Q["alone|" + n], Q["mix|" + n] = Me, V.clean_q(mixture(Fe, Me, np.array([w.get(x, 0.0) for x in ge])))
        for n, x in Q.items():
            J.setdefault(n, []).append(np.nan_to_num(V.row_scores(ye, x)["crps_grid"]))
        for g, m in V.groups(me, ye).items():
            if g in ("all", "running", "changing", "unchanged"):
                M.setdefault(g, []).append(m)
        F.append({"fold": k, **{n: J[n][-1][V.scored_mask(me)].mean() for n in Q}})
    F = pd.DataFrame(F).set_index("fold").T
    F.insert(0, "mean", F.mean(axis=1))
    F.to_csv(out / "by_fold.csv", index_label="forecast")
    J, M = {n: np.concatenate(v) for n, v in J.items()}, {g: np.concatenate(v) for g, v in M.items()}
    R = [{"forecast": n, "minus": r, "group": g, "crps": J[n][m].mean(), **dict(zip(("diff", "lo", "hi"), V.boot_ci(J[n] - J[r], m)))} for g, m in M.items() for n in J for r in ("floor", "mix|qrf") if n != r]
    pd.DataFrame(R).to_csv(out / "paired.csv", index=False)
    V.save_run_config(out, "s30_neural.py", {"post_hoc": True, "settings": CFG, "history_rows": L, "torch": torch.__version__})
    pd.set_option("display.width", 200)
    print(F.round(3).to_string()); print(pd.DataFrame(R).round(3).to_string())


if __name__ == "__main__":
    main()
