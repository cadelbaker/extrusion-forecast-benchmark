"""Stage 26 (review item R4): flagging film at EQUAL flagged share, QRF mixture against the floor.

Run:  .venv\\Scripts\\python.exe src\\s26_equal_flags.py     Needs stages 1, 5, 7, 11, s15, s16, s18, s19. About a minute; nothing is fitted.
POST HOC, folds 1-5 only. Design, written before scoring
  Event: reported (calculated) thickness more than 0.5 um from the setpoint, as in s19. Score: forecast probability of that event.
  Film: wound film located on rolls as in s19, weighted by feet; also the running readings, weighted equally.
  Each forecast flags the highest-probability film until 1, 2, 2.7, 3.4, 5 or 10% of the total is flagged (2.7 and 3.4% are what the floor and
  the QRF mixture flagged at the 25% rule). Film tied at the cutoff is counted in proportion, so no forecast gains from tie order.
  Reported: share of outside film caught, share of flagged film that is outside, and the difference in share caught with a 95% block bootstrap
  (blocks of 200 forecast rows in time order, 1,000 draws, cutoff recomputed in every draw).
  Reading, fixed in advance: a clear advantage needs an interval above zero at the paper's own operating point (3.4%) for all wound film.
Writes outputs\\stage26\\equal_flags.csv
"""
import numpy as np
import pandas as pd

import v2_common as V
from s18_roll_map import FT, load, pieces
from s19_flag_rule import TOL, table

SHARES, REFS = (.01, .02, .027, .034, .05, .10), ("mix|qrf", "mix|table")


def curve(p, w, e, shares=SHARES):
    """Share of event weight caught when the top `share` of weight is flagged; ties split in proportion."""
    u, inv = np.unique(-p, return_inverse=True)
    W, H = np.bincount(inv, w), np.bincount(inv, w * e)
    return np.interp(np.array(shares) * W.sum(), np.r_[0, np.cumsum(W)], np.r_[0, np.cumsum(H)]) / max(H.sum(), 1e-9)


def main():
    out, A = V.stage_dir("stage26"), table()
    X = A[A.ok].sort_values("Datum").assign(w=1.0, e=lambda d: d.out.astype(float))
    D = load()
    P = pd.concat([pieces(D, w) for w in ("113", "114")], ignore_index=True)
    F = A.sort_values("Datum").drop_duplicates("target", keep="last").rename(columns={"Datum": "made"})
    P = P.merge(F.drop(columns=["ok"]), left_on="Datum", right_on="target", how="left")
    P = P[P.made.notna() & (P.regime_now != "off")].sort_values("Datum")
    P["w"], P["e"] = (P.m1 - P.m0) * FT, ((P.y_now - P.setpoint).abs().round(3) > TOL + 1e-3).astype(float)
    S = {"wound film, all": P, "wound film, steady": P[P.regime_now == "steady"], "wound film, startup or recipe change": P[P.regime_now != "steady"], "running readings, all": X, "running readings, steady now": X[X.now == "steady"]}
    R = []
    for g, d in S.items():
        w, e = d.w.to_numpy(), d.e.to_numpy()
        rowid = pd.factorize(d.Datum)[0]
        blk = rowid // V.BLOCK
        nb = blk.max() + 1
        rng = np.random.default_rng(V.BOOT_SEED)
        cnt = [np.bincount(rng.integers(0, nb, nb), minlength=nb)[blk] for _ in range(1000)]
        p = {n: d["p|" + n].to_numpy() for n in ("floor",) + REFS}
        C = {n: curve(p[n], w, e) for n in p}
        B = {n: np.array([curve(p[n], w * c, e) for c in cnt]) for n in p}
        base = (w * e).sum() / w.sum()
        for n in p:
            q = np.percentile(B[n] - B["floor"], [2.5, 97.5], axis=0)
            for j, s in enumerate(SHARES):
                R.append({"rows": g, "outside_share": base, "forecast": n, "flagged": s, "caught": C[n][j], "right": C[n][j] * base / s, "caught_minus_floor": C[n][j] - C["floor"][j], "lo": q[0, j], "hi": q[1, j]})
    R = pd.DataFrame(R)
    R.to_csv(out / "equal_flags.csv", index=False)
    pd.set_option("display.width", 200)
    print(R[R.forecast != "floor"].round(3).to_string()); print(R[R.forecast == "floor"].iloc[:, :6].round(3).to_string())


if __name__ == "__main__":
    main()
