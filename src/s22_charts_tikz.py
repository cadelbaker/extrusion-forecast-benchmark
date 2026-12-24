"""Stage 22: the fold chart and the test chart with the transition-table mixture (post hoc) added, as TikZ (no image upload needed).
Run: .venv\\Scripts\\python.exe src\\s22_charts_tikz.py   Reads stages 9, 11, 15, 21. Writes outputs\\stage22\\fig_folds.tex, fig_test_groups.tex"""
import pandas as pd
import v2_common as V

TAB, LEAD = "mix|clf_regime", "mix|qrf"


def folds():
    c = pd.read_csv(V.OUT / "stage9" / "candidates.csv").set_index("forecast")
    r = pd.read_csv(V.OUT / "stage15" / "by_fold.csv", index_col=0).loc[TAB]
    f = [f"fold{k}" for k in range(1, 6)]
    S = [("LightGBM alone", c.loc["model|lgb_g0", f], "black!60,densely dotted", "circle,fill=white,draw=black!60", "above"), ("NGBoost alone", c.loc["model|ngb_g1", f], "black!45,dashed", "rectangle,fill=black!45", "below"),
         ("Floor (no model)", c.loc["floor", f], "black", "circle,fill=black", ""), ("Transition-table mixture (post hoc)", r[f], "tab,dash dot", "rectangle,rotate=45,fill=tab", ""),
         ("QRF mixture (pre-specified)", c.loc[LEAD, f], "lead,line width=1.4pt", "circle,fill=lead", "")]
    X, Y = (lambda k: 1.5 * k - 1.2), (lambda v: (v - 1.9) * 5)
    L = [r"\begin{tikzpicture}[font=\footnotesize]", r"\definecolor{lead}{HTML}{1F5FB0}\definecolor{tab}{HTML}{D9662B}"]
    L.append(rf"\foreach \v in {{2.0,2.2,2.4,2.6,2.8}} \draw[black!12] (0,{{(\v-1.9)*5}}) -- (6.7,{{(\v-1.9)*5}}) node[left,black] at (-.05,{{(\v-1.9)*5}}) {{\v}};")
    L.append(r"\draw (0,5.1) -- (0,0) -- (6.7,0);\foreach \k in {1,...,5} \draw ({1.5*\k-1.2},0) -- ++(0,-.08) node[below] {\k};")
    L.append(r"\node at (3.3,-.8) {Rolling-origin fold};\node[rotate=90] at (-.95,2.5) {CRPS ($\mu$m)};")
    for i, (n, v, ln, mk, _) in enumerate(S):
        p = [f"({X(k):.2f},{Y(x):.2f})" for k, x in enumerate(v, 1)]
        L.append(rf"\draw[line width=.9pt,{ln}] {'--'.join(p)};\foreach \p in {{{','.join('{' + q + '}' for q in p)}}} \node[{mk},inner sep=1.6pt] at \p {{}};")
        y = 4.6 - .5 * i
        L.append(rf"\draw[line width=.9pt,{ln}] (7.1,{y:.2f}) -- (7.9,{y:.2f});\node[{mk},inner sep=1.6pt] at (7.5,{y:.2f}) {{}};\node[right] at (8,{y:.2f}) {{{n}}};")
    return "\n".join(L + [r"\end{tikzpicture}"])


def groups():
    g = pd.concat([pd.read_csv(V.OUT / "stage21" / "paired.csv").query("b == 'floor'"), pd.read_csv(V.OUT / "stage11" / "test_groups_vs_floor.csv")])
    N = [(LEAD, "QRF mixture"), (TAB, "Transition table (post hoc)"), ("mix|vinc_top3", "Ensemble mixture"), ("model|qrf", "QRF alone"), ("model|ngb_g1", "NGBoost alone"), ("model|lgb_g0", "LightGBM alone")]
    A = [("all", "All rows", -.5, .7, [-.4, -.2, 0, .2, .4, .6]), ("running", "Line running", -.5, .7, [-.4, -.2, 0, .2, .4, .6]), ("unchanged", "Regime unchanged", -.15, 1.35, [0, .4, .8, 1.2]), ("changing", "Regime changes", -10, 1.2, [-8, -6, -4, -2, 0])]
    L, W = [r"\begin{tikzpicture}[font=\footnotesize]", r"\definecolor{lead}{HTML}{1F5FB0}\definecolor{tab}{HTML}{D9662B}"], 4.4
    for j, (k, t, lo, hi, tk) in enumerate(A):
        ox, oy = (j % 2) * 4.9, -(j // 2) * 4.1
        X = lambda v: ox + (v - lo) / (hi - lo) * W
        d = g[g.group == k].set_index("a")
        L.append(rf"\node at ({ox+W/2:.2f},{oy+.3:.2f}) {{{t} (n = {int(d.n.iloc[0]):,})}};")
        L.append(rf"\draw[black!55,dashed] ({X(0):.2f},{oy:.2f}) -- ({X(0):.2f},{oy-2.7:.2f});\draw ({ox:.2f},{oy:.2f}) -- ({ox:.2f},{oy-2.7:.2f}) -- ({ox+W:.2f},{oy-2.7:.2f});")
        L += [rf"\draw ({X(v):.2f},{oy-2.7:.2f}) -- ++(0,-.08) node[below] {{${v:g}$}};" for v in tk]
        for i, (a, n) in enumerate(N):
            r, y, c = d.loc[a], oy - .25 - .44 * i, {LEAD: "lead,line width=1.4pt", TAB: "tab,line width=.9pt"}.get(a, "black,line width=.9pt")
            L.append(rf"\draw[{c},|-|] ({X(r.ci_lo):.2f},{y:.2f}) -- ({X(r.ci_hi):.2f},{y:.2f});\fill[{c.split(',')[0]}] ({X(r['diff']):.2f},{y:.2f}) circle (2.2pt);" + (rf"\node[left] at (-.05,{y:.2f}) {{{n}}};" if j % 2 == 0 else ""))
        if j > 1:
            L.append(rf"\node at ({ox+W/2:.2f},{oy-3.45:.2f}) {{CRPS minus floor ($\mu$m)}};")
    return "\n".join(L + [r"\end{tikzpicture}"])


def main():
    out = V.stage_dir("stage22")
    for n, s in (("fig_folds", folds()), ("fig_test_groups", groups())):
        (out / f"{n}.tex").write_text(s, encoding="utf-8")
        print(n, len(s))


if __name__ == "__main__":
    main()
