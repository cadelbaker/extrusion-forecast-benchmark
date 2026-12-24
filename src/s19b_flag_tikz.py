"""Stage 19b: the flag-rule figure as TikZ, from outputs\\stage19\\example_rolls.csv (no image upload needed).
Run after s19: .venv\\Scripts\\python.exe src\\s19b_flag_tikz.py   Writes outputs\\stage19\\fig_flag_rolls_tikz.tex"""
import pandas as pd
import v2_common as V

W, HT, HP, GAP = 11.6, 2.9, 1.5, .35     # cm: width, thickness panel, probability panel, gap


def main():
    out = V.stage_dir("stage19")
    E = pd.read_csv(out / "example_rolls.csv", index_col=0)
    fx = lambda ft: ft / 7300 * W
    L = [r"\begin{tikzpicture}[font=\scriptsize]", r"\definecolor{tol}{HTML}{CFD9E3}\definecolor{ins}{HTML}{5F6F7E}\definecolor{bad}{HTML}{B3261E}\definecolor{flg}{HTML}{2F6DB3}\definecolor{nof}{HTML}{C3D5EA}"]
    for k, n in enumerate(("startup", "steady")):
        d, o = E.loc[n], -k * (HT + HP + GAP + 1.15)
        ty = lambda v: o + (v - 35.3) / 5.9 * HT
        b0 = o - GAP - HP
        py = lambda p: b0 + p / .65 * HP
        t = pd.Timestamp(d.Datum.iloc[0])
        nb, fl = int(d.bad.sum()), d["p|mix|qrf"] >= .25
        name = "Roll that begins in startup" if n == "startup" else "Roll in steady running throughout"
        L.append(rf"\node[anchor=west,align=left] at (-0.1,{o+HT+.36:.2f}) {{({'ab'[k]}) {name}, {t:%B} {t.day}, {t.year}: {nb} of {len(d)} readings outside,\\ {int(fl.sum())} flagged 10 to 12~min ahead" + (rf", {int((fl & d.bad).sum())} of them outside" if fl.any() else "") + "};")
        L.append(rf"\fill[tol] (0,{ty(36.5):.3f}) rectangle ({W},{ty(37.5):.3f});")
        L.append(rf"\draw[ins,dashed] (0,{ty(37):.3f}) -- ({W},{ty(37):.3f});")
        for r, f in zip(d.itertuples(), fl):
            p = d.loc[(d.ft0 == r.ft0) & (d.ft1 == r.ft1), "p|mix|qrf"].iloc[0]
            c, (a, z) = "bad" if r.bad else "ins", (fx(r.ft0), fx(r.ft1))
            L.append(rf"\draw[{c},line width=1.6pt] ({a:.3f},{ty(r.y_now):.3f}) -- ({z:.3f},{ty(r.y_now):.3f});")
            m = (a + z) / 2
            L.append(rf"\node[{c},fill={c},{'rectangle,rotate=45' if r.bad else 'circle'},inner sep={'1.1' if r.bad else '1.2'}pt] at ({m:.3f},{ty(r.y_now):.3f}) {{}};")
            L.append(rf"\fill[{'flg' if f else 'nof'},draw=white] ({a:.3f},{b0:.3f}) rectangle ({z:.3f},{py(p):.3f});")
        for y0, h in ((o, HT), (b0, HP)):
            L.append(rf"\draw (0,{y0+h:.2f}) -- (0,{y0:.2f}) -- ({W},{y0:.2f});")
        L += [rf"\draw (0,{ty(v):.3f}) -- (-.08,{ty(v):.3f}) node[left] {{{v}}};" for v in range(36, 42)]
        L += [rf"\draw (0,{py(p/100):.3f}) -- (-.08,{py(p/100):.3f}) node[left] {{{p}}};" for p in (0, 25, 50)]
        L.append(rf"\draw[line width=.7pt] (0,{py(.25):.3f}) -- ({W},{py(.25):.3f}) node[right] {{flag}};")
        L.append(rf"\node[rotate=90] at (-.95,{o+HT/2:.2f}) {{Reported ($\mu$m)}};\node[rotate=90,align=center] at (-1.0,{b0+HP/2:.2f}) {{Chance\\outside (\%)}};")
        L += [rf"\draw ({fx(v):.3f},{b0:.3f}) -- ({fx(v):.3f},{b0-.08:.3f})" + (rf" node[below] {{{v}}}" if k else "") + ";" for v in range(0, 7001, 1000)]
    L.append(rf"\node at ({W/2},{b0-.62:.2f}) {{Position on the roll (ft from its start)}};")
    y = b0 - 1.05
    L.append(rf"\fill[tol] (.2,{y-.09:.2f}) rectangle (.6,{y+.09:.2f});\node[right] at (.6,{y:.2f}) {{Tolerance}};\node[ins,fill=ins,circle,inner sep=1.2pt] at (2.7,{y:.2f}) {{}};\node[right] at (2.8,{y:.2f}) {{Inside}};"
             rf"\node[bad,fill=bad,rectangle,rotate=45,inner sep=1.1pt] at (4.5,{y:.2f}) {{}};\node[right] at (4.6,{y:.2f}) {{Outside}};\fill[flg] (6.5,{y-.09:.2f}) rectangle (6.9,{y+.09:.2f});\node[right] at (6.9,{y:.2f}) {{Flagged}};"
             rf"\fill[nof] (8.9,{y-.09:.2f}) rectangle (9.3,{y+.09:.2f});\node[right] at (9.3,{y:.2f}) {{Not flagged}};")
    L.append(r"\end{tikzpicture}")
    s = "\n".join(L)
    (out / "fig_flag_rolls_tikz.tex").write_text(s, encoding="utf-8")
    print(len(s))


if __name__ == "__main__":
    main()
