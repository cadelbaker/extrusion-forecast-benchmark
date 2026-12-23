"""Figure 6 with English input names (post hoc relabeling only; same SHAP values as stage 12).

Run:  .venv\\Scripts\\python.exe src\\s13b_fig6_english.py
Reads outputs\\stage12\\shap_top.csv; writes outputs\\stage13\\fig6_shap_width_en.png and .pdf.
Style matches s13_figures.py (grayscale, serif 8 pt, MDPI widths).
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

CM = 1 / 2.54
TWO = 17 * CM
MID = "0.45"

# PLC tag (after removing the ST110_VAR prefix) -> English label.
# Ex = extrusion layer/extruder, Dos = dosing unit, Soll = setpoint, Ist = actual, Trichter = hopper,
# Vorwahl = preselection, Geblaese = blower, Auslastung = load, HeizungZone = heating zone, Regler Y = controller output,
# IBC = internal bubble cooling (to be confirmed by the author), LM = weight per meter, SDicke = film thickness.
EN = {
    "Ex_2_Dos_2_SollAnteil": "Extruder 2, dosing unit 2: share setpoint",
    "Trichter_10_Vorwahl": "Hopper 10: preselection",
    "Geblaese_1_Auslastung": "Blower 1: load",
    "ST113_VARPnSpeedHMI": "Station 113: speed (HMI)",
    "Trichter_2_Vorwahl": "Hopper 2: preselection",
    "ST113_VARCntStart": "Station 113: start counter",
    "Ex_2_SollLM": "Extruder 2: weight-per-meter setpoint",
    "Trichter_3_Vorwahl": "Hopper 3: preselection",
    "IBC_2_Soll_n_Visu": "IBC blower 2: speed setpoint",
    "Extr_3_HeizungZone_7_ActEffectPower": "Extruder 3, heating zone 7: power",
    "Ex_0_SDickeSoll": "Film thickness setpoint",
    "st_y_now": "Film thickness now",
    "Ex_2_Dos_3_IstDurchsatz": "Extruder 2, dosing unit 3: actual throughput",
    "USBRegelungIstwert": "USB control: actual value",
    "Extr_2_HeizungZone_2_Regler_Y": "Extruder 2, heating zone 2: controller output",
    "st_y_minus_sp": "Thickness now minus setpoint",
    "IBC_1_Ist_n_Calc": "IBC blower 1: actual speed",
    "IBC_3_Ist_n_Calc": "IBC blower 3: actual speed",
}


def label(tag):
    t = tag.replace("ST110_VAR", "")
    return EN.get(t, t.replace("_", " "))


def main():
    root = Path(__file__).resolve().parents[1]
    s = pd.read_csv(root / "outputs" / "stage12" / "shap_top.csv")
    s = s[s.ranked_by == "mean_abs_shap_width95"]
    out = root / "outputs" / "stage13"
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7,
                         "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": "0.9", "grid.linewidth": 0.5,
                         "savefig.dpi": 600, "savefig.bbox": "tight", "axes.axisbelow": True})
    regs = [r for r in ("steady", "startup") if r in set(s.regime_now)]
    titles = {"steady": "Steady running", "startup": "Startup"}
    fig, axs = plt.subplots(len(regs), 1, figsize=(TWO * 0.8, 5.2 * CM * len(regs)))
    for ax, rg in zip(np.atleast_1d(axs), regs):
        t = s[s.regime_now == rg].nlargest(8, "mean_abs_shap_width95")[::-1]
        ax.barh(range(len(t)), t.mean_abs_shap_width95, color=MID, height=0.6)
        ax.set_yticks(range(len(t)), [label(c) for c in t.feature], fontsize=7)
        ax.set_title(titles.get(rg, rg))
        ax.set_xlabel("Mean |SHAP| on the 95% interval width (µm)")
        ax.grid(axis="y", visible=False)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / f"fig6_shap_width_en.{ext}")
    missing = sorted({c.replace("ST110_VAR", "") for c in s.feature} - set(EN))
    print("tags without an English label (shown as tags):", missing[:20])


if __name__ == "__main__":
    main()
