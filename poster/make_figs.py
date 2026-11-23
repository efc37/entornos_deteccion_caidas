"""Figuras del póster (A2) a partir de los CSV de results/ de la ejecución real.

Uso (desde la raíz del repositorio):  python poster/make_figs.py results poster

La curva de probabilidad de la demo (poster/trace.json) se extrajo de la figura
results/demo/le2i__Home_01__video_1_ninguna_linea_temporal.png generada por
src.service.demo_service (GRU entrenada solo con URFD), porque la demo no guarda
la traza en un fichero.
"""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

R = sys.argv[1] if len(sys.argv) > 1 else "results"   # carpeta results
OUT = sys.argv[2] if len(sys.argv) > 2 else "poster"
MM = 1 / 25.4

INK, INK2, GRID, BRAND = "#0b0b0b", "#4a4a4a", "#dcdcd8", "#0a49b0"
COL = {"rules": "#8a8986", "rf": "#eb6834", "svm": "#1baf7a", "gru": BRAND,
       "gru_noaug": "#8fb3ee", "stgcn": "#7b3fd1"}
LBL = {"rules": "Reglas", "rf": "Random Forest", "svm": "SVM", "gru": "GRU",
       "gru_noaug": "GRU sin aumento", "stgcn": "ST-GCN"}

plt.rcParams.update({
    "font.family": ["Poppins", "DejaVu Sans"], "font.size": 12, "axes.titlesize": 13, "axes.labelsize": 12,
    "xtick.labelsize": 11.5, "ytick.labelsize": 11.5, "legend.fontsize": 11,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "svg.fonttype": "path", "figure.facecolor": "white", "axes.facecolor": "white",
})


def style(ax, ygrid=True):
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    if ygrid:
        ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


w = pd.read_csv(f"{R}/window_metrics.csv")
e = pd.read_csv(f"{R}/event_metrics.csv")
o = pd.read_csv(f"{R}/occlusion.csv")
g = pd.read_csv(f"{R}/per_group_metrics.csv")

# ---------------------------------------------------------------- A) aumento de datos
prots = ["URFD (CV)", "Le2i (CV)", "URFD → Le2i", "Le2i → URFD"]
plab = ["URFD", "Le2i", "URFD → Le2i", "Le2i → URFD"]
fig, ax = plt.subplots(figsize=(122 * MM, 54 * MM))
x = np.arange(4)
for k, (m, dx) in enumerate([("gru_noaug", -0.19), ("gru", 0.19)]):
    v = [w[(w.protocol == p) & (w.model == m)].f1.item() for p in prots]
    b = ax.bar(x + dx, v, 0.36, color=COL[m], label=LBL[m] if m == "gru_noaug" else "GRU con aumento")
    for xi, vi in zip(x + dx, v):
        ax.text(xi, vi + 0.02, f"{vi:.2f}".replace(".", ","), ha="center", va="bottom", fontsize=10.5,
                color=INK, fontweight=500 if m == "gru" else 400)
ax.axvspan(1.5, 3.5, color="#eef3fc", zorder=0)
ax.text(2.5, 1.06, "datasets no vistos", ha="center", fontsize=11, color=BRAND, fontweight=500)
ax.set_xticks(x, plab, fontsize=10.5)
ax.set_ylim(0, 1.12)
ax.set_yticks([0, .25, .5, .75, 1], ["0", "0,25", "0,5", "0,75", "1"])
ax.set_ylabel("F1 por ventana")
style(ax)
h, l = ax.get_legend_handles_labels()
fig.legend(h, l, frameon=False, loc="lower center", ncol=2)
fig.tight_layout(pad=0.3, rect=(0, 0.13, 1, 1))
fig.savefig(f"{OUT}/fig_aumento.svg")
plt.close(fig)

# ---------------------------------------------------------------- B) falsas alarmas
sub = e[e.protocol == "URFD → Le2i"]
models = ["rules", "rf", "svm", "stgcn", "gru"]
levels = ["raw", "persist", "confirm"]
lv_lab = ["Umbral", "+ persistencia", "+ inactividad"]
fig, ax = plt.subplots(figsize=(122 * MM, 54 * MM))
bw = 0.16
for i, m in enumerate(models):
    v = [sub[(sub.model == m) & (sub.level == lv)].false_alarms_per_hour.item() for lv in levels]
    ax.bar(np.arange(3) + (i - 2) * bw, v, bw * 0.92, color=COL[m], label=LBL[m])
gv = [sub[(sub.model == "gru") & (sub.level == lv)] for lv in levels]
for j, r in enumerate(gv):
    fa, se = r.false_alarms_per_hour.item(), r.event_sensitivity.item()
    ax.annotate(f"{fa:.0f}/h\n{100 * se:.0f} % caídas" if fa >= 10 else f"{fa:.1f}/h\n{100 * se:.0f} % caídas".replace(".", ","),
                xy=(j + 2 * bw, fa), xytext=(j + 2 * bw + 0.02, fa + 38 if j < 2 else fa + 45),
                fontsize=10, color=BRAND, fontweight=600, ha="left", linespacing=1.1,
                arrowprops=dict(arrowstyle="-", color=BRAND, lw=0.9))
ax.set_xticks(np.arange(3), lv_lab)
ax.set_ylabel("Falsas alarmas / h")
ax.set_ylim(0, 215)
style(ax)
h, l = ax.get_legend_handles_labels()
fig.legend(h, l, frameon=False, loc="lower center", ncol=5, fontsize=10, handlelength=1.0, columnspacing=0.9)
fig.tight_layout(pad=0.3, rect=(0, 0.13, 1, 1))
fig.savefig(f"{OUT}/fig_falsas_alarmas.svg")
plt.close(fig)

# ---------------------------------------------------------------- C) oclusión de piernas
fig, ax = plt.subplots(figsize=(122 * MM, 54 * MM))
ends = []
for m in ["stgcn", "gru", "rf", "svm"]:
    s = o[(o.kind == "lower") & (o.model == m)].sort_values("level")
    ax.plot(100 * s.level, s.f1, color=COL[m], lw=2.6, marker="o", ms=6.5,
            markeredgecolor="white", markeredgewidth=1.2)
    ends.append((m, s.f1.iloc[-1]))
offs = {"stgcn": 0.05, "gru": -0.06, "rf": 0.06, "svm": -0.04}
for m, v in ends:
    ax.text(82, v + offs[m], f"{LBL[m]}  {v:.2f}".replace(".", ","), color=COL[m], fontsize=11,
            fontweight=600, va="center")
ax.set_xlim(-3, 128)
ax.set_xticks([0, 20, 40, 60, 80], ["0 %", "20 %", "40 %", "60 %", "80 %"])
ax.set_xlabel("Fracción final de la ventana con las piernas ocultas")
ax.set_ylabel("F1 (URFD, CV)")
ax.set_ylim(-0.03, 1.0)
ax.set_yticks([0, .25, .5, .75, 1], ["0", "0,25", "0,5", "0,75", "1"])
style(ax)
fig.tight_layout(pad=0.3)
fig.savefig(f"{OUT}/fig_oclusion.svg")
plt.close(fig)

# ---------------------------------------------------------------- D) por escena
sc = g[g.protocol == "Le2i (CV)"]
scenes = ["Coffee_room_01", "Coffee_room_02", "Home_01", "Home_02"]
models = ["rules", "rf", "svm", "stgcn", "gru"]
fig, ax = plt.subplots(figsize=(122 * MM, 54 * MM))
for i, m in enumerate(models):
    v = [sc[(sc.model == m) & (sc.group == s)].f1.item() for s in scenes]
    ax.bar(np.arange(4) + (i - 2) * bw, v, bw * 0.92, color=COL[m], label=LBL[m])
mean_h2 = sc[(sc.group == "Home_02") & sc.model.isin(models)].f1.mean()
ax.annotate(f"≈ {mean_h2:.2f} en todos".replace(".", ","), xy=(3, 0.6), xytext=(2.25, 0.93),
            fontsize=10.5, color="#c0392b", fontweight=600,
            arrowprops=dict(arrowstyle="->", color="#c0392b", lw=1.1))
ax.set_xticks(np.arange(4), ["Coffee 1", "Coffee 2", "Home 1", "Home 2"])
ax.set_ylabel("F1 (escena no vista)")
ax.set_ylim(0, 1.05)
ax.set_yticks([0, .25, .5, .75, 1], ["0", "0,25", "0,5", "0,75", "1"])
style(ax)
h, l = ax.get_legend_handles_labels()
fig.legend(h, l, frameon=False, loc="lower center", ncol=5, fontsize=10, handlelength=1.0, columnspacing=0.9)
fig.tight_layout(pad=0.3, rect=(0, 0.13, 1, 1))
fig.savefig(f"{OUT}/fig_escenas.svg")
plt.close(fig)

# ---------------------------------------------------------------- E) línea temporal del servicio
tr = json.load(open(f"{OUT}/trace.json"))
t, p = np.array(tr["t"]), np.array(tr["p"])
fig, ax = plt.subplots(figsize=(236 * MM, 41 * MM))
X1 = 15.2
ax.axvspan(5.72, 6.56, color="#e2e1dc", zorder=0)
ax.text(6.66, 0.05, "caída real\n(etiqueta)", ha="left", va="bottom", fontsize=9.5, color=INK2, linespacing=1.05)
ax.axvspan(7.92, X1, color="#f1ecfd", zorder=0)
ax.plot([0, 7.92], [0.5, 0.5], color=INK2, lw=1, ls=(0, (4, 3)))
ax.text(0.2, 0.55, "umbral 0,5", fontsize=10, color=INK2)
ax.plot(t, p, color=BRAND, lw=2.8)
ax.axvline(5.92, color="#e0a100", lw=2.2)
ax.axvline(7.92, color="#7b3fd1", lw=2.2)
ax.text(5.6, 0.80, "posible caída\n5,9 s", color="#a87800", fontsize=10.5, fontweight=600,
        ha="right", va="center", linespacing=1.05)
ax.text(8.15, 0.90, "7,9 s · «¿Se encuentra bien?»", color="#5a2aa8", fontsize=10.5, fontweight=600,
        ha="left", va="center")
ax.text(8.15, 0.36, "«estoy bien» → cancelada (12,9 s)\n«ayuda» → alerta al contacto (10,9 s)\n"
        "sin respuesta → alerta (37,9 s)", fontsize=10, color=INK, ha="left", va="center", linespacing=1.3)
ax.set_xlim(0, X1)
ax.set_ylim(0, 1.0)
ax.set_yticks([0, .5, 1], ["0", "0,5", "1"])
ax.set_xticks(range(0, 15, 2))
ax.set_xlabel("tiempo (s)")
ax.set_ylabel("p(caída)")
style(ax, ygrid=False)
fig.tight_layout(pad=0.3)
fig.savefig(f"{OUT}/fig_servicio.svg")
plt.close(fig)
print("ok")
