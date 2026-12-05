"""Figuras del póster (A2, versión 2) a partir de los CSV de results/ de la ejecución real.

Uso: python make_figs.py <carpeta results> <carpeta salida>
La salida debe contener trace.json (probabilidad de la demo, digitalizada de results/demo).
"""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

R, OUT = sys.argv[1], sys.argv[2]
MM = 1 / 25.4

INK, INK2, MUTED, GRID, AXIS = "#1d2a2e", "#4c5552", "#898781", "#e3dfd6", "#c3c2b7"
# Paleta categórica validada (dataviz/validate_palette.js): base en gris + 4 tonos
COL = {"rules": "#898781", "rf": "#eda100", "svm": "#6250d6", "stgcn": "#1baf7a",
       "gru": "#e34948", "gru_noaug": "#f2a9a8"}
LBL = {"rules": "Reglas", "rf": "Random Forest", "svm": "SVM", "stgcn": "ST-GCN",
       "gru": "GRU + aumento", "gru_noaug": "GRU sin aumento"}

plt.rcParams.update({
    "font.family": ["TeX Gyre Heros", "DejaVu Sans"], "font.size": 17,
    "axes.labelsize": 17, "xtick.labelsize": 16.5, "ytick.labelsize": 16, "legend.fontsize": 18.5,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "svg.fonttype": "path", "figure.facecolor": "none", "axes.facecolor": "none",
    "savefig.transparent": True,
})


def es(v, d=2):
    return f"{v:.{d}f}".replace(".", ",")


def style(ax, ygrid=True):
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_visible(False)
    if ygrid:
        ax.yaxis.grid(True, color=GRID, lw=0.9)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def bar(ax, x, h, w, color, **kw):
    """Barra con 2 px de separación (borde del color del papel)."""
    return ax.bar(x, h, w, color=color, edgecolor="#faf8f3", linewidth=1.2, **kw)


Y01 = ([0, .25, .5, .75, 1], ["0", "0,25", "0,5", "0,75", "1"])
W, H = 187 * MM, 60 * MM

w = pd.read_csv(f"{R}/window_metrics.csv")
e = pd.read_csv(f"{R}/event_metrics.csv")
o = pd.read_csv(f"{R}/occlusion.csv")
g = pd.read_csv(f"{R}/per_group_metrics.csv")

# ------------------------------------------------------------ 0) matrices de confusión
fig, axs = plt.subplots(1, 2, figsize=(W, 60 * MM))
cmap = LinearSegmentedColormap.from_list("seq", ["#f6f3ec", "#d3dfe0", "#5f8f95", "#1f4d55"])
for ax, m in zip(axs, ["gru", "rf"]):
    r = w[(w.protocol == "URFD → Le2i") & (w.model == m)].iloc[0]
    M = np.array([[r.tp, r.fn], [r.fp, r.tn]], float)
    P = M / M.sum(1, keepdims=True)
    ax.imshow(P, cmap=cmap, vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            c = "white" if P[i, j] > 0.55 else INK
            ax.text(j, i - 0.12, f"{int(M[i, j]):,}".replace(",", "."), ha="center", va="center",
                    fontsize=17, fontweight="bold", color=c)
            ax.text(j, i + 0.2, f"{100 * P[i, j]:.0f} %", ha="center", va="center", fontsize=13, color=c)
    ax.set_xticks([0, 1], ["caída", "normal"])
    ax.set_yticks([0, 1], ["caída", "normal"] if m == "gru" else ["", ""])
    ax.set_xlabel("predicción")
    if m == "gru":
        ax.set_ylabel("real")
    ax.set_title(LBL[m], fontsize=16, fontweight="bold", color=COL[m] if m == "gru" else "#b07800", pad=6)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    ax.set_xticks(np.arange(-.5, 2), minor=True)
    ax.set_yticks(np.arange(-.5, 2), minor=True)
    ax.grid(which="minor", color="#faf8f3", lw=3)
    ax.tick_params(which="minor", length=0)
fig.tight_layout(pad=0.6, w_pad=1.2)
fig.subplots_adjust(top=0.88)
fig.savefig(f"{OUT}/fig_confusion.svg")
plt.close(fig)

# ------------------------------------------------------------ 1) aumento de datos
prots = ["URFD (CV)", "Le2i (CV)", "URFD → Le2i", "Le2i → URFD"]
plab = ["URFD", "Le2i", "URFD → Le2i", "Le2i → URFD"]
fig, ax = plt.subplots(figsize=(W, H))
x = np.arange(4)
ax.axvspan(1.5, 3.5, color="#efe9de", zorder=0, lw=0)
ax.text(2.5, 1.07, "dataset no visto", ha="center", fontsize=14.5, color=INK2, fontweight="bold")
ax.text(0.5, 1.07, "mismo dataset", ha="center", fontsize=14.5, color=MUTED)
for m, dx in [("gru_noaug", -0.19), ("gru", 0.19)]:
    v = [w[(w.protocol == p) & (w.model == m)].f1.item() for p in prots]
    bar(ax, x + dx, v, 0.38, COL[m], label=LBL[m])
    for xi, vi in zip(x + dx, v):
        ax.text(xi, vi + 0.02, es(vi), ha="center", va="bottom", fontsize=14,
                color=INK, fontweight="bold" if m == "gru" else "normal")
ax.set_xticks(x, plab)
ax.set_ylim(0, 1.15)
ax.set_yticks(*Y01)
ax.set_ylabel("F1 por ventana")
style(ax)
h, l = ax.get_legend_handles_labels()
fig.legend(h, l, frameon=False, loc="lower center", ncol=2)
fig.tight_layout(pad=0.3, rect=(0, 0.2, 1, 1))
fig.savefig(f"{OUT}/fig_aumento.svg")
plt.close(fig)

# ------------------------------------------------------------ 2) falsas alarmas
sub = e[e.protocol == "URFD → Le2i"]
models = ["rules", "rf", "svm", "stgcn", "gru"]
levels = ["raw", "persist", "confirm"]
fig, ax = plt.subplots(figsize=(W, H))
bw = 0.16
for i, m in enumerate(models):
    v = [sub[(sub.model == m) & (sub.level == lv)].false_alarms_per_hour.item() for lv in levels]
    bar(ax, np.arange(3) + (i - 2) * bw, v, bw, COL[m], label=LBL[m].replace(" + aumento", ""))
for j, lv in enumerate(levels):
    r = sub[(sub.model == "gru") & (sub.level == lv)]
    fa, se = r.false_alarms_per_hour.item(), r.event_sensitivity.item()
    txt = (f"{fa:.0f}/h" if fa >= 10 else f"{es(fa, 1)}/h") + f"\n{100 * se:.0f} % caídas"
    ax.annotate(txt, xy=(j + 2 * bw, fa), xytext=(j + 2 * bw + 0.05, fa + 40) if j < 2 else (2.12, 70),
                fontsize=13.5, color="#b8302f", fontweight="bold", ha="left", linespacing=1.1,
                arrowprops=dict(arrowstyle="-", color="#b8302f", lw=0.9))
ax.set_xticks(np.arange(3), ["solo umbral", "+ persistencia\n(3 ventanas)", "+ inactividad\n(2 s)"])
ax.set_ylabel("falsas alarmas/h")
ax.set_ylim(0, 230)
ax.set_xlim(-0.5, 2.62)
style(ax)
h, l = ax.get_legend_handles_labels()
fig.legend(h, l, frameon=False, loc="lower center", ncol=5, fontsize=17, handlelength=1.0,
           columnspacing=0.9, handletextpad=0.4)
fig.tight_layout(pad=0.3, rect=(0, 0.15, 1, 1))
fig.savefig(f"{OUT}/fig_falsas_alarmas.svg")
plt.close(fig)

# ------------------------------------------------------------ 3) oclusión de piernas
fig, ax = plt.subplots(figsize=(W, H))
ends = []
for m in ["stgcn", "gru", "rf", "svm"]:
    s = o[(o.kind == "lower") & (o.model == m)].sort_values("level")
    ax.plot(100 * s.level, s.f1, color=COL[m], lw=2.2, marker="o", ms=8,
            markeredgecolor="#faf8f3", markeredgewidth=1.5)
    ends.append((m, s.f1.iloc[-1]))
offs = {"stgcn": 0.06, "gru": -0.06, "rf": 0.06, "svm": -0.05}
for m, v in ends:
    ax.text(84, v + offs[m], f"{LBL[m].replace(' + aumento', '')}  {es(v)}", color=INK, fontsize=11,
            fontweight="bold", va="center")
    ax.plot([81.5], [v + offs[m]], marker="s", ms=7, color=COL[m])
ax.set_xlim(-3, 132)
ax.set_xticks([0, 20, 40, 60, 80], ["0 %", "20 %", "40 %", "60 %", "80 %"])
ax.set_xlabel("parte final de la ventana con las piernas ocultas")
ax.set_ylabel("F1 (URFD)")
ax.set_ylim(-0.1, 1.02)
ax.set_yticks(*Y01)
style(ax)
fig.tight_layout(pad=0.3)
fig.savefig(f"{OUT}/fig_oclusion.svg")
plt.close(fig)

# ------------------------------------------------------------ 4) por escena
sc = g[g.protocol == "Le2i (CV)"]
scenes = ["Coffee_room_01", "Coffee_room_02", "Home_01", "Home_02"]
fig, ax = plt.subplots(figsize=(W, H))
for i, m in enumerate(models):
    v = [sc[(sc.model == m) & (sc.group == s)].f1.item() for s in scenes]
    bar(ax, np.arange(4) + (i - 2) * bw, v, bw, COL[m], label=LBL[m].replace(" + aumento", ""))
mean_h2 = sc[(sc.group == "Home_02") & sc.model.isin(models)].f1.mean()
ax.annotate(f"≈ {es(mean_h2)} en todos", xy=(3, 0.62), xytext=(2.05, 0.97),
            fontsize=11, color=INK, fontweight="bold",
            arrowprops=dict(arrowstyle="->", color=INK, lw=1.1))
ax.set_xticks(np.arange(4), ["Cafetería 1", "Cafetería 2", "Casa 1", "Casa 2"])
ax.set_ylabel("F1 (escena no vista)")
ax.set_ylim(0, 1.08)
ax.set_yticks(*Y01)
style(ax)
h, l = ax.get_legend_handles_labels()
fig.legend(h, l, frameon=False, loc="lower center", ncol=5, fontsize=10.5, handlelength=1.0,
           columnspacing=0.8, handletextpad=0.4)
fig.tight_layout(pad=0.3, rect=(0, 0.1, 1, 1))
fig.savefig(f"{OUT}/fig_escenas.svg")
plt.close(fig)

# ------------------------------------------------------------ 5) privacidad: datos por segundo
reps = [("Vídeo sin comprimir", 27_648_000), ("Vídeo JPEG", 1_616_901),
        ("Esqueleto (solo en memoria)", 6_120), ("Eventos (lo único en disco)", 60)]
lab = ["27,6 MB/s", "1,6 MB/s", "6,1 KB/s", "60 B"]
fig, ax = plt.subplots(figsize=(W, H))
y = np.arange(4)[::-1]
cols = [MUTED, MUTED, "#1f4d55", "#1f4d55"]
ax.barh(y, [v for _, v in reps], 0.62, color=cols, edgecolor="#faf8f3", lw=1.2)
ax.set_xscale("log")
ax.set_xlim(10, 6e7)
for yi, (n, v), t in zip(y, reps, lab):
    if v > 1e6:
        ax.text(v / 1.4, yi, t, va="center", ha="right", fontsize=11.5, fontweight="bold", color="white")
    else:
        ax.text(v * 1.4, yi, t, va="center", fontsize=11.5, fontweight="bold", color=INK)
ax.set_yticks(y, [n for n, _ in reps])
ax.set_xticks([1e2, 1e4, 1e6], ["100 B", "10 KB", "1 MB"])
ax.set_xlabel("datos por segundo (escala log.)")
ax.annotate("≈ 260× menos", xy=(6_120, 1.55), xytext=(2.2e5, 1.5), fontsize=11.5, color="#1f4d55",
            fontweight="bold", va="center", ha="center")
for s in ["top", "right", "left"]:
    ax.spines[s].set_visible(False)
ax.xaxis.grid(True, color=GRID, lw=0.9)
ax.set_axisbelow(True)
ax.tick_params(length=0)
fig.tight_layout(pad=0.3)
fig.savefig(f"{OUT}/fig_privacidad.svg")
plt.close(fig)

# ------------------------------------------------------------ 6) línea temporal del servicio
tr = json.load(open(f"{OUT}/trace.json"))
t, p = np.array(tr["t"]), np.array(tr["p"])
fig, ax = plt.subplots(figsize=(187 * MM, 58 * MM))
X1 = 15.2
ax.axvspan(5.72, 6.56, color="#e3dfd6", zorder=0, lw=0)
ax.text(6.14, 1.03, "caída real", ha="center", va="bottom", clip_on=False, fontsize=14, color=INK2, linespacing=1.05)
ax.axvspan(7.92, X1, color="#f4ecec", zorder=0, lw=0)
ax.plot([0, 7.92], [0.5, 0.5], color=MUTED, lw=1, ls=(0, (4, 3)))
ax.text(0.2, 0.56, "umbral 0,5", fontsize=14, color=INK2)
ax.plot(t, p, color="#1f4d55", lw=2.4)
ax.axvline(5.92, color="#b07800", lw=2)
ax.axvline(7.92, color="#e34948", lw=2)
ax.text(5.1, 0.74, "posible\ncaída\n5,9 s", color="#8a5e00", fontsize=14, fontweight="bold",
        ha="right", va="center", linespacing=1.05)
ax.text(8.25, 0.88, "7,9 s · «¿Está bien?»", color="#b8302f", fontsize=14.5, fontweight="bold",
        ha="left", va="center")
ax.text(8.25, 0.40, "«estoy bien» → cancelada\n«ayuda» → aviso\n"
        "sin respuesta → aviso (30 s)", fontsize=14, color=INK, ha="left", va="center", linespacing=1.3)
ax.set_xlim(0, X1)
ax.set_ylim(0, 1.0)
ax.set_yticks([0, .5, 1], ["0", "0,5", "1"])
ax.set_xticks(range(0, 15, 4))
ax.set_xlabel("tiempo (s)")
ax.set_ylabel("p(caída)")
style(ax, ygrid=False)
fig.tight_layout(pad=0.3)
fig.savefig(f"{OUT}/fig_servicio.svg")
plt.close(fig)
print("ok")
