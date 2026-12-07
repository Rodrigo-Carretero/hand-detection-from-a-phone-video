"""
Genera las figuras y tablas del reporte a partir de los resultados.

    python reporte/figuras.py            (desde la carpeta del proyecto)

Lee:  resultados/ablacion.csv, anotaciones/, salidas/, salidas_base/ y, si existe,
      resultados_dexycb/resumen.csv
Escribe: reporte/figs/*.pdf y reporte/tablas/*.tex
Despues: cd reporte && pdflatex reporte.tex (dos veces)
"""
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(RAIZ, "reporte", "figs")
TAB = os.path.join(RAIZ, "reporte", "tablas")
VIDEOS = ["1_BuenaLuz", "2_PocaLuz", "3_MovRapido"]
NOMBRES = {"1_BuenaLuz": "1. Buena luz", "2_PocaLuz": "2. Poca luz", "3_MovRapido": "3. Mov. rápido"}
ROJO, VERDE = "#e74c3c", "#27ae60"           # MediaPipe / nuestro (como el lado a lado)
AGARRAR, SOLTAR, SOMBRA = "#c0392b", "#2471a3", "#d4edda"
GRIS_VIS = "#e3e3e3"

plt.rcParams.update({"font.family": ["Inter", "DejaVu Sans"], "font.size": 9,
                     "axes.spines.top": False, "axes.spines.right": False})


def leer_csv(ruta):
    with open(ruta) as f:
        return list(csv.DictReader(f))


def fila(tabla, video, config):
    for r in tabla:
        if r["video"] == video and r["config"] == config:
            return r
    raise KeyError((video, config))


def leer_puntos(ruta):
    hay = []
    with open(ruta) as f:
        r = csv.reader(f); next(r)
        for fila_ in r:
            hay.append(bool(fila_[1]))
    return np.array(hay)


def leer_eventos(ruta):
    with open(ruta) as f:
        return [(int(r["cuadro"]), r["evento"]) for r in csv.DictReader(f)]


def leer_visible(ruta, n):
    vis = np.zeros(n, bool)
    for r in leer_csv(ruta):
        vis[int(r["inicio"]):int(r["fin"]) + 1] = True
    return vis


def tramos(mask):
    d = np.diff(np.r_[0, mask.astype(int), 0])
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


# ----------------------------------------------------------------------------
def fig_diagrama():
    """Diagrama de bloques (mismo estilo que la version anterior del reporte)."""
    from matplotlib.patches import FancyBboxPatch
    fig, ax = plt.subplots(figsize=(7.6, 2.3))
    ax.set_xlim(0, 160); ax.set_ylim(0, 46); ax.axis("off")
    cajas = [(2, "Video de\ncelular o\ncarpeta\nDexYCB", "#e8e8e8"),
             (23, "MediaPipe\ncuadro\ncompleto", "#cfe2ff"),
             (44, "Si no hay mano:\nrecorte y\nmosaico\nampliados +\ngamma/CLAHE", "#ffe5b4"),
             (65, "Verificación:\nsustracción\nde fondo +\ntamaño", "#ffe5b4"),
             (86, "Kalman +\nRTS: rellena\ny suaviza", "#d4edda")]
    w, h, y0 = 17, 30, 8
    for x, t, c in cajas:
        ax.add_patch(FancyBboxPatch((x, y0), w, h, boxstyle="round,pad=0,rounding_size=1.2",
                                    fc=c, ec="#555555", lw=1))
        ax.text(x + w / 2, y0 + h / 2, t, ha="center", va="center", fontsize=7)
    for x, _, _ in cajas[:-1]:
        ax.annotate("", xy=(x + w + 4, y0 + h / 2), xytext=(x + w, y0 + h / 2),
                    arrowprops=dict(arrowstyle="-|>", lw=1, color="k"))
    for y, t in ((26, "k-medias zonas A/B +\nmáquina de estados\n(video: agarrar/soltar)"),
                 (3, "arranque tras\nla pausa\n(DexYCB: agarrar)")):
        ax.add_patch(FancyBboxPatch((109, y), 27, 15, boxstyle="round,pad=0,rounding_size=1.2",
                                    fc="#f8d7da", ec="#555555", lw=1))
        ax.text(122.5, y + 7.5, t, ha="center", va="center", fontsize=6.5)
        ax.annotate("", xy=(109, y + 7.5), xytext=(103, y0 + h / 2),
                    arrowprops=dict(arrowstyle="-|>", lw=1, color="k"))
        ax.annotate("", xy=(142, 22.5), xytext=(136, y + 7.5),
                    arrowprops=dict(arrowstyle="-|>", lw=1, color="k"))
    ax.text(143, 22.5, "eventos.csv", va="center", fontsize=7.5)
    ax.annotate("", xy=(142, 44), xytext=(94.5, y0 + h),
                arrowprops=dict(arrowstyle="-|>", lw=1, color="k", connectionstyle="angle,angleA=90,angleB=0"))
    ax.text(143, 44, "puntos.csv", va="center", fontsize=7.5)
    fig.savefig(os.path.join(FIG, "diagrama.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_resultados(tab):
    metr = [("deteccion_visible", "Detección (%) ↑"), ("temblor", "Temblor (px/cuadro²) ↓"),
            ("f1", "F1 eventos (%) ↑")]
    fig, axs = plt.subplots(1, 3, figsize=(7.6, 2.0))
    x = np.arange(len(VIDEOS))
    for ax, (k, tit) in zip(axs, metr):
        b = [float(fila(tab, v, "MediaPipe sin cambios")[k]) for v in VIDEOS]
        s = [float(fila(tab, v, "Sistema completo")[k]) for v in VIDEOS]
        ax.bar(x - 0.2, b, 0.4, color=ROJO, label="MediaPipe / sencillo")
        ax.bar(x + 0.2, s, 0.4, color=VERDE, label="Nuestro")
        ax.set_title(tit, fontsize=9)
        ax.set_xticks(x); ax.set_xticklabels(["Buena luz", "Poca luz", "Rápido"], fontsize=7.5)
        ax.tick_params(axis="y", labelsize=7.5)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=7.5, frameon=False, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.07))
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "resultados.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_linea_tiempo():
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    fig, axs = plt.subplots(3, 1, figsize=(7.6, 3.6))
    titulos = {"1_BuenaLuz": "1. Buena luz", "2_PocaLuz": "2. Poca luz", "3_MovRapido": "3. Movimiento rápido"}
    for ax, v in zip(axs, VIDEOS):
        hay_s = leer_puntos(os.path.join(RAIZ, "salidas", v, "puntos.csv"))
        n = len(hay_s)
        vis = leer_visible(os.path.join(RAIZ, "anotaciones", f"{v}_visible.csv"), n)
        for a, b in tramos(vis):
            ax.axvspan(a, b, ymin=0.0, ymax=1.0, color=GRIS_VIS, lw=0)
        for a, b in tramos(hay_s):
            ax.axvspan(a, b, color=SOMBRA, lw=0)
        filas_ = [("Real", os.path.join(RAIZ, "anotaciones", f"{v}.csv")),
                  ("Nuestro", os.path.join(RAIZ, "salidas", v, "eventos.csv")),
                  ("Sencillo", os.path.join(RAIZ, "salidas_base", v, "eventos.csv"))]
        for k, (nom, ruta) in enumerate(filas_):
            y = 2 - k
            for t, e in leer_eventos(ruta):
                ax.plot([t, t], [y - 0.3, y + 0.3], color=AGARRAR if e == "agarrar" else SOLTAR,
                        lw=2.2, solid_capstyle="butt")
        ax.set_yticks([2, 1, 0]); ax.set_yticklabels([f[0] for f in filas_])
        ax.set_ylim(-0.6, 2.6); ax.set_xlim(0, n)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(True)
        ax.set_title(titulos[v], loc="left", fontsize=9, pad=2)
        ax.tick_params(labelsize=7.5)
    axs[-1].set_xlabel("cuadro", fontsize=8.5)
    fig.legend([Line2D([], [], color=AGARRAR, lw=2.5), Line2D([], [], color=SOLTAR, lw=2.5),
                Patch(color=GRIS_VIS), Patch(color=SOMBRA)],
               ["agarrar", "soltar", "mano visible (anotada)", "mano detectada (nuestro)"],
               loc="upper right", ncol=4, frameon=False, fontsize=7.5)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(os.path.join(FIG, "linea_tiempo.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


# ----------------------------------------------------------------------------
def f(x, d=1):
    return f"{float(x):.{d}f}"


def tablas(tab):
    nombres_v = {"1_BuenaLuz": "1. Buena luz", "2_PocaLuz": "2. Poca luz", "3_MovRapido": "3. Mov. rápido",
                 "promedio": "Promedio"}
    lin = []
    for v in VIDEOS + ["promedio"]:
        b, s_ = fila(tab, v, "MediaPipe sin cambios"), fila(tab, v, "Sistema completo")
        if v == "promedio":
            lin.append("\\midrule")
        lin.append(f"{nombres_v[v]} & {f(b['deteccion_visible'])} & \\textbf{{{f(s_['deteccion_visible'])}}} & "
                   f"{f(s_['falsos_positivos'])} & {f(b['temblor'], 2)} & \\textbf{{{f(s_['temblor'], 2)}}} & "
                   f"{f(b['f1'])} & \\textbf{{{f(s_['f1'])}}} \\\\")
    open(os.path.join(TAB, "por_video.tex"), "w").write("\n".join(lin) + "\n")

    filas_abl = [("MediaPipe sin cambios", "MediaPipe sin cambios (+ det. sencillo)"),
                 ("Sistema completo", "\\textbf{Sistema completo}"),
                 ("sin recorte y ampliacion", "\\quad sin recorte y ampliación"),
                 ("sin Kalman+RTS", "\\quad sin Kalman + RTS"),
                 ("sin verificacion (fondo+tamano)", "\\quad sin verificación (fondo, tamaño)"),
                 ("sin iluminacion (gamma+CLAHE)", "\\quad sin iluminación (gamma, CLAHE)"),
                 ("k-medias con todos los cuadros", "\\quad k-medias con todos los cuadros"),
                 ("adelanto fijo de 6 cuadros", "\\quad adelanto fijo de 6 cuadros"),
                 ("ambos (primera version)", "\\quad ambos (primera versión)")]
    lin = []
    for cfg, nom in filas_abl:
        r = fila(tab, "promedio", cfg)
        dest = cfg == "Sistema completo"
        b = (lambda x: f"\\textbf{{{x}}}") if dest else (lambda x: x)
        lin.append(f"{nom} & {b(f(r['deteccion_visible']))} & {b(f(r['falsos_positivos']))} & "
                   f"{b(f(r['temblor'], 2))} & {b(f(r['f1']))} \\\\")
    open(os.path.join(TAB, "ablacion.tex"), "w").write("\n".join(lin) + "\n")

    # Valores para el texto (por si cambian los resultados)
    def val(v, c, k, d=1):
        return f(fila(tab, v, c)[k], d)
    macros = {
        "kmTodosBuena": val("1_BuenaLuz", "k-medias con todos los cuadros", "f1"),
        "kmFijoPoca": val("2_PocaLuz", "adelanto fijo de 6 cuadros", "f1"),
        "kmFijoRapido": val("3_MovRapido", "adelanto fijo de 6 cuadros", "f1"),
    }

    ruta = os.path.join(RAIZ, "resultados_dexycb", "resumen.csv")
    if os.path.exists(ruta):
        dx = {r["config"]: r for r in leer_csv(ruta)}
        nombres = [("MediaPipe sin cambios + detector sencillo", "MediaPipe (+ det. sencillo)"),
                   ("Sistema completo", "\\textbf{Sistema completo}"),
                   ("sin recorte y ampliacion", "\\quad sin recorte y ampliación"),
                   ("sin Kalman+RTS", "\\quad sin Kalman + RTS"),
                   ("sin verificacion (fondo+tamano)", "\\quad sin verificación "),
                   ("sin iluminacion (gamma+CLAHE)", "\\quad sin iluminación "),
                   ("MediaPipe sin cambios + nuestro detector de agarre",
                    "\\quad MediaPipe + nuestro det. agarre")]
        lin = []
        for k, nom in nombres:
            if k not in dx:
                continue
            r = dx[k]
            b = (lambda x: f"\\textbf{{{x}}}") if k == "Sistema completo" else (lambda x: x)
            lin.append(f"{nom} & {b(f(r['deteccion']))} & {b(f(r['pck10']))} & "
                       f"{b(f(r['temblor'], 2))} & {b(f(r['f1']))} \\\\")
        texto = "\n".join(lin) + "\n"
        par = os.path.join(RAIZ, "resultados_dexycb", "por_video.csv")
        pv = leer_csv(par) if os.path.exists(par) else []
        base, sis = dx["MediaPipe sin cambios + detector sencillo"], dx["Sistema completo"]
        macros.update(dexycb="1", dexVideos=str(len(pv)),
                      dexSecuencias=str(len({p["video"].rsplit("_", 1)[0] for p in pv})),
                      dexDetMP=f(base["deteccion"]), dexDet=f(sis["deteccion"]),
                      dexPckMP=f(base["pck10"]), dexPck=f(sis["pck10"]),
                      dexPckDetMP=f(base["pck10_detectados"]), dexPckDet=f(sis["pck10_detectados"]),
                      dexTbMP=f(base["temblor"], 2), dexTb=f(sis["temblor"], 2),
                      dexFOneMP=f(base["f1"]), dexFOne=f(sis["f1"]),
                      dexFP=f(sis["falsos_positivos"]), dexFPMP=f(base["falsos_positivos"]),
                      dexFOneNuestroDet=f(dx["MediaPipe sin cambios + nuestro detector de agarre"]["f1"]),
                      dexFOneSinKalman=f(dx["sin Kalman+RTS"]["f1"]),
                      dexPckDetSinRec=f(dx["sin recorte y ampliacion"]["pck10_detectados"]),
                      dexPckSinRec=f(dx["sin recorte y ampliacion"]["pck10"]),
                      dexDetSinVer=f(dx["sin verificacion (fondo+tamano)"]["deteccion"]),
                      dexFPSinVer=f(dx["sin verificacion (fondo+tamano)"]["falsos_positivos"]),
                      dexPrec=f(sis["precision"]), dexRec=f(sis["recall"]))
    else:
        texto = ("\\multicolumn{5}{c}{\\textit{Pendiente: correr evaluar\\_dexycb.py}} \\\\\n")
        macros.update(dexycb="0")
    open(os.path.join(TAB, "dexycb.tex"), "w").write(texto)
    with open(os.path.join(TAB, "valores.tex"), "w") as fh:
        for k, v in macros.items():
            fh.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")


def main():
    os.makedirs(FIG, exist_ok=True); os.makedirs(TAB, exist_ok=True)
    tab = leer_csv(os.path.join(RAIZ, "resultados", "ablacion.csv"))
    fig_diagrama()
    fig_resultados(tab)
    fig_linea_tiempo()
    tablas(tab)
    print("Figuras en reporte/figs y tablas en reporte/tablas")


if __name__ == "__main__":
    main()
