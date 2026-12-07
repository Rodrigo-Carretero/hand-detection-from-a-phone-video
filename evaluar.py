"""
Evaluacion y tabla de ablacion sobre los videos propios.

Uso:
    python evaluar.py --videos videos --anotaciones anotaciones --salida resultados

Para cada video corre MediaPipe sin cambios y el sistema con cada etapa
apagada (ablacion) y reporta:
    - Deteccion (%): cuadros con mano visible en que se encontro la mano. Los
      cuadros con mano visible estan anotados a mano en
      anotaciones/<video>_visible.csv (tramos inicio,fin, inclusive).
    - Falsos positivos (%): cuadros SIN mano visible en que se reporto una mano.
    - Deteccion sobre todos los cuadros (%): la cifra anterior del reporte (cota
      inferior, porque incluye cuadros sin mano).
    - Temblor (px/cuadro^2): aceleracion media de los 21 puntos
    - F1 de eventos (%): eventos a +-5 cuadros del real (agarrar y soltar)
Ademas mide por separado los dos cambios del detector de eventos: k-medias solo
con cuadros lentos y adelanto que depende de la duracion de la visita.
"""
import argparse
import csv
import glob
import os

import numpy as np

import correr as C

TOL = 5


def temblor(pts):
    """Aceleracion media |p(t+1) - 2p(t) + p(t-1)| sobre cuadros consecutivos con mano."""
    a = pts[2:] - 2 * pts[1:-1] + pts[:-2]
    m = np.linalg.norm(a, axis=2).mean(1)
    m = m[~np.isnan(m)]
    return float(m.mean()) if len(m) else float("nan")


def leer_eventos(ruta):
    with open(ruta) as f:
        return [(int(r["cuadro"]), r["evento"].strip()) for r in csv.DictReader(f)]


def f1_eventos(pred, real, tol=TOL):
    usados = set(); tp = 0
    for t, e in pred:
        mejor = None
        for j, (tr, er) in enumerate(real):
            if j in usados or er != e or abs(tr - t) > tol:
                continue
            if mejor is None or abs(tr - t) < abs(real[mejor][0] - t):
                mejor = j
        if mejor is not None:
            usados.add(mejor); tp += 1
    p = tp / len(pred) if pred else 0.0
    r = tp / len(real) if real else 0.0
    return (2 * p * r / (p + r) * 100) if p + r else 0.0, tp


detector_sencillo = C.detector_sencillo


def fuente_de(completo, obs):
    """1 = deteccion de MediaPipe en cuadro completo, 2 = recorte/mosaico, 0 = nada."""
    return np.where(~np.isnan(completo[:, 0]), 1, np.where(~np.isnan(obs[:, 0]), 2, 0))


def correr_mediapipe(video):
    """Corre MediaPipe 3 veces y guarda todo lo necesario para la ablacion:
    c1 = cuadro completo, r1 = sistema (con luz), u1 = sistema sin verificacion,
    r0 = sistema sin luz."""
    c1, fps, _ = C.procesar(video, usar_recorte=False, devolver_crudo=True, progreso=False)
    r1, _, u1 = C.procesar(video, usar_luz=True, devolver_crudo=True, progreso=False)
    r0, _, _ = C.procesar(video, usar_luz=False, devolver_crudo=True, progreso=False)
    return dict(c1=c1, r1=r1, u1=u1, r0=r0, fps=fps)


def leer_visible(ruta, n):
    """Mascara de cuadros con mano visible a partir de tramos inicio,fin."""
    vis = np.zeros(n, bool)
    with open(ruta) as f:
        for r in csv.DictReader(f):
            vis[int(r["inicio"]):int(r["fin"]) + 1] = True
    return vis


# nombre, clave de observaciones, usar Kalman, opciones del detector de eventos
CONFIGS = [
    ("MediaPipe sin cambios", "c1", False, None),
    ("Sistema completo", "r1", True, {}),
    ("  sin recorte y ampliacion", "c1", True, {}),
    ("  sin Kalman+RTS", "r1", False, {}),
    ("  sin verificacion (fondo+tamano)", "u1", True, {}),
    ("  sin iluminacion (gamma+CLAHE)", "r0", True, {}),
    ("  k-medias con todos los cuadros", "r1", True, dict(solo_lentos=False)),
    ("  adelanto fijo de 6 cuadros", "r1", True, dict(adelanto_variable=False)),
    ("  ambos (primera version)", "r1", True, dict(solo_lentos=False, adelanto_variable=False)),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", default="videos")
    ap.add_argument("--anotaciones", default="anotaciones")
    ap.add_argument("--salida", default="resultados")
    ap.add_argument("--solo", default="", help="procesar solo este video (nombre)")
    a = ap.parse_args()
    os.makedirs(a.salida, exist_ok=True)
    filas = []
    for video in sorted(glob.glob(os.path.join(a.videos, "*.mp4"))):
        nombre = os.path.splitext(os.path.basename(video))[0]
        if a.solo and nombre != a.solo:
            continue
        print(f"== {nombre}", flush=True)
        cache = os.path.join(a.salida, f"cache_{nombre}.npz")
        if os.path.exists(cache):
            z = dict(np.load(cache))
        else:
            z = correr_mediapipe(video)
            np.savez_compressed(cache, **z)
        fps = float(z["fps"])
        n = len(z["c1"])
        ruta_gt = os.path.join(a.anotaciones, f"{nombre}.csv")
        real = leer_eventos(ruta_gt) if os.path.exists(ruta_gt) else None
        ruta_vis = os.path.join(a.anotaciones, f"{nombre}_visible.csv")
        vis = leer_visible(ruta_vis, n) if os.path.exists(ruta_vis) else None
        for cfg, clave, kal, opc in CONFIGS:
            obs = z[clave]
            pts = (C.kalman_rts(obs, fuente=fuente_de(z["c1"], obs)) if kal else obs).reshape(-1, 21, 2)
            hay = ~np.isnan(pts[:, 0, 0])
            det_total = hay.mean() * 100
            det = hay[vis].mean() * 100 if vis is not None else float("nan")
            fp = hay[~vis].mean() * 100 if (vis is not None and (~vis).any()) else float("nan")
            tb = temblor(pts)
            pred = detector_sencillo(pts) if opc is None else C.detectar_eventos(pts, fps, **opc)
            f1, tp = f1_eventos(pred, real) if real else (float("nan"), 0)
            filas.append(dict(video=nombre, config=cfg.strip(), deteccion_visible=round(det, 1),
                              falsos_positivos=round(fp, 1), deteccion_total=round(det_total, 1),
                              temblor=round(tb, 2), f1=round(f1, 1), eventos_pred=len(pred),
                              aciertos=tp, eventos_reales=len(real) if real else 0,
                              cuadros_visibles=int(vis.sum()) if vis is not None else n,
                              cuadros=n))
            print(f"  {cfg:34s} det {det:5.1f}% (FP {fp:5.1f}%, total {det_total:5.1f}%)  "
                  f"temblor {tb:6.2f}  F1 {f1:5.1f}  ({len(pred)} pred, {tp} ok)")
    # promedio de los videos
    if not a.solo:
        for cfg, *_ in CONFIGS:
            fs = [f for f in filas if f["config"] == cfg.strip() and f["video"] != "promedio"]
            prom = dict(video="promedio", config=cfg.strip())
            for k in ("deteccion_visible", "falsos_positivos", "deteccion_total", "temblor", "f1"):
                prom[k] = round(float(np.mean([f[k] for f in fs])), 2 if k == "temblor" else 1)
            for k in ("eventos_pred", "aciertos", "eventos_reales", "cuadros_visibles", "cuadros"):
                prom[k] = int(sum(f[k] for f in fs))
            filas.append(prom)
            print(f"  PROMEDIO {cfg.strip():32s} det {prom['deteccion_visible']:5.1f}% "
                  f"FP {prom['falsos_positivos']:5.1f}%  temblor {prom['temblor']:6.2f}  F1 {prom['f1']:5.1f}")
    nombre_csv = f"ablacion_{a.solo}.csv" if a.solo else "ablacion.csv"
    with open(os.path.join(a.salida, nombre_csv), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(filas[0].keys()))
        wr.writeheader(); wr.writerows(filas)
    print(f"\nTabla guardada en {os.path.join(a.salida, nombre_csv)}")


if __name__ == "__main__":
    main()
