"""
Evaluacion y tabla de ablacion sobre los videos propios.

Uso:
    python evaluar.py --videos videos --anotaciones anotaciones --salida resultados

Para cada video corre MediaPipe sin cambios y el sistema con cada etapa
apagada (ablacion) y reporta:
    - Tasa de deteccion (%): cuadros con mano encontrada / cuadros totales
    - Temblor (px/cuadro^2): aceleracion media de los 21 puntos
    - F1 de eventos (%): eventos a +-5 cuadros del real (agarrar y soltar)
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


def detector_sencillo(pts, separacion=12):
    """Linea base del enunciado: marca un evento cuando la mano se detiene.
    Sin informacion de objeto en video propio, alterna agarrar/soltar."""
    hay = ~np.isnan(pts[:, 0, 0])
    centro = pts[:, [0, 5, 9, 13, 17]].mean(1)
    palma = np.linalg.norm(pts[:, 9] - pts[:, 0], axis=1)
    vel = np.linalg.norm(np.diff(centro, axis=0, prepend=centro[:1]), axis=1) / palma
    vel = C.suavizar(C.interpolar(vel), 7)
    quieto = (vel < 0.04) & hay
    eventos, ultimo = [], -999
    for t in range(1, len(vel)):
        if quieto[t] and not quieto[t - 1] and t - ultimo >= separacion:
            eventos.append((t, "agarrar" if len(eventos) % 2 == 0 else "soltar"))
            ultimo = t
    return eventos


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


CONFIGS = [
    # nombre, clave de observaciones, usar Kalman
    ("MediaPipe sin cambios", "c1", False),
    ("Sistema completo", "r1", True),
    ("  sin recorte y ampliacion", "c1", True),
    ("  sin Kalman+RTS", "r1", False),
    ("  sin verificacion (fondo+tamano)", "u1", True),
    ("  sin iluminacion (gamma+CLAHE)", "r0", True),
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
        ruta_gt = os.path.join(a.anotaciones, f"{nombre}.csv")
        real = leer_eventos(ruta_gt) if os.path.exists(ruta_gt) else None
        for cfg, clave, kal in CONFIGS:
            obs = z[clave]
            pts = (C.kalman_rts(obs, fuente=fuente_de(z["c1"], obs)) if kal else obs).reshape(-1, 21, 2)
            det = (~np.isnan(pts[:, 0, 0])).mean() * 100
            tb = temblor(pts)
            if cfg == "MediaPipe sin cambios":
                pred = detector_sencillo(pts)
                cfg_ev = "MediaPipe + detector sencillo"
            else:
                pred = C.detectar_eventos(pts, fps)
                cfg_ev = cfg
            f1, tp = f1_eventos(pred, real) if real else (float("nan"), 0)
            filas.append(dict(video=nombre, config=cfg, deteccion=round(det, 1),
                              temblor=round(tb, 2), f1=round(f1, 1),
                              eventos_pred=len(pred), aciertos=tp,
                              eventos_reales=len(real) if real else 0))
            print(f"  {cfg:34s} det {det:5.1f}%  temblor {tb:6.2f}  F1 {f1:5.1f}  ({len(pred)} pred, {tp} ok)")
    nombre_csv = f"ablacion_{a.solo}.csv" if a.solo else "ablacion.csv"
    with open(os.path.join(a.salida, nombre_csv), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(filas[0].keys()))
        wr.writeheader(); wr.writerows(filas)
    print(f"\nTabla guardada en {os.path.join(a.salida, nombre_csv)}")


if __name__ == "__main__":
    main()
