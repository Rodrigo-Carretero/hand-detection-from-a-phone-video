"""
Video lado a lado: MediaPipe sin cambios (izquierda) contra el sistema (derecha).

Uso:
    python lado_a_lado.py --video videos/LuzMedia.mp4 \
        --base salidas/LuzMedia_base --sistema salidas/LuzMedia --salida LuzMedia_lado_a_lado.mp4
"""
import argparse
import csv

import cv2
import numpy as np

CONEX = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10),
         (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (0, 17),
         (17, 18), (18, 19), (19, 20)]


def leer_puntos(ruta):
    pts = {}
    with open(ruta) as f:
        r = csv.reader(f); next(r)
        for fila in r:
            if fila[1]:
                pts[int(fila[0])] = np.array(fila[1:], float).reshape(21, 2)
    return pts


def leer_eventos(ruta):
    with open(ruta) as f:
        return {int(r["cuadro"]): r["evento"] for r in csv.DictReader(f)}


def dibujar(img, p, color):
    if p is None:
        return
    for a, b in CONEX:
        cv2.line(img, tuple(p[a].astype(int)), tuple(p[b].astype(int)), color, 2, cv2.LINE_AA)
    for q in p:
        cv2.circle(img, tuple(q.astype(int)), 3, (255, 255, 255), -1, cv2.LINE_AA)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--sistema", required=True)
    ap.add_argument("--salida", required=True)
    a = ap.parse_args()
    pb, ps = leer_puntos(f"{a.base}/puntos.csv"), leer_puntos(f"{a.sistema}/puntos.csv")
    eb, es = leer_eventos(f"{a.base}/eventos.csv"), leer_eventos(f"{a.sistema}/eventos.csv")
    cap = cv2.VideoCapture(a.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    out = None
    i, det_b, det_s = 0, 0, 0
    est_b = est_s = "abierta"
    mostrar_b = mostrar_s = (None, 0)
    while True:
        ok, f = cap.read()
        if not ok:
            break
        izq, der = f.copy(), f.copy()
        dibujar(izq, pb.get(i), (0, 0, 255))
        dibujar(der, ps.get(i), (0, 220, 0))
        det_b += i in pb; det_s += i in ps
        if i in eb:
            mostrar_b = (eb[i].upper(), i); est_b = "cerrada" if eb[i] == "agarrar" else "abierta"
        if i in es:
            mostrar_s = (es[i].upper(), i); est_s = "cerrada" if es[i] == "agarrar" else "abierta"
        for img, tit, det, (ev, t), est, col in (
                (izq, "MediaPipe solo", det_b, mostrar_b, est_b, (0, 0, 255)),
                (der, "Nuestro sistema", det_s, mostrar_s, est_s, (0, 200, 0))):
            cv2.rectangle(img, (0, 0), (img.shape[1], 70), (0, 0, 0), -1)
            cv2.putText(img, tit, (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, col, 2, cv2.LINE_AA)
            cv2.putText(img, f"cuadro {i}  mano {100 * det / (i + 1):.0f}%  pinza {est}", (8, 56),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
            if ev and i - t < 20:
                cv2.putText(img, ev, (8, img.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, 1.4,
                            (0, 255, 255), 3, cv2.LINE_AA)
        frame = np.hstack([izq, np.zeros((f.shape[0], 6, 3), np.uint8), der])
        if out is None:
            out = cv2.VideoWriter(a.salida, cv2.VideoWriter_fourcc(*"mp4v"), fps,
                                  (frame.shape[1], frame.shape[0]))
        out.write(frame)
        i += 1
    out.release()
    print(f"Video lado a lado -> {a.salida}")


if __name__ == "__main__":
    main()
