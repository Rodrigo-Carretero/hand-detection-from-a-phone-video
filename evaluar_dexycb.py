"""
Evaluacion en DexYCB (subject-01) con las metricas del enunciado.

Corre el MISMO sistema de correr.py (MediaPipe sin cambios y nuestro sistema)
sobre cada secuencia y camara de DexYCB y compara contra las etiquetas
(joint_2d y pose_y), leidas con el formato del dex-ycb-toolkit.

Estructura esperada (la del toolkit):
    <dexycb>/20200709-subject-01/<secuencia>/meta.yml
    <dexycb>/20200709-subject-01/<secuencia>/<serie>/color_000000.jpg
    <dexycb>/20200709-subject-01/<secuencia>/<serie>/labels_000000.npz
    <dexycb>/calibration/intrinsics/<serie>_640x480.yml

Uso:
    python evaluar_dexycb.py --dexycb D:/dexycb --salida resultados_dexycb
    python evaluar_dexycb.py --dexycb D:/dexycb --max-secuencias 10 --camaras 0,1   # prueba corta

Metricas (las mismas del enunciado):
    - Deteccion (%): cuadros con mano visible en que se encontro la mano. Mano
      visible = etiqueta valida con al menos 11 de los 21 puntos dentro de la imagen.
    - PCK@10 px (%): puntos a 10 px o menos de joint_2d, sobre todos los cuadros con
      mano visible (un cuadro sin deteccion cuenta como 21 puntos fallados).
      Tambien se reporta el PCK solo en cuadros detectados.
    - Temblor (px/cuadro^2): aceleracion media de los 21 puntos.
    - F1 de agarre (%): el agarre real es el primer cuadro en que el objeto tomado
      (ycb_grasp_ind) se mueve mas de --umbral-mov metros respecto a su pose
      inicial (pose_y). Acierto si hay un "agarrar" a +-5 cuadros.
    - Detector sencillo: marca un agarre cuando la mano (MediaPipe sin cambios)
      se detiene junto al objeto (centro del objeto proyectado con la camara).

Con --ajustar busca en subject-01 los parametros del detector de agarre del modo
"levantar" y los guarda en modelos/parametros_levantar.json, que correr.py lee.
subject-01 es el sujeto de desarrollo; el ranking usa otras personas.

Todas las salidas de correr.py (puntos.csv y eventos.csv) quedan en
<salida>/salidas/<secuencia>/<serie>/.
"""
import argparse
import csv
import glob
import itertools
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

# Silencia los mensajes INFO/WARNING de MediaPipe/TFLite (8 procesos los repiten)
os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import correr as C  # noqa: E402

TOL = 5
UMBRAL_PCK = 10.0


# ----------------------------------------------------------------------------
# Lectura de DexYCB
# ----------------------------------------------------------------------------
def leer_yaml(ruta):
    try:
        import yaml

        class _Cargador(yaml.SafeLoader):
            """SafeLoader que acepta las tuplas de Python (!!python/tuple) que traen
            los intrinsecos de DexYCB; las lee como listas sin ejecutar nada."""
        _Cargador.add_constructor("tag:yaml.org,2002:python/tuple",
                                  lambda carg, nodo: carg.construct_sequence(nodo))
        with open(ruta) as f:
            return yaml.load(f, Loader=_Cargador)
    except ImportError:  # lector minimo para meta.yml / intrinsics sin PyYAML
        datos, actual = {}, None
        with open(ruta) as f:
            for linea in f:
                if not linea.strip() or linea.strip().startswith("#"):
                    continue
                sang = len(linea) - len(linea.lstrip())
                k, _, v = linea.strip().partition(":")
                v = v.strip()
                if sang == 0:
                    if v == "":
                        datos[k] = {}; actual = datos[k]
                    else:
                        datos[k] = _valor(v); actual = None
                elif actual is not None:
                    actual[k] = _valor(v)
        return datos


def _valor(v):
    v = v.strip()
    if v.startswith("["):
        return [_valor(x) for x in v.strip("[]").split(",") if x.strip()]
    for tipo in (int, float):
        try:
            return tipo(v)
        except ValueError:
            pass
    return v.strip("'\"")


def intrinsecos(raiz, serie):
    for ruta in (os.path.join(raiz, "calibration", "intrinsics", f"{serie}_640x480.yml"),):
        if os.path.exists(ruta):
            try:
                c = leer_yaml(ruta)["color"]
                return float(c["fx"]), float(c["fy"]), float(c["ppx"]), float(c["ppy"])
            except Exception as e:  # sin intrinsecos solo falta el detector sencillo
                print(f"  aviso: no pude leer {ruta}: {e}", flush=True)
    return None


def etiquetas(carpeta, n, grasp_ind, K, umbral_mov, w=640, h=480):
    """joint_2d (n,21,2) con NaN si no hay etiqueta, mascara de mano visible,
    cuadro de agarre real y centro del objeto en la imagen (n,2)."""
    j2d = np.full((n, 21, 2), np.nan)
    t_obj = np.full((n, 3), np.nan)
    for f in range(n):
        ruta = os.path.join(carpeta, f"labels_{f:06d}.npz")
        if not os.path.exists(ruta):
            continue
        z = np.load(ruta)
        j3 = z["joint_3d"].reshape(-1, 3)
        if not np.all(j3 == -1):
            j2d[f] = z["joint_2d"].reshape(21, 2)
        py = z["pose_y"]
        if grasp_ind < len(py) and np.any(py[grasp_ind] != 0):
            t_obj[f] = py[grasp_ind][:, 3]
    dentro = ((j2d[..., 0] >= 0) & (j2d[..., 0] < w) & (j2d[..., 1] >= 0) & (j2d[..., 1] < h))
    visible = dentro.sum(1) >= 11
    # agarre: el objeto se aleja de su pose inicial
    agarre = None
    ok = ~np.isnan(t_obj[:, 0])
    if ok.any():
        t0 = t_obj[np.where(ok)[0][0]]
        mov = np.linalg.norm(t_obj - t0, axis=1)
        idx = np.where(ok & (mov > umbral_mov))[0]
        if len(idx):
            agarre = int(idx[0])
    obj2d = np.full((n, 2), np.nan)
    if K is not None:
        fx, fy, cx, cy = K
        z = t_obj[:, 2]
        obj2d[:, 0] = fx * t_obj[:, 0] / z + cx
        obj2d[:, 1] = fy * t_obj[:, 1] / z + cy
    return j2d, visible, agarre, obj2d


def listar_videos(raiz, sujeto, max_seq=0, camaras=""):
    base = os.path.join(raiz, sujeto)
    if not os.path.isdir(base):
        sys.exit(f"No encontre {base}. --dexycb debe ser la carpeta que contiene {sujeto}/ y calibration/")
    seqs = sorted(d for d in os.listdir(base) if os.path.isfile(os.path.join(base, d, "meta.yml")))
    if max_seq:
        seqs = seqs[:max_seq]
    videos = []
    for s in seqs:
        meta = leer_yaml(os.path.join(base, s, "meta.yml"))
        series = sorted(d for d in os.listdir(os.path.join(base, s))
                        if os.path.isdir(os.path.join(base, s, d)))
        if camaras:
            sel = [c.strip() for c in camaras.split(",")]
            series = [x for i, x in enumerate(series) if str(i) in sel or x in sel]
        for serie in series:
            videos.append(dict(seq=s, serie=serie, carpeta=os.path.join(base, s, serie),
                               n=int(meta["num_frames"]), grasp_ind=int(meta["ycb_grasp_ind"])))
    return videos


# ----------------------------------------------------------------------------
# Procesamiento de un video (en paralelo)
# ----------------------------------------------------------------------------
def procesar_video(args):
    try:
        return _procesar_video(args)
    except Exception as e:  # un video con problema no detiene los otros 799
        v = args[0]
        print(f"  ERROR en {v['seq']}/{v['serie']}: {type(e).__name__}: {e}", flush=True)
        return None


def _procesar_video(args):
    v, raiz, salida, umbral_mov, sin_luz = args
    cache = os.path.join(salida, "cache", f"{v['seq']}_{v['serie']}.npz")
    if os.path.exists(cache):
        return cache
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    t0 = time.time()
    # exactamente lo que hace "python correr.py --entrada <carpeta> --salida <...>"
    pts, eventos, fps, info = C.procesar(v["carpeta"], progreso=False, devolver_info=True)
    C.guardar(pts, eventos, os.path.join(salida, "salidas", v["seq"], v["serie"]))
    base = np.where((info["fuente_sin_filtro"] == 1)[:, None], info["obs_sin_filtro"], np.nan)
    extra = {}
    if sin_luz:
        o, _, _, inf2 = C.procesar(v["carpeta"], usar_luz=False, progreso=False, devolver_info=True)
        extra = dict(obs_nl=inf2["obs"], fuente_nl=inf2["fuente"])
    K = intrinsecos(raiz, v["serie"])
    j2d, visible, agarre, obj2d = etiquetas(v["carpeta"], len(pts), v["grasp_ind"], K, umbral_mov)
    np.savez_compressed(cache, base=base, obs=info["obs"], fuente=info["fuente"],
                        obs_sf=info["obs_sin_filtro"], fuente_sf=info["fuente_sin_filtro"],
                        j2d=j2d, visible=visible, agarre=-1 if agarre is None else agarre,
                        obj2d=obj2d, fps=fps, segundos=time.time() - t0, **extra)
    return cache


# ----------------------------------------------------------------------------
# Metricas
# ----------------------------------------------------------------------------
def aceleraciones(pts):
    a = pts[2:] - 2 * pts[1:-1] + pts[:-2]
    m = np.linalg.norm(a, axis=2).mean(1)
    return m[~np.isnan(m)]


def detector_sencillo_objeto(pts, obj2d, vel_max=0.04, dist_max=1.5):
    """Linea base del enunciado: agarre cuando la mano se detiene junto al objeto."""
    hay = ~np.isnan(pts[:, 0, 0])
    if hay.sum() < 3:
        return []
    centro = pts[:, [0, 5, 9, 13, 17]].mean(1)
    palma = np.nanmedian(np.linalg.norm(pts[hay, 9] - pts[hay, 0], axis=1))
    vel = np.linalg.norm(np.diff(centro, axis=0, prepend=centro[:1]), axis=1) / palma
    vel = C.suavizar(C.interpolar(vel), 7)
    dist = np.linalg.norm(centro - obj2d, axis=1) / palma
    cerca = hay & (dist < dist_max) & (vel < vel_max)
    idx = np.where(cerca)[0]
    return [(int(idx[0]), "agarrar")] if len(idx) else []


class Acumulador:
    def __init__(self):
        self.vis = self.det = self.pts_ok = self.pts_ok_det = self.n_det = 0
        self.fp_cuadros = self.no_vis = 0
        self.acc = []
        self.tp = self.fp = self.fn = 0

    def agregar(self, pts, z, eventos):
        vis = z["visible"].astype(bool)
        hay = ~np.isnan(pts[:, 0, 0])
        self.vis += vis.sum(); self.det += (hay & vis).sum()
        self.no_vis += (~vis).sum(); self.fp_cuadros += (hay & ~vis).sum()
        err = np.linalg.norm(pts - z["j2d"], axis=2)            # (n,21), NaN si falta algo
        ok = (err <= UMBRAL_PCK) & ~np.isnan(err)
        self.pts_ok += ok[vis].sum()
        self.pts_ok_det += ok[vis & hay].sum(); self.n_det += (vis & hay).sum()
        self.acc.append(aceleraciones(pts))
        g = int(z["agarre"])
        pred = [t for t, e in eventos if e == "agarrar"]
        if g < 0:            # el objeto no se movio: cualquier agarre es falso positivo
            self.fp += len(pred); return
        hit = any(abs(t - g) <= TOL for t in pred)
        self.tp += int(hit); self.fn += int(not hit)
        self.fp += len(pred) - int(hit)

    def resumen(self):
        acc = np.concatenate(self.acc) if self.acc else np.array([])
        p = self.tp / (self.tp + self.fp) if self.tp + self.fp else 0.0
        r = self.tp / (self.tp + self.fn) if self.tp + self.fn else 0.0
        return dict(deteccion=100 * self.det / max(self.vis, 1),
                    falsos_positivos=100 * self.fp_cuadros / max(self.no_vis, 1),
                    pck10=100 * self.pts_ok / max(21 * self.vis, 1),
                    pck10_detectados=100 * self.pts_ok_det / max(21 * self.n_det, 1),
                    temblor=float(acc.mean()) if len(acc) else float("nan"),
                    f1=100 * (2 * p * r / (p + r) if p + r else 0.0),
                    precision=100 * p, recall=100 * r,
                    cuadros_visibles=int(self.vis), agarres=int(self.tp + self.fn))


def configuraciones(z, params):
    """Puntos y eventos de cada fila de la ablacion para un video."""
    fps = float(z["fps"])
    fuente_base = np.where(~np.isnan(z["base"][:, 0]), 1, 0)

    def lev(p):
        return C.detectar_agarre_unico(p, fps, **params)

    def kal(obs, fuente):
        return C.kalman_rts(obs, fuente=fuente).reshape(-1, 21, 2)

    base = z["base"].reshape(-1, 21, 2)
    completo = kal(z["obs"], z["fuente"])
    filas = [
        ("MediaPipe sin cambios + detector sencillo", base, detector_sencillo_objeto(base, z["obj2d"])),
        ("Sistema completo", completo, lev(completo)),
    ]
    sr = kal(z["base"], fuente_base)
    filas.append(("sin recorte y ampliacion", sr, lev(sr)))
    sk = z["obs"].reshape(-1, 21, 2)
    filas.append(("sin Kalman+RTS", sk, lev(sk)))
    sv = kal(z["obs_sf"], z["fuente_sf"])
    filas.append(("sin verificacion (fondo+tamano)", sv, lev(sv)))
    if "obs_nl" in z:
        sl = kal(z["obs_nl"], z["fuente_nl"])
        filas.append(("sin iluminacion (gamma+CLAHE)", sl, lev(sl)))
    filas.append(("MediaPipe sin cambios + nuestro detector de agarre", base, lev(kal(z["base"], fuente_base))))
    return filas


def ajustar(caches, ruta_json):
    """Busca en subject-01 los parametros del detector de agarre (modo levantar)."""
    datos = []
    for c in caches:
        z = dict(np.load(c))
        if int(z["agarre"]) < 0:
            continue
        datos.append((C.kalman_rts(z["obs"], fuente=z["fuente"]).reshape(-1, 21, 2),
                      int(z["agarre"]), float(z["fps"])))
    rejilla = dict(frac=[0.0, 0.1, 0.25, 0.4, 0.6], retraso=[-6, -4, -2, 0, 2, 4, 6],
                   min_pico=[0.3, 0.4, 0.6])
    mejor, f1_mejor = None, -1
    for valores in itertools.product(*rejilla.values()):
        p = dict(zip(rejilla.keys(), valores))
        tp = fp = fn = 0
        for pts, g, fps in datos:
            pred = [t for t, _ in C.detectar_agarre_unico(pts, fps, **p)]
            hit = any(abs(t - g) <= TOL for t in pred)
            tp += hit; fn += not hit; fp += len(pred) - hit
        f1 = 2 * tp / max(2 * tp + fp + fn, 1)
        if f1 > f1_mejor:
            mejor, f1_mejor = p, f1
    with open(ruta_json, "w") as f:
        json.dump(mejor, f, indent=2)
    print(f"Parametros del modo levantar: {mejor} (F1 en subject-01 = {100 * f1_mejor:.1f} %)"
          f" -> {ruta_json}")
    return mejor


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dexycb", required=True, help="carpeta con 20200709-subject-01/ y calibration/")
    ap.add_argument("--sujeto", default="20200709-subject-01")
    ap.add_argument("--salida", default="resultados_dexycb")
    ap.add_argument("--procesos", type=int, default=max(1, (os.cpu_count() or 2)))
    ap.add_argument("--max-secuencias", type=int, default=0, help="0 = las 100")
    ap.add_argument("--camaras", default="", help="indices o series separados por coma (vacio = las 8)")
    ap.add_argument("--umbral-mov", type=float, default=0.005,
                    help="metros que debe moverse el objeto para marcar el agarre real")
    ap.add_argument("--sin-luz", action="store_true",
                    help="corre tambien la fila 'sin iluminacion' (duplica el tiempo)")
    ap.add_argument("--ajustar", action="store_true",
                    help="ajusta los parametros del agarre en este sujeto y los guarda en modelos/")
    a = ap.parse_args()

    videos = listar_videos(a.dexycb, a.sujeto, a.max_secuencias, a.camaras)
    print(f"{len(videos)} videos ({len(set(v['seq'] for v in videos))} secuencias) con {a.procesos} procesos")
    os.makedirs(a.salida, exist_ok=True)
    t0 = time.time()
    tareas = [(v, a.dexycb, a.salida, a.umbral_mov, a.sin_luz) for v in videos]
    caches = []
    with Pool(a.procesos) as pool:
        for k, c in enumerate(pool.imap_unordered(procesar_video, tareas), 1):
            if c is not None:
                caches.append(c)
            if k % 10 == 0 or k == len(tareas):
                print(f"  {k}/{len(tareas)} videos  ({(time.time() - t0) / 60:.1f} min)", flush=True)
    caches.sort()
    if len(caches) < len(tareas):
        print(f"  {len(tareas) - len(caches)} videos fallaron (ver ERROR arriba); se evalua con {len(caches)}")
    if not caches:
        sys.exit("Ningun video se pudo procesar.")

    params = C.cargar_params_levantar()
    if a.ajustar:
        params = ajustar(caches, C.PARAMS_DEXYCB)
        # reescribe eventos.csv con los parametros ajustados (los puntos no cambian)
        for c in caches:
            z = dict(np.load(c))
            seq, serie = os.path.basename(c)[:-4].rsplit("_", 1)
            pts = C.kalman_rts(z["obs"], fuente=z["fuente"]).reshape(-1, 21, 2)
            C.guardar(pts, C.detectar_agarre_unico(pts, float(z["fps"]), **params),
                      os.path.join(a.salida, "salidas", seq, serie))

    acum, por_video = {}, []
    for c in caches:
        z = dict(np.load(c))
        for nombre, pts, eventos in configuraciones(z, params):
            acum.setdefault(nombre, Acumulador()).agregar(pts, z, eventos)
        por_video.append(dict(video=os.path.basename(c)[:-4], agarre_real=int(z["agarre"]),
                              cuadros=len(z["visible"]), visibles=int(z["visible"].sum()),
                              segundos=round(float(z["segundos"]), 1)))

    filas = [dict(config=k, **{m: round(v, 2) for m, v in acum[k].resumen().items()}) for k in acum]
    with open(os.path.join(a.salida, "resumen.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(filas[0].keys()))
        wr.writeheader(); wr.writerows(filas)
    with open(os.path.join(a.salida, "por_video.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(por_video[0].keys()))
        wr.writeheader(); wr.writerows(por_video)
    with open(os.path.join(a.salida, "parametros.json"), "w") as f:
        json.dump(dict(sujeto=a.sujeto, videos=len(caches), umbral_mov=a.umbral_mov,
                       params_levantar=params), f, indent=2)

    print(f"\n{'Configuracion':52s} {'Det%':>6s} {'FP%':>6s} {'PCK10':>6s} {'PCKdet':>7s} "
          f"{'Temblor':>8s} {'F1':>6s}")
    for r in filas:
        print(f"{r['config']:52s} {r['deteccion']:6.1f} {r['falsos_positivos']:6.1f} "
              f"{r['pck10']:6.1f} {r['pck10_detectados']:7.1f} {r['temblor']:8.2f} {r['f1']:6.1f}")
    print(f"\nTablas en {a.salida}/resumen.csv y por_video.csv; salidas de correr.py en {a.salida}/salidas/")


if __name__ == "__main__":
    main()
