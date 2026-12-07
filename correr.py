"""
Proyecto Final - Vision Artificial
Del video de celular a la demostracion para robot.

Uso:
    python correr.py --entrada <video o carpeta de imagenes> --salida <carpeta>

Etapas (cada una se puede apagar para la tabla de ablacion):
    1. Recorte y ampliacion de la region de la mano cuando MediaPipe la pierde (tema 2.6)
    2. Correccion de iluminacion en los recortes: gamma automatica + CLAHE (tema 2.4)
    3. Verificacion de los recortes: sustraccion de fondo + morfologia + tamano (3.5, 4.3)
    4. Filtro de Kalman + suavizador RTS ponderado por origen (tema 6.1)
    5. Agarre/suelta con descriptores de posicion y velocidad de la palma (tema 5.1):
       - modo "caja" (videos propios): k-medias de las zonas donde la mano se detiene
         + maquina de estados -> agarrar y soltar
       - modo "levantar" (DexYCB): la persona toma un objeto y lo levanta; el agarre
         es el arranque del levantamiento despues de la pausa junto al objeto
       Con --modo auto (por defecto) se usa "levantar" en carpetas de DexYCB
       (color_*.jpg) y "caja" en cualquier otro video.

El modelo de MediaPipe va en modelos/hand_landmarker.task. Si no esta, correr.py
lo descarga solo la primera vez (ver LEEME.md).

Salida:
    puntos.csv  -> cuadro,x0,y0,...,x20,y20   (vacio si no hay mano)
    eventos.csv -> cuadro,evento              (agarrar / soltar)
"""
import argparse
import csv
import glob
import os
import sys

import cv2
import numpy as np

os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import mediapipe as mp  # noqa: E402
from mediapipe.tasks.python import BaseOptions, vision  # noqa: E402

AQUI = os.path.dirname(os.path.abspath(__file__))
MODELO = os.path.join(AQUI, "modelos", "hand_landmarker.task")
URL_MODELO = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
              "hand_landmarker/float16/latest/hand_landmarker.task")
PARAMS_DEXYCB = os.path.join(AQUI, "modelos", "parametros_levantar.json")
TIPS = [4, 8, 12, 16, 20]


def asegurar_modelo():
    """Verifica que exista modelos/hand_landmarker.task; si no, lo descarga."""
    if os.path.exists(MODELO) and os.path.getsize(MODELO) > 1_000_000:
        return
    os.makedirs(os.path.dirname(MODELO), exist_ok=True)
    print(f"No encontre {MODELO}; descargando el modelo oficial de MediaPipe...")
    try:
        import urllib.request
        tmp = MODELO + ".part"
        urllib.request.urlretrieve(URL_MODELO, tmp)
        os.replace(tmp, MODELO)
    except Exception as e:  # sin internet, proxy, etc.
        sys.exit(f"No se pudo descargar el modelo ({e}).\n"
                 f"Descargalo a mano desde\n  {URL_MODELO}\n"
                 f"y guardalo como {MODELO}")


# ----------------------------------------------------------------------------
# Lectura de entrada
# ----------------------------------------------------------------------------
def es_dexycb(entrada):
    """Carpeta con imagenes color_XXXXXX.jpg (formato de DexYCB)."""
    return os.path.isdir(entrada) and bool(glob.glob(os.path.join(entrada, "color_*.jpg")))


def leer_cuadros(entrada):
    """Devuelve (generador de cuadros BGR, fps, numero de cuadros)."""
    if os.path.isdir(entrada):
        # DexYCB guarda color_XXXXXX.jpg junto con mapas de profundidad .png:
        # se usan solo las imagenes de color si existen.
        archivos = sorted(glob.glob(os.path.join(entrada, "color_*.jpg")))
        if not archivos:
            for ext in ("*.jpg", "*.jpeg", "*.png", "*.bmp"):
                archivos = sorted(glob.glob(os.path.join(entrada, ext)))
                if archivos:
                    break
        def gen():
            for f in archivos:
                yield cv2.imread(f)
        return gen(), 30.0, len(archivos)
    cap = cv2.VideoCapture(entrada)
    if not cap.isOpened():
        sys.exit(f"No se pudo abrir {entrada}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    def gen():
        while True:
            ok, f = cap.read()
            if not ok:
                break
            yield f
        cap.release()
    return gen(), fps, n


# ----------------------------------------------------------------------------
# Etapa 1: correccion de iluminacion
# ----------------------------------------------------------------------------
_clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))


def corregir_iluminacion(bgr):
    """Gamma automatica (lleva la luminancia media a ~0.45) + CLAHE en L de LAB."""
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    L = lab[:, :, 0]
    media = max(L.mean() / 255.0, 1e-3)
    if media < 0.40:  # solo aclara escenas oscuras
        gamma = np.clip(np.log(0.45) / np.log(media), 0.3, 1.0)
        tabla = (np.linspace(0, 1, 256) ** gamma * 255).astype(np.uint8)
        L = cv2.LUT(L, tabla)
    lab[:, :, 0] = _clahe.apply(L)
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


# ----------------------------------------------------------------------------
# MediaPipe
# ----------------------------------------------------------------------------
def crear_detector(modo, conf=0.5):
    asegurar_modelo()
    opciones = vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=MODELO),
        running_mode=modo,
        num_hands=1,
        min_hand_detection_confidence=conf,
        min_hand_presence_confidence=conf,
        min_tracking_confidence=conf,
    )
    return vision.HandLandmarker.create_from_options(opciones)


def a_mp(bgr):
    return mp.Image(image_format=mp.ImageFormat.SRGB,
                    data=np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))


def resultado_a_pixeles(res, w, h):
    if not res.hand_landmarks:
        return None
    lm = res.hand_landmarks[0]
    return np.array([[p.x * w, p.y * h] for p in lm], dtype=np.float32)


# ----------------------------------------------------------------------------
# Etapa 2: recortar y ampliar la region de la mano
# ----------------------------------------------------------------------------
def caja_desde_puntos(p, w, h, escala=2.0):
    x0, y0 = p.min(0)
    x1, y1 = p.max(0)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    lado = max(x1 - x0, y1 - y0, 40) * escala
    xa, ya = int(max(0, cx - lado / 2)), int(max(0, cy - lado / 2))
    xb, yb = int(min(w, cx + lado / 2)), int(min(h, cy + lado / 2))
    return xa, ya, xb, yb


def detectar_en_recorte(det_img, bgr, caja, tam=320):
    xa, ya, xb, yb = caja
    if xb - xa < 16 or yb - ya < 16:
        return None
    rec = bgr[ya:yb, xa:xb]
    s = tam / max(rec.shape[:2])
    rec = cv2.resize(rec, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
    res = det_img.detect(a_mp(rec))
    p = resultado_a_pixeles(res, rec.shape[1], rec.shape[0])
    if p is None:
        return None
    return p / s + np.array([xa, ya], dtype=np.float32)


# ----------------------------------------------------------------------------
# Etapa 3: filtro de Kalman (velocidad constante) + suavizador RTS
# ----------------------------------------------------------------------------
def kalman_rts(obs, q=4.0, r=9.0, max_hueco=10, fuente=None, r_recorte=400.0):
    """obs: (T, 42) con NaN donde no hay medicion. Devuelve (T, 42) suavizado.
    Los huecos de mas de max_hueco cuadros se dejan vacios.
    fuente (opcional): 1 = MediaPipe en cuadro completo, 2 = recorte/mosaico. Las
    mediciones de recorte son menos confiables, asi que usan un ruido de medicion
    mayor (r_recorte) y el filtro les da menos peso."""
    T, D = obs.shape
    F = np.array([[1, 1], [0, 1]], float)
    Q = q * np.array([[1 / 4, 1 / 2], [1 / 2, 1]], float)
    H = np.array([[1, 0]], float)
    xs = np.zeros((T, D, 2)); Ps = np.zeros((T, D, 2, 2))
    xp = np.zeros((T, D, 2)); Pp = np.zeros((T, D, 2, 2))
    x = np.zeros((D, 2)); P = np.tile(np.eye(2) * 1e6, (D, 1, 1))
    iniciado = False
    for t in range(T):
        x = x @ F.T
        P = F @ P @ F.T + Q
        xp[t], Pp[t] = x, P
        z = obs[t]
        if not np.isnan(z[0]):
            r_t = r_recorte if (fuente is not None and fuente[t] >= 2) else r
            if not iniciado:
                x = np.stack([z, np.zeros(D)], 1)
                P = np.tile(np.diag([r_t, 100.0]), (D, 1, 1))
                iniciado = True
            else:
                S = P[:, 0, 0] + r_t
                K = P[:, :, 0] / S[:, None]
                y = z - x[:, 0]
                x = x + K * y[:, None]
                P = P - K[:, :, None] * P[:, 0, :][:, None, :]
        xs[t], Ps[t] = x, P
    # RTS hacia atras
    xr = xs.copy()
    for t in range(T - 2, -1, -1):
        Pinv = np.linalg.inv(Pp[t + 1] + np.eye(2) * 1e-9)
        C = Ps[t] @ F.T @ Pinv
        xr[t] = xs[t] + np.einsum("dij,dj->di", C, xr[t + 1] - xp[t + 1])
    salida = xr[:, :, 0]
    # quitar huecos largos y extremos sin observacion
    tiene = ~np.isnan(obs[:, 0])
    idx = np.where(tiene)[0]
    salida[:] = np.where(tiene[:, None], salida, np.nan)
    if len(idx):
        for a, b in zip(idx[:-1], idx[1:]):
            if 1 < b - a <= max_hueco + 1:
                salida[a + 1:b] = xr[a + 1:b, :, 0]
    return salida


# ----------------------------------------------------------------------------
# Etapa 4: detector de agarre / suelta
# ----------------------------------------------------------------------------
def suavizar(v, k=5):
    if len(v) < k:
        return v
    return np.convolve(np.pad(v, k // 2, mode="edge"), np.ones(k) / k, mode="valid")


def interpolar(v):
    v = v.copy(); i = np.arange(len(v)); ok = ~np.isnan(v)
    if ok.sum() < 2:
        return v
    v[~ok] = np.interp(i[~ok], i[ok], v[ok])
    return v


def mu_bajo(x, a, b):
    """Pertenencia difusa 'bajo': 1 si x<=a, 0 si x>=b, lineal en medio."""
    return np.clip((b - x) / (b - a), 0, 1)


def kmedias_2(X, iters=20):
    """k-medias con k=2 (sin librerias extra). Devuelve etiquetas 0/1."""
    if len(X) < 2:
        return np.zeros(len(X), int)
    c = X[[0, int(np.argmax(np.linalg.norm(X - X[0], axis=1)))]].astype(float)
    for _ in range(iters):
        et = np.argmin(np.linalg.norm(X[:, None] - c[None], axis=2), axis=1)
        for k in (0, 1):
            if (et == k).any():
                c[k] = X[et == k].mean(0)
    return et


def _adelanto(visita, maximo, variable=True):
    """El cierre/apertura de la mano ocurre un poco antes de salir de la zona. Con
    movimientos lentos (visitas largas) se adelanta hasta 'maximo' cuadros; con
    movimientos rapidos (visitas cortas) casi nada. Con variable=False se usa
    siempre el adelanto fijo 'maximo' (primera version, para la ablacion)."""
    if not variable:
        return int(maximo)
    return int(min(maximo, round(0.15 * (visita[2] - visita[1]))))


def detectar_eventos(pts, fps=30.0, radio=0.3, min_cuadros=3, min_estancia=15, adelanto=6,
                     solo_lentos=True, adelanto_variable=True):
    """Detector de agarre/suelta para la tarea "pasar objetos de una caja a otra".

    1. Descriptor de posicion: centro de la palma en cada cuadro con mano.
    2. k-medias (k=2) sobre esas posiciones -> zona de recoger (A) y zona de dejar (B).
       La zona donde la mano se queda primero es la de recoger.
    3. Cada cuadro se etiqueta A, B o "en transito" segun su distancia a cada centro
       (radio = fraccion de la distancia entre centros). Las visitas de menos de
       min_cuadros detecciones se ignoran (ruido).
    4. Maquina de estados: al pasar de A a B se marca "agarrar" en el ultimo cuadro
       dentro de A (la mano se va con el objeto); al pasar de B a A se marca "soltar"
       en el ultimo cuadro dentro de B (la mano se va sin el objeto).
    5. Cada evento se adelanta min(adelanto, 0.15 * duracion de la visita) cuadros.

    Para la ablacion: solo_lentos=False ajusta el k-medias con todos los cuadros y
    adelanto_variable=False usa un adelanto fijo de 'adelanto' cuadros.
    """
    hay = ~np.isnan(pts[:, 0, 0])
    if hay.sum() < 10:
        return []
    centro = pts[:, [0, 5, 9, 13, 17]].mean(1)
    idx = np.where(hay)[0]
    X = centro[idx]
    # Las zonas son donde la mano se detiene: el k-medias se ajusta solo con los
    # cuadros lentos (velocidad <= mediana), asi el trayecto de entrada/salida de
    # la mano no jala los centros.
    palma_m = np.nanmedian(np.linalg.norm(pts[idx, 9] - pts[idx, 0], axis=1))
    # velocidad solo entre cuadros consecutivos con mano (sin interpolar huecos,
    # que harian parecer lenta a la mano al entrar o salir del cuadro)
    vel = np.full(len(pts), np.nan)
    vel[1:] = np.linalg.norm(np.diff(centro, axis=0), axis=1) / palma_m
    vel = vel[idx]
    lentos = vel <= np.nanmedian(vel)
    Xl = X[lentos] if (solo_lentos and lentos.sum() >= 10) else X
    et = kmedias_2(Xl)
    c = np.array([Xl[et == k].mean(0) if (et == k).any() else Xl.mean(0) for k in (0, 1)])
    sep = np.linalg.norm(c[0] - c[1])
    if sep < 1e-6:
        return []
    d = np.linalg.norm(X[:, None] - c[None], axis=2)          # (n, 2)
    zona = np.where(d.min(1) <= max(radio, 0.0) * sep, d.argmin(1), -1)
    # visitas: tramos consecutivos (en detecciones) en la misma zona
    visitas = []
    for t, z in zip(idx, zona):
        if z < 0:
            continue
        if visitas and visitas[-1][0] == z:
            visitas[-1][2] = t; visitas[-1][3] += 1
        else:
            visitas.append([z, t, t, 1])
    visitas = [v for v in visitas if v[3] >= min_cuadros]
    # fusionar visitas consecutivas a la misma zona
    fus = []
    for v in visitas:
        if fus and fus[-1][0] == v[0]:
            fus[-1][2] = v[2]; fus[-1][3] += v[3]
        else:
            fus.append(list(v))
    # la zona de recoger es la de la primera visita larga (la mano entra al cuadro
    # pasando por cualquier lado, pero se queda en A para tomar el primer objeto)
    larga = [k for k, v in enumerate(fus) if v[2] - v[1] >= min_estancia]
    if not larga:
        return []
    fus = fus[larga[0]:]
    if len(fus) < 2:
        return []
    zona_A = fus[0][0]
    eventos = []
    for v in fus[:-1]:
        eventos.append((max(int(v[2]) - _adelanto(v, adelanto, adelanto_variable), 0),
                        "agarrar" if v[0] == zona_A else "soltar"))
    # la ultima visita: si termina en B y la mano se va, tambien es un "soltar"
    if fus[-1][0] != zona_A:
        eventos.append((max(int(fus[-1][2]) - _adelanto(fus[-1], adelanto, adelanto_variable), 0),
                        "soltar"))
    return eventos


# ----------------------------------------------------------------------------
# Etapa 5b: agarre unico (modo "levantar", DexYCB)
# ----------------------------------------------------------------------------
PARAMS_LEVANTAR = dict(frac=0.25, retraso=0, min_pico=0.4)


def cargar_params_levantar():
    """Parametros del modo levantar. Si existe modelos/parametros_levantar.json (lo
    escribe evaluar_dexycb.py --ajustar con subject-01) se usan esos valores."""
    p = dict(PARAMS_LEVANTAR)
    if os.path.exists(PARAMS_DEXYCB):
        import json
        with open(PARAMS_DEXYCB) as f:
            p.update({k: v for k, v in json.load(f).items() if k in p})
    return p


def velocidad_palma(pts, k=5):
    """Velocidad del centro de la palma normalizada por el tamano de la palma
    (interpolada en huecos cortos y suavizada). NaN fuera del tramo con mano."""
    hay = ~np.isnan(pts[:, 0, 0])
    v = np.full(len(pts), np.nan)
    if hay.sum() < 3:
        return v
    centro = pts[:, [0, 5, 9, 13, 17]].mean(1)
    palma = np.nanmedian(np.linalg.norm(pts[hay, 9] - pts[hay, 0], axis=1))
    a, b = np.where(hay)[0][[0, -1]]
    cx, cy = interpolar(centro[a:b + 1, 0]), interpolar(centro[a:b + 1, 1])
    d = np.hypot(np.diff(cx, prepend=cx[0]), np.diff(cy, prepend=cy[0])) / max(palma, 1e-6)
    v[a:b + 1] = suavizar(d, k)
    return v


def detectar_agarre_unico(pts, fps=30.0, frac=0.25, retraso=0, min_pico=0.4):
    """Agarre en una secuencia "tomar y levantar" (DexYCB: la persona parte de una
    pose relajada, toma un objeto de la mesa y lo sostiene en el aire).

    Descriptor de movimiento: velocidad de la palma v(t). El perfil tipico es
    alcance (v alta) -> pausa para cerrar la mano junto al objeto (v baja) ->
    levantamiento (v sube otra vez). El objeto empieza a moverse cuando arranca
    el levantamiento, asi que:
      1. Se buscan los minimos locales de v con movimiento antes y despues
         (pico >= min_pico * max(v) en ambos lados).
      2. Se elige el valle mas profundo (min(pico antes, pico despues) - v).
      3. El agarre es el primer cuadro despues del valle en que v sube
         frac * (pico despues - v_valle), mas 'retraso' cuadros.
    Si no hay un valle claro (por ejemplo, la mano ya estaba en el objeto), se usa
    el cuadro de velocidad minima en la mitad central del tramo con mano."""
    v = velocidad_palma(pts)
    ok = ~np.isnan(v)
    if ok.sum() < 8:
        return []
    idx = np.where(ok)[0]
    a, b = idx[0], idx[-1]
    w = v[a:b + 1]
    vmax = np.max(w)
    if vmax <= 0:
        return []
    mejor, prof_mejor = None, 0.0
    for i in range(1, len(w) - 1):
        if not (w[i] <= w[i - 1] and w[i] <= w[i + 1]):
            continue
        antes, despues = np.max(w[:i + 1]), np.max(w[i:])
        if antes < min_pico * vmax or despues < min_pico * vmax:
            continue
        prof = min(antes, despues) - w[i]
        if prof > prof_mejor:
            mejor, prof_mejor = i, prof
    if mejor is None:
        n = len(w)
        c0, c1 = n // 4, max(n // 4 + 1, 3 * n // 4)
        t = a + c0 + int(np.argmin(w[c0:c1]))
    else:
        despues = np.max(w[mejor:])
        umbral = w[mejor] + frac * (despues - w[mejor])
        sube = np.where(w[mejor:] >= umbral)[0]
        t = a + mejor + (int(sube[0]) if len(sube) else 0)
    t = int(np.clip(t + retraso, 0, len(pts) - 1))
    return [(t, "agarrar")]


# ----------------------------------------------------------------------------
# Pipeline
# ----------------------------------------------------------------------------
def detectar_por_mosaico(det_img, bgr, lados=(1.0, 2 / 3), tam=256):
    """Busca la mano en recortes cuadrados traslapados (mosaico multiescala) y los
    amplia antes de pasarlos al modelo. Devuelve el primer acierto en pixeles."""
    h, w = bgr.shape[:2]
    for frac in lados:
        lado = int(min(h, w) * frac)
        paso = lado // 2 if frac < 1 else max((max(h, w) - lado) // 2, 1)
        ys = list(range(0, max(h - lado, 0) + 1, paso)) or [0]
        xs = list(range(0, max(w - lado, 0) + 1, paso)) or [0]
        for y in ys:
            for x in xs:
                p = detectar_en_recorte(det_img, bgr, (x, y, x + lado, y + lado), tam)
                if p is not None:
                    return p
    return None


# ----------------------------------------------------------------------------
# Etapa 2c: verificacion por sustraccion de fondo + tamano de palma
# ----------------------------------------------------------------------------
ESC_FONDO = 0.5


def fondo_mediana(muestras):
    """Modelo de fondo = mediana temporal de cuadros muestreados (la mano se mueve,
    el fondo no)."""
    return np.median(np.stack(muestras), axis=0).astype(np.uint8)


def fraccion_movil(gris, fondo, p, umbral=25):
    """Fraccion de pixeles dentro del casco convexo de la mano que difieren del fondo
    (umbral + apertura morfologica)."""
    dif = (cv2.absdiff(gris, fondo) > umbral).astype(np.uint8)
    dif = cv2.morphologyEx(dif, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    m = np.zeros_like(dif)
    cv2.fillConvexPoly(m, cv2.convexHull((p * ESC_FONDO).astype(np.int32)), 1)
    area = m.sum()
    return float((dif & m).sum() / area) if area > 0 else 0.0


def filtrar_falsos(obs, fuente, grises, fondo, min_movil=0.3, min_tam=0.35):
    """Descarta detecciones de recorte/mosaico que no se mueven respecto al fondo
    o cuyo tamano de palma no es plausible."""
    obs = obs.copy()
    p = obs.reshape(-1, 21, 2)
    tam = np.linalg.norm(np.max(p, 1) - np.min(p, 1), axis=1)   # diagonal de la caja
    ref = tam[fuente == 1]
    med = np.nanmedian(ref) if np.sum(~np.isnan(ref)) >= 10 else np.nanmedian(tam)
    for t in np.where(fuente >= 2)[0]:
        malo = not (min_tam * med <= tam[t] <= 2.5 * med)
        if not malo and fondo is not None and t in grises:
            malo = fraccion_movil(grises[t], fondo, p[t]) < min_movil
        if malo:
            obs[t] = np.nan
            fuente[t] = 0
    return obs, fuente


def detector_sencillo(pts, separacion=12):
    """Linea base del enunciado para el objetivo 2: marca un evento cuando la mano
    se detiene. En video propio no hay posicion del objeto, asi que alterna
    agarrar/soltar (en DexYCB, evaluar_dexycb.py usa ademas la posicion del objeto)."""
    hay = ~np.isnan(pts[:, 0, 0])
    if hay.sum() < 3:
        return []
    centro = pts[:, [0, 5, 9, 13, 17]].mean(1)
    palma = np.linalg.norm(pts[:, 9] - pts[:, 0], axis=1)
    vel = np.linalg.norm(np.diff(centro, axis=0, prepend=centro[:1]), axis=1) / palma
    vel = suavizar(interpolar(vel), 7)
    quieto = (vel < 0.04) & hay
    eventos, ultimo = [], -999
    for t in range(1, len(vel)):
        if quieto[t] and not quieto[t - 1] and t - ultimo >= separacion:
            eventos.append((t, "agarrar" if len(eventos) % 2 == 0 else "soltar"))
            ultimo = t
    return eventos


def eventos_segun_modo(pts, fps, modo, solo_lentos=True, adelanto_variable=True):
    """modo 'caja' -> agarrar y soltar (videos propios); 'levantar' -> un agarre."""
    if modo == "levantar":
        return detectar_agarre_unico(pts, fps, **cargar_params_levantar())
    return detectar_eventos(pts, fps, solo_lentos=solo_lentos,
                            adelanto_variable=adelanto_variable)


def procesar(entrada, usar_luz=True, usar_recorte=True, usar_kalman=True,
             detectar=True, progreso=True, devolver_crudo=False, usar_verif=True,
             modo="auto", solo_lentos=True, adelanto_variable=True, devolver_info=False):
    if modo == "auto":
        modo = "levantar" if es_dexycb(entrada) else "caja"
    cuadros, fps, n = leer_cuadros(entrada)
    det_vid = crear_detector(vision.RunningMode.VIDEO)
    det_img = crear_detector(vision.RunningMode.IMAGE, conf=0.3) if usar_recorte else None
    obs, fuente, grises, muestras = [], [], {}, []
    ultimo, edad = None, 999
    for i, bgr in enumerate(cuadros):
        h, w = bgr.shape[:2]
        src = 0
        # 1) MediaPipe sobre el cuadro completo (modo video, con seguimiento interno)
        p = resultado_a_pixeles(det_vid.detect_for_video(a_mp(bgr), int(i * 1000 / fps)), w, h)
        src = 1 if p is not None else 0
        if usar_recorte and i % 10 == 0:
            muestras.append(cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), None,
                                       fx=ESC_FONDO, fy=ESC_FONDO))
        if p is None and usar_recorte:
            img = corregir_iluminacion(bgr) if usar_luz else bgr
            # 2a) recorte alrededor de la ultima posicion conocida
            if ultimo is not None and edad <= 15:
                p = detectar_en_recorte(det_img, img, caja_desde_puntos(ultimo, w, h, 2.0 + 0.1 * edad))
            # 2b) mosaico multiescala ampliado
            if p is None:
                p = detectar_por_mosaico(det_img, img)
            if p is not None:
                src = 2
                grises[i] = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), None,
                                       fx=ESC_FONDO, fy=ESC_FONDO)
        if p is not None:
            ultimo, edad = p, 0
        else:
            edad += 1
        obs.append(p.reshape(-1) if p is not None else np.full(42, np.nan))
        fuente.append(src)
        if progreso and i % 100 == 0:
            print(f"  cuadro {i}/{n}", end="\r", flush=True)
    det_vid.close()
    if det_img:
        det_img.close()
    obs = np.array(obs, dtype=np.float64)
    fuente = np.array(fuente)
    obs_sin_filtro = obs.copy()
    fuente_sin_filtro = fuente.copy()
    if usar_recorte and usar_verif:
        fondo = fondo_mediana(muestras) if len(muestras) >= 5 else None
        obs, fuente = filtrar_falsos(obs, fuente, grises, fondo)
    if devolver_crudo:
        return obs, fps, obs_sin_filtro
    pts = kalman_rts(obs, fuente=fuente) if usar_kalman else obs
    pts = pts.reshape(-1, 21, 2)
    eventos = eventos_segun_modo(pts, fps, modo, solo_lentos, adelanto_variable) if detectar else []
    if devolver_info:
        info = dict(obs=obs, fuente=fuente, obs_sin_filtro=obs_sin_filtro,
                    fuente_sin_filtro=fuente_sin_filtro, modo=modo)
        return pts, eventos, fps, info
    return pts, eventos, fps


def guardar(pts, eventos, salida):
    os.makedirs(salida, exist_ok=True)
    with open(os.path.join(salida, "puntos.csv"), "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["cuadro"] + [f"{c}{k}" for k in range(21) for c in "xy"])
        for i, p in enumerate(pts):
            if np.isnan(p[0, 0]):
                wr.writerow([i] + [""] * 42)
            else:
                wr.writerow([i] + [f"{v:.1f}" for v in p.reshape(-1)])
    with open(os.path.join(salida, "eventos.csv"), "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["cuadro", "evento"])
        wr.writerows(eventos)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--entrada", required=True, help="video o carpeta de imagenes")
    ap.add_argument("--salida", required=True, help="carpeta de salida")
    ap.add_argument("--sin-luz", action="store_true", help="apaga gamma+CLAHE")
    ap.add_argument("--sin-recorte", action="store_true", help="apaga recorte y ampliacion")
    ap.add_argument("--sin-kalman", action="store_true", help="apaga Kalman+RTS")
    ap.add_argument("--sin-verificacion", action="store_true",
                    help="apaga la verificacion por sustraccion de fondo")
    ap.add_argument("--kmedias-todos", action="store_true",
                    help="ablacion: k-medias con todos los cuadros (no solo los lentos)")
    ap.add_argument("--adelanto-fijo", action="store_true",
                    help="ablacion: adelanto fijo de 6 cuadros (no depende de la visita)")
    ap.add_argument("--modo", choices=["auto", "caja", "levantar"], default="auto",
                    help="auto: 'levantar' en carpetas de DexYCB, 'caja' en lo demas")
    ap.add_argument("--base", action="store_true",
                    help="MediaPipe sin cambios + detector sencillo (apaga todas las etapas)")
    a = ap.parse_args()
    if not os.path.exists(a.entrada):
        sys.exit(f"No existe la entrada: {a.entrada}")
    if a.base:
        a.sin_luz = a.sin_recorte = a.sin_kalman = a.sin_verificacion = True
    pts, eventos, fps = procesar(a.entrada, not a.sin_luz, not a.sin_recorte, not a.sin_kalman,
                                 usar_verif=not a.sin_verificacion, modo=a.modo,
                                 solo_lentos=not a.kmedias_todos,
                                 adelanto_variable=not a.adelanto_fijo,
                                 detectar=not a.base)
    if a.base:
        eventos = detector_sencillo(pts)
    guardar(pts, eventos, a.salida)
    det = (~np.isnan(pts[:, 0, 0])).mean() * 100
    print(f"\nListo: {len(pts)} cuadros, mano en {det:.1f} %, {len(eventos)} eventos -> {a.salida}")


if __name__ == "__main__":
    main()
