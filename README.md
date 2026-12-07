# Proyecto Final – Visión Artificial
**Del video de celular a la demostración para robot**

Equipo: Rafael Corro Campos y Rodrigo Daniel Carretero Santamaría

El sistema mejora el seguimiento de la mano de MediaPipe Hands y detecta cuándo la mano agarra y cuándo suelta un objeto. Corre sin GPU.

> `LEEME.md` y `README.md` tienen el mismo contenido (`LEEME.md` es el que pide el enunciado; `README.md` es el que muestra GitHub).

## Instalación
```bash
pip install -r requirements.txt
```
Probado con Python 3.10–3.12 y MediaPipe 0.10.

### Modelo de MediaPipe
El modelo **ya está en el repositorio**: `modelos/hand_landmarker.task` (7.8 MB). `correr.py` lo busca ahí.

Si por alguna razón falta, `correr.py` lo descarga solo la primera vez que se ejecuta. Para bajarlo a mano:
```bash
# Linux / macOS
curl -L -o modelos/hand_landmarker.task https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task
# Windows (PowerShell)
Invoke-WebRequest https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task -OutFile modelos/hand_landmarker.task
```

## Uso (un solo comando)
```bash
python correr.py --entrada <video o carpeta de imágenes> --salida <carpeta>
```
Ejemplos:
```bash
python correr.py --entrada videos/1_BuenaLuz.mp4 --salida salidas/1_BuenaLuz
python correr.py --entrada D:/dexycb/20200709-subject-01/20200709_141754/836212060125 --salida salida_dex
```
El programa escribe dos archivos en la carpeta de salida:
- `puntos.csv`: `cuadro,x0,y0,...,x20,y20` en píxeles, con los puntos en el orden de MediaPipe (0 = muñeca … 20 = punta del meñique). La fila va vacía si no hay mano.
- `eventos.csv`: `cuadro,evento`, donde el evento es `agarrar` o `soltar`.

**Modo de eventos (automático).** Con una carpeta de DexYCB (imágenes `color_*.jpg`) el programa lee solo esas imágenes, ignora los mapas de profundidad y usa el modo `levantar`: un agarre por secuencia, porque en DexYCB la persona toma un objeto y lo levanta. Con cualquier video usa el modo `caja`: agarrar y soltar, para la tarea de pasar objetos de una caja a otra. Se puede forzar con `--modo caja` o `--modo levantar`.

Tarda unos 2.5 min por cada 30 s de video vertical en una CPU de 2 núcleos; una carpeta de DexYCB (72 cuadros) tarda unos segundos.

### Banderas (una por fila de la ablación)
| Bandera | Qué hace |
|---|---|
| `--base` | MediaPipe sin cambios + detector sencillo (apaga todas las etapas) |
| `--sin-recorte` | apaga el recorte y la ampliación |
| `--sin-luz` | apaga gamma + CLAHE |
| `--sin-verificacion` | apaga la verificación por fondo y tamaño |
| `--sin-kalman` | apaga Kalman + RTS |
| `--kmedias-todos` | k-medias con todos los cuadros (no solo los lentos) |
| `--adelanto-fijo` | adelanto fijo de 6 cuadros (no depende de la duración de la visita) |

## Etapas del sistema (técnicas del curso)
| Etapa | Técnica (tema) | Qué resuelve |
|---|---|---|
| 1 | MediaPipe Hand Landmarker en modo video | Línea base |
| 2 | Recortar y ampliar la región de la mano: primero alrededor de la última posición conocida y, si no, con un mosaico multiescala de recortes ampliados (2.6) | La mano sale chica en el video y MediaPipe no la encuentra |
| 3 | Corrección de iluminación: gamma automática + CLAHE en el canal L, aplicada a los recortes (2.4) | Poca luz |
| 4 | Verificación con sustracción de fondo (mediana temporal + umbral + apertura morfológica) y tamaño de mano plausible (3.5, 4.3) | Falsos positivos de los recortes |
| 5 | Filtro de Kalman de velocidad constante + suavizador RTS, ponderado por origen (r = 9 en cuadro completo, r = 400 en recortes); rellena huecos de hasta 10 cuadros (6.1) | Temblor y cuadros perdidos |
| 6 | Agarre/suelta con posición y velocidad de la palma (5.1). Modo `caja`: k-medias (k = 2) sobre los cuadros lentos para encontrar la zona de recoger y la de dejar + máquina de estados. Modo `levantar`: el agarre es el arranque del levantamiento después de la pausa junto al objeto | Saber cuándo cerrar y abrir la pinza |

## Resultados en los videos propios
La detección se mide sobre los **cuadros con mano visible**, anotados a mano en `anotaciones/<video>_visible.csv` (tramos `inicio,fin`). Así deja de ser una cota inferior y se pueden contar los falsos positivos (FP: cuadros sin mano en que se reporta una mano).

| Video | Detección MP | Detección nuestro | FP nuestro | Temblor MP | Temblor nuestro | F1 sencillo | F1 nuestro |
|---|---|---|---|---|---|---|---|
| 1. Buena luz | 50.4 % | **80.3 %** | 0.0 % | 4.15 | **0.83** | 0.0 % | **60.0 %** |
| 2. Poca luz | 18.3 % | **46.7 %** | 1.2 % | 9.22 | **1.40** | 0.0 % | **44.4 %** |
| 3. Mov. rápido | 56.2 % | **72.8 %** | 0.5 % | 11.59 | **4.47** | 0.0 % | **33.3 %** |
| **Promedio** | 41.6 % | **66.6 %** | 0.6 % | 8.32 | **2.23** | 0.0 % | **45.9 %** |

Temblor en px/cuadro²; F1 de eventos a ±5 cuadros. MediaPipe sin cambios no tiene falsos positivos (0.0 %).

### Ablación (promedio de los 3 videos)
| Configuración | Detección | FP | Temblor | F1 |
|---|---|---|---|---|
| MediaPipe sin cambios (+ detector sencillo) | 41.6 % | 0.0 % | 8.32 | 0.0 % |
| **Sistema completo** | **66.6 %** | **0.6 %** | **2.23** | **45.9 %** |
| sin recorte y ampliación | 41.6 % | 0.0 % | 2.22 | 18.5 % |
| sin iluminación (gamma + CLAHE) | 67.9 % | 1.2 % | 2.30 | 35.3 % |
| sin verificación (fondo + tamaño) | 79.0 % | 5.0 % | 2.39 | 41.1 % |
| sin Kalman + RTS | 66.6 % | 0.6 % | 22.67 | 30.0 % |
| k-medias con todos los cuadros | 66.6 % | 0.6 % | 2.23 | 20.0 % |
| adelanto fijo de 6 cuadros | 66.6 % | 0.6 % | 2.23 | 31.1 % |
| ambos (primera versión) | 66.6 % | 0.6 % | 2.23 | 20.0 % |

Las dos últimas filas miden por separado los dos cambios del detector de eventos: usar solo los cuadros lentos vale 25.9 puntos de F1 y el adelanto que depende de la visita, 14.8 más. El detalle por video está en `resultados/ablacion.csv` y en el reporte.

## Evaluación en DexYCB (la medición del ranking)
Todo en un solo comando (descarga, descomprime, evalúa, actualiza el reporte y empaqueta los resultados):
```bash
pip install -r requirements.txt
python dexycb_todo_en_uno.py --carpeta D:/dexycb
```
- Descarga de Google Drive `calibration.tar.gz` y `20200709-subject-01.tar.gz` (12 GB). Si Drive limita la descarga, bájalos con el navegador desde https://dex-ycb.github.io, ponlos en `D:/dexycb` y vuelve a correr el comando: se salta lo que ya existe.
- Necesita unos 30 GB libres; con `--borrar-tar` borra el `.tar.gz` después de descomprimir.
- Al final deja `resultados_para_entregar.zip` (pocos KB) con `resultados_dexycb/resumen.csv`, `por_video.csv`, `parametros.json` y `modelos/parametros_levantar.json`.

Si ya tienes DexYCB descomprimido (`D:/dexycb/20200709-subject-01/` y `D:/dexycb/calibration/`), solo la evaluación:
```bash
python evaluar_dexycb.py --dexycb D:/dexycb --salida resultados_dexycb --ajustar
```
Para una prueba corta: `--max-secuencias 5 --camaras 0,1`.

Para cada carpeta de cámara corre exactamente lo mismo que `python correr.py --entrada <carpeta> --salida ...` (las salidas quedan en `resultados_dexycb/salidas/<secuencia>/<serie>/`) y compara contra las etiquetas del toolkit oficial:
- **Detección**: cuadros con mano visible (etiqueta válida y al menos 11 de los 21 puntos dentro de la imagen) en que hay puntos.
- **PCK@10 px**: puntos a 10 px o menos de `joint_2d`; un cuadro con mano visible sin detección cuenta como 21 puntos fallados (también se reporta el PCK solo en cuadros detectados).
- **Temblor**: aceleración media de los 21 puntos.
- **F1 de agarre**: el agarre real es el primer cuadro en que el objeto tomado (`ycb_grasp_ind`) se aleja más de 5 mm de su pose inicial (`pose_y`); acierto si hay un `agarrar` a ±5 cuadros.
- **Detector sencillo**: marca el agarre cuando la mano de MediaPipe sin cambios se detiene a menos de 1.5 palmas del centro del objeto.

`--ajustar` fija los 3 parámetros del modo `levantar` con subject-01 (el sujeto de desarrollo; el ranking usa otras personas) y los guarda en `modelos/parametros_levantar.json`, que `correr.py` lee. **Sube ese archivo al repositorio** junto con `resultados_dexycb/resumen.csv` y `por_video.csv`.

La tabla queda en `resultados_dexycb/resumen.csv`. Para pasarla al reporte: `python reporte/figuras.py` y compilar `reporte/reporte.tex` (o subir la carpeta `reporte/` a Overleaf).

### Resultados en DexYCB (subject-01, 100 secuencias × 8 cámaras = 800 videos)
| Configuración | Detección | PCK@10 px | PCK@10 (solo detectados) | Temblor | F1 agarre |
|---|---|---|---|---|---|
| MediaPipe sin cambios (+ detector sencillo) | 90.0 % | 62.0 % | 68.9 % | 2.87 | 28.1 % |
| **Sistema completo** | **93.6 %** | **63.3 %** | 67.7 % | **0.92** | **82.6 %** |
| sin recorte y ampliación | 90.0 % | 62.3 % | 69.2 % | 0.90 | 81.7 % |
| sin Kalman + RTS | 93.6 % | 63.1 % | 67.4 % | 3.61 | 74.3 % |
| sin verificación (fondo + tamaño) | 95.4 % | 63.4 % | 66.4 % | 1.01 | 77.5 % |
| MediaPipe sin cambios + nuestro detector de agarre | 90.0 % | 62.0 % | 68.9 % | 2.87 | 81.7 % |

Tabla completa (precisión, recall y detecciones en cuadros sin mano visible) en `resultados_dexycb/resumen.csv`. Los parámetros del detector de agarre (`modelos/parametros_levantar.json`: `frac=0.0`, `retraso=2`, `min_pico=0.3`) se ajustaron con subject-01, así que su F1 en este sujeto es optimista; el ranking usa otras personas.

## Reproducir la evaluación y la ablación de los videos propios
```bash
python evaluar.py --videos videos --anotaciones anotaciones --salida resultados
```
Reporta detección sobre cuadros con mano visible, falsos positivos, detección sobre todos los cuadros, temblor y F1 de eventos de cada video, para MediaPipe sin cambios y para el sistema con cada etapa apagada. La tabla queda en `resultados/ablacion.csv`. La primera vez tarda unos 10 min por video porque corre MediaPipe tres veces; después usa `resultados/cache_*.npz`.

Figuras y tablas del reporte: `python reporte/figuras.py`, luego `pdflatex reporte.tex` dos veces dentro de `reporte/`.

## Reproducir el video lado a lado
```bash
python correr.py --entrada videos/1_BuenaLuz.mp4 --salida salidas_base/1_BuenaLuz --base
python correr.py --entrada videos/1_BuenaLuz.mp4 --salida salidas/1_BuenaLuz
python lado_a_lado.py --video videos/1_BuenaLuz.mp4 --base salidas_base/1_BuenaLuz \
       --sistema salidas/1_BuenaLuz --salida 1_BuenaLuz_lado_a_lado.mp4
```
`lado_a_lado.mp4` une los tres videos, en orden: buena luz, poca luz y movimiento rápido. Izquierda (rojo): MediaPipe solo con el detector sencillo. Derecha (verde): nuestro sistema.

## Contenido del repositorio y del .zip
- **Código**: `correr.py`, `evaluar.py`, `evaluar_dexycb.py`, `dexycb_todo_en_uno.py`, `lado_a_lado.py`, `requirements.txt`, `LEEME.md` / `README.md`
- `modelos/hand_landmarker.task`: el modelo de MediaPipe (y `parametros_levantar.json` después de `--ajustar`)
- `videos/`: los 3 videos propios (1. buena luz, 2. poca luz, 3. movimiento rápido)
- `anotaciones/`: por video, los 10 eventos anotados a mano (`<video>.csv`: `cuadro,evento`) y los cuadros con mano visible (`<video>_visible.csv`: `inicio,fin`)
- `salidas/`: `puntos.csv` y `eventos.csv` de nuestro sistema para cada video
- `salidas_base/`: lo mismo con MediaPipe sin cambios + detector sencillo (`--base`)
- `resultados/ablacion.csv`: la tabla de ablación por video y el promedio
- `resultados_dexycb/`: la evaluación en DexYCB (después de correr `evaluar_dexycb.py`)
- `lado_a_lado.mp4`: MediaPipe solo (izquierda) contra nuestro sistema (derecha)
- `Reporte_IEEE.pdf`: el reporte técnico; `reporte/`: su fuente LaTeX, figuras y tablas
- `Presentacion.pdf`: la presentación
