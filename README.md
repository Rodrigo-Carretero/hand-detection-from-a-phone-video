# Proyecto Final – Visión Artificial
**Del video de celular a la demostración para robot**

Equipo: Rafael Corro Campos y Rodrigo Daniel Carretero Santamaría

El sistema mejora el seguimiento de la mano de MediaPipe Hands y detecta cuándo la mano agarra y cuándo suelta un objeto. Corre sin GPU.

## Instalación
```bash
pip install -r requirements.txt
```
El modelo de MediaPipe ya viene incluido en `modelos/hand_landmarker.task`, así que no hay que descargar nada.

## Uso (un solo comando)
```bash
python correr.py --entrada <video o carpeta de imágenes> --salida <carpeta>
```
Ejemplo:
```bash
python correr.py --entrada videos/1_BuenaLuz.mp4 --salida salidas/1_BuenaLuz
```
El programa escribe dos archivos en la carpeta de salida:
- `puntos.csv`: `cuadro,x0,y0,...,x20,y20` en píxeles, con los puntos en el orden de MediaPipe (0 = muñeca … 20 = punta del meñique). La fila va vacía si no hay mano.
- `eventos.csv`: `cuadro,evento`, donde el evento es `agarrar` o `soltar`.

Con una carpeta de imágenes de DexYCB, el programa lee solo `color_*.jpg` e ignora los mapas de profundidad. Tarda unos 2.5 min por cada 30 s de video en una CPU de 2 núcleos.

Banderas para la ablación: `--base` (MediaPipe sin cambios), `--sin-recorte`, `--sin-kalman`, `--sin-verificacion` y `--sin-luz`.

## Etapas del sistema (técnicas del curso)
| Etapa | Técnica (tema) | Qué resuelve |
|---|---|---|
| 1 | MediaPipe Hand Landmarker en modo video | Línea base |
| 2 | Recortar y ampliar la región de la mano: primero alrededor de la última posición conocida y, si no, con un mosaico multiescala de recortes ampliados (2.6) | La mano sale chica en el video y MediaPipe no la encuentra |
| 3 | Corrección de iluminación: gamma automática + CLAHE en el canal L, aplicada a los recortes (2.4) | Poca luz |
| 4 | Verificación con sustracción de fondo (mediana temporal + umbral + apertura morfológica) y tamaño de mano plausible (3.5, 4.3) | Falsos positivos de los recortes |
| 5 | Filtro de Kalman de velocidad constante + suavizador RTS, ponderado por origen (r = 9 en cuadro completo, r = 400 en recortes); rellena huecos de hasta 10 cuadros (6.1) | Temblor y cuadros perdidos |
| 6 | Agarre/suelta: posición y velocidad de la palma, k-medias (k = 2) sobre los cuadros lentos para encontrar la zona de recoger y la de dejar, y una máquina de estados (5.1) | Saber cuándo cerrar y abrir la pinza |

## Resultados en los videos propios
| | Detección | Temblor (px/cuadro²) | F1 eventos (±5 cuadros) |
|---|---|---|---|
| MediaPipe sin cambios / detector sencillo | 25.3 % | 8.32 | 0.0 % |
| **Nuestro sistema** | **43.1 %** | **2.23** | **45.9 %** |

El detalle por video y la tabla de ablación están en `Reporte_IEEE.pdf`.

## Reproducir la evaluación y la ablación
```bash
python evaluar.py --videos videos --anotaciones anotaciones --salida resultados
```
Reporta la tasa de detección, el temblor y el F1 de eventos de cada video, para MediaPipe sin cambios y para el sistema con cada etapa apagada. La tabla queda en `resultados/ablacion.csv`.

## Reproducir el video lado a lado
```bash
python correr.py --entrada videos/1_BuenaLuz.mp4 --salida base/1_BuenaLuz --base
python correr.py --entrada videos/1_BuenaLuz.mp4 --salida salidas/1_BuenaLuz
python lado_a_lado.py --video videos/1_BuenaLuz.mp4 --base base/1_BuenaLuz \
       --sistema salidas/1_BuenaLuz --salida 1_BuenaLuz_lado_a_lado.mp4
```
`lado_a_lado.mp4` une los tres videos, en orden: buena luz, poca luz y movimiento rápido.

## Contenido del .zip
- **Código**: `correr.py`, `evaluar.py`, `lado_a_lado.py`, `requirements.txt`, este `LEEME.md` y `modelos/hand_landmarker.task`
- `Reporte_IEEE.pdf`: el reporte técnico
- `videos/`: los 3 videos propios (1. buena luz, 2. poca luz, 3. movimiento rápido)
- `anotaciones/`: los 10 eventos de cada video, anotados a mano (`cuadro,evento`)
- `salidas/`: `puntos.csv` y `eventos.csv` de cada video
- `lado_a_lado.mp4`: MediaPipe solo (izquierda) contra nuestro sistema (derecha)
- `Presentacion.pdf`: la presentación
