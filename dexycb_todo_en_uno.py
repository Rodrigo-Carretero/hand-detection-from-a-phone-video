"""
DexYCB de principio a fin con un solo comando:

    python dexycb_todo_en_uno.py --carpeta D:/dexycb

1. Descarga calibration.tar.gz y 20200709-subject-01.tar.gz (12 GB) de Google Drive
   (si ya los bajaste con el navegador, ponlos en --carpeta y se saltan).
2. Los descomprime ahi mismo.
3. Corre evaluar_dexycb.py --ajustar sobre subject-01 (todos los nucleos).
4. Regenera las tablas del reporte (reporte/tablas) y, si hay pdflatex, el PDF.
5. Deja todo lo que hay que subir en resultados_para_entregar.zip.

Necesita ~30 GB libres (12 GB del .tar.gz + lo descomprimido). Con --borrar-tar se
borra el .tar.gz al terminar de descomprimir.
"""
import argparse
import os
import shutil
import subprocess
import sys
import tarfile
import zipfile

AQUI = os.path.dirname(os.path.abspath(__file__))
ARCHIVOS = {
    "calibration.tar.gz": ("1UAwVKT4Rgb1fLcFoa1o71_-0NtSvvLAQ", "calibration"),
    "20200709-subject-01.tar.gz": ("1Ehh92wDE3CWAiKG7E9E73HjN2Xk2XfEk", "20200709-subject-01"),
}


def paso(msg):
    print(f"\n=== {msg}", flush=True)


def descargar(carpeta):
    faltan = [n for n, (_, d) in ARCHIVOS.items()
              if not os.path.isdir(os.path.join(carpeta, d)) and not os.path.exists(os.path.join(carpeta, n))]
    if not faltan:
        print("Ya estan descargados.")
        return
    try:
        import gdown  # noqa: F401
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "gdown"])
    import gdown
    for n in faltan:
        fid = ARCHIVOS[n][0]
        destino = os.path.join(carpeta, n)
        print(f"Descargando {n} ...")
        ok = gdown.download(id=fid, output=destino, quiet=False, resume=True)
        if not ok or not os.path.exists(destino):
            sys.exit(f"\nNo se pudo descargar {n} (Google Drive a veces limita las descargas).\n"
                     f"Bajalo con el navegador desde https://drive.google.com/file/d/{fid}\n"
                     f"(o desde https://dex-ycb.github.io), guardalo en {carpeta} y vuelve a correr este comando.")


def descomprimir(carpeta, borrar):
    for n, (_, d) in ARCHIVOS.items():
        if os.path.isdir(os.path.join(carpeta, d)):
            print(f"{d}/ ya existe.")
            continue
        ruta = os.path.join(carpeta, n)
        print(f"Descomprimiendo {n} (puede tardar) ...", flush=True)
        with tarfile.open(ruta) as t:
            t.extractall(carpeta)
        if borrar:
            os.remove(ruta)
    for d in (v[1] for v in ARCHIVOS.values()):
        if not os.path.isdir(os.path.join(carpeta, d)):
            sys.exit(f"No encontre {os.path.join(carpeta, d)} despues de descomprimir.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--carpeta", required=True, help="donde guardar/encontrar DexYCB")
    ap.add_argument("--procesos", type=int, default=os.cpu_count() or 2)
    ap.add_argument("--borrar-tar", action="store_true")
    ap.add_argument("--sin-luz", action="store_true", help="agrega la fila 'sin iluminacion' (duplica el tiempo)")
    a = ap.parse_args()
    os.makedirs(a.carpeta, exist_ok=True)

    paso("1/5 Descarga"); descargar(a.carpeta)
    paso("2/5 Descompresion"); descomprimir(a.carpeta, a.borrar_tar)

    paso("3/5 Evaluacion en DexYCB (correr.py en cada carpeta de camara)")
    cmd = [sys.executable, os.path.join(AQUI, "evaluar_dexycb.py"), "--dexycb", a.carpeta,
           "--salida", os.path.join(AQUI, "resultados_dexycb"), "--procesos", str(a.procesos), "--ajustar"]
    if a.sin_luz:
        cmd.append("--sin-luz")
    subprocess.check_call(cmd, cwd=AQUI)

    paso("4/5 Tablas y figuras del reporte")
    subprocess.check_call([sys.executable, os.path.join(AQUI, "reporte", "figuras.py")], cwd=AQUI)
    if shutil.which("pdflatex"):
        for _ in range(2):
            subprocess.call(["pdflatex", "-interaction=nonstopmode", "reporte.tex"],
                            cwd=os.path.join(AQUI, "reporte"), stdout=subprocess.DEVNULL)
        shutil.copy(os.path.join(AQUI, "reporte", "reporte.pdf"), os.path.join(AQUI, "Reporte_IEEE.pdf"))
        print("Reporte_IEEE.pdf actualizado.")
    else:
        print("No hay pdflatex: el PDF lo regenera Claude con los archivos del paso 5.")

    paso("5/5 Archivos para entregar")
    salida = os.path.join(AQUI, "resultados_para_entregar.zip")
    with zipfile.ZipFile(salida, "w", zipfile.ZIP_DEFLATED) as z:
        for rel in ("resultados_dexycb/resumen.csv", "resultados_dexycb/por_video.csv",
                    "resultados_dexycb/parametros.json", "modelos/parametros_levantar.json"):
            p = os.path.join(AQUI, rel)
            if os.path.exists(p):
                z.write(p, rel)
    print(f"Listo. Sube {salida} (pesa unos KB).")


if __name__ == "__main__":
    main()
