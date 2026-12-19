"""
banco.py — El banco de pruebas: 5 imágenes × 9 máscaras
========================================================

Cómo se corre
-------------
    python -m experimentos.banco                 # unos 8 a 10 minutos
    SOLO_FIGURA=1 python -m experimentos.banco   # solo rehace resumen y figura

Qué hace
--------
Es el experimento principal del capítulo VII. Para cada una de las cinco
imágenes (camarógrafo, astronauta, café, Luna, gato) y cada máscara:

    manchas   seis elipses pequeñas en posiciones al azar
    rayas     una raya de 4 px de ancho y razón de aspecto L = 2, 4, ..., 14
    texto     la frase "Tesis UVG" encima (letras delgadas, algunas con huecos)

mide
    - modelo armónico: PSNR de la ruta directa, PSNR de la conforme y su
      diferencia media (predicción P1);
    - variación total: PSNR de la ruta directa y del modelo estándar del
      disco (con el campo ρ, en los mismos píxeles), y su diferencia media
      (predicción P2);
    - el tiempo de la etapa por máscara y de la etapa por dato de cada ruta
      (predicción P3);
    - cuántas componentes tuvieron mapeo y cuántas se resolvieron por la
      ruta directa (por tener huecos o porque el mapeo no convergió).

Dónde está en la tesis
----------------------
Diseño: subsección VI.E.1 y Figura VI.3. Resultados: Cuadro VII.6, Figuras
VII.3 y VII.5, y anexo C.

Qué produce
-----------
    resultados/banco.csv           una fila por caso (45 filas)
    resultados/banco_resumen.txt   promedios por familia (lo que se imprime)
    resultados/banco_rayas.png     figura rápida de las rayas contra L

La corrida exacta de la tesis está guardada en datos_tesis/.
"""

from __future__ import annotations

import csv
import os
import time
import numpy as np
from skimage import color, data, draw, transform

from inpainting import RutaConforme, SolverArmonico, variacion_total_estacionaria
from experimentos.comunes import SALIDA, psnr

N = 256                                 # lado de las imágenes, en píxeles
LS = [2, 4, 6, 8, 10, 12, 14]           # razones de aspecto de las rayas


# ======================================================================
#  Las imágenes y las máscaras
# ======================================================================
def imagenes():
    """Las cinco imágenes de ejemplo de scikit-image, en gris y de N × N."""
    gris = lambda im: color.rgb2gray(im) if im.ndim == 3 else im / 255.0
    crudas = {"camarógrafo": data.camera(), "astronauta": data.astronaut(),
              "café": data.coffee(), "luna": data.moon(), "gato": data.chelsea()}
    out = {}
    for k, im in crudas.items():
        g = gris(im).astype(float)
        out[k] = transform.resize(g, (N, N), anti_aliasing=True)
    return out


def manchas(semilla):
    """Seis elipses de radio 4 a 8 px, con posición y orientación al azar."""
    rng = np.random.default_rng(semilla)
    D = np.zeros((N, N), bool)
    for _ in range(6):
        f, c = rng.uniform(30, N - 30, 2)
        r = rng.uniform(4, 8)
        rr, cc = draw.ellipse(f, c, r, 1.3 * r, shape=D.shape,
                              rotation=rng.uniform(0, np.pi))
        D[rr, cc] = True
    return D


def raya(L, semilla, ancho=4):
    """Una raya de `ancho` px y largo L·ancho, con centro y ángulo al azar.

    Con la misma semilla, solo cambia el largo: así la serie de rayas de una
    imagen aísla el efecto de la razón de aspecto.
    """
    rng = np.random.default_rng(semilla)
    largo = L * ancho
    ang = rng.uniform(0, np.pi)
    c0 = np.array([N / 2, N / 2]) + rng.uniform(-40, 40, 2)
    y, x = np.mgrid[0:N, 0:N].astype(float)
    # coordenadas (u, v) a lo largo y a lo ancho de la raya
    u = (x - c0[1]) * np.cos(ang) + (y - c0[0]) * np.sin(ang)
    v = -(x - c0[1]) * np.sin(ang) + (y - c0[0]) * np.cos(ang)
    return (np.abs(u) < largo / 2) & (np.abs(v) < ancho / 2)


def texto(palabra="Tesis UVG"):
    """Máscara con una palabra escrita encima.

    Se dibuja con matplotlib y se lee el resultado como imagen. OJO: el número
    exacto de píxeles depende de la fuente instalada en cada computadora.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(N / 100, N / 100), dpi=100)
    fig.text(0.08, 0.45, palabra, fontsize=30, color="k", family="DejaVu Sans")
    fig.canvas.draw()
    im = np.asarray(fig.canvas.buffer_rgba())[..., 0]
    plt.close(fig)
    return im[:N, :N] < 128


# ======================================================================
#  Un caso del banco
# ======================================================================
def caso(img_nombre, ref, familia, param, D):
    """Corre las dos rutas en una imagen con una máscara y devuelve una fila."""
    dato = np.where(D, 0.0, ref)
    # etapas por máscara
    t0 = time.perf_counter(); sd = SolverArmonico(D); t_fact = time.perf_counter() - t0
    rc = RutaConforme(D)
    # etapas por dato (armónico)
    ud = sd.resolver(dato); uc = rc.resolver(dato)
    # variación total: directa y modelo del disco visto en D (con ρ)
    tv_d = variacion_total_estacionaria(dato, D, eps=1e-2, tol=1e-5).u
    tv_r = variacion_total_estacionaria(dato, D, eps=1e-2, tol=1e-5,
                                        rho=rc.campo_rho()).u
    sep = min([c.mapa.separacion_min for c in rc.componentes], default=np.nan)
    return dict(
        imagen=img_nombre, familia=familia, parametro=param, pixeles=int(D.sum()),
        comp_mapeo=len(rc.componentes), comp_directa=len(rc.respaldo),
        psnr_arm_dir=psnr(ud.u, ref, D), psnr_arm_conf=psnr(uc.u, ref, D),
        dif_arm=float(np.abs(ud.u - uc.u)[D].mean()),
        psnr_tv_dir=psnr(tv_d, ref, D), psnr_tv_disco=psnr(tv_r, ref, D),
        dif_tv=float(np.abs(tv_d - tv_r)[D].mean()),
        t_factorizacion=t_fact, t_mapeo=rc.tiempo_mapeo,
        t_dato_dir=ud.tiempo, t_dato_conf=uc.tiempo, sep_min=sep)


def leer_csv(ruta=None):
    """Lee un banco.csv (por defecto, el de resultados/) y convierte los números.

    Acepta también archivos escritos en Windows con la codificación cp1252,
    como los de versiones anteriores de este programa.
    """
    ruta = ruta or os.path.join(SALIDA, "banco.csv")
    try:
        with open(ruta, encoding="utf-8") as f:
            filas = list(csv.DictReader(f))
    except UnicodeDecodeError:
        with open(ruta, encoding="cp1252") as f:
            filas = list(csv.DictReader(f))
    for r in filas:
        for k, v in r.items():
            if k in ("imagen", "familia"):
                continue
            try:
                r[k] = int(v) if v.isdigit() else float(v)
            except ValueError:
                pass
    return filas


def correr():
    """Corre los 45 casos y guarda resultados/banco.csv."""
    filas = []
    for i, (nom, ref) in enumerate(imagenes().items()):
        print(f"{nom}...", flush=True)
        filas.append(caso(nom, ref, "manchas", "", manchas(i)))
        for L in LS:
            filas.append(caso(nom, ref, "rayas", L, raya(L, 100 + i)))
        filas.append(caso(nom, ref, "texto", "", texto()))
    with open(os.path.join(SALIDA, "banco.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(filas[0].keys()))
        w.writeheader(); w.writerows(filas)
    return filas


# ======================================================================
#  Resumen y figura rápida
# ======================================================================
def resumen_y_figura(filas):
    """Imprime y guarda los promedios por familia, y dibuja las rayas contra L."""
    lineas = []
    def p(s=""):
        print(s); lineas.append(s)

    p("Promedios sobre las 5 imágenes")
    p(f"{'familia':10s} {'param':>5} | {'arm dir':>7} {'arm conf':>8} {'dif arm':>8} |"
      f" {'TV dir':>6} {'TV disco':>8} {'dif TV':>7} | {'mapeo':>6} {'fact':>7} |"
      f" {'dato conf/dir':>13} | {'comp. sin mapeo':>15}")
    claves = [("manchas", "")] + [("rayas", L) for L in LS] + [("texto", "")]
    for fam, par in claves:
        g = [r for r in filas if r["familia"] == fam and r["parametro"] == par]
        m = lambda k: np.mean([r[k] for r in g])
        sin = sum(r["comp_directa"] for r in g); tot = sin + sum(r["comp_mapeo"] for r in g)
        p(f"{fam:10s} {str(par):>5} | {m('psnr_arm_dir'):7.2f} {m('psnr_arm_conf'):8.2f}"
          f" {m('dif_arm'):8.4f} | {m('psnr_tv_dir'):6.2f} {m('psnr_tv_disco'):8.2f}"
          f" {m('dif_tv'):7.4f} | {m('t_mapeo'):5.1f}s {1e3 * m('t_factorizacion'):5.1f}ms |"
          f" {m('t_dato_conf') / m('t_dato_dir'):13.1f} | {sin:>6d} de {tot:<6d}")
    with open(os.path.join(SALIDA, "banco_resumen.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lineas) + "\n")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
    for nom in imagenes():
        g = [r for r in filas if r["imagen"] == nom and r["familia"] == "rayas"]
        ax[0].semilogy(LS, [r["sep_min"] for r in g], "o-", label=nom)
        ax[1].plot(LS, [r["psnr_arm_dir"] - r["psnr_arm_conf"] if r["comp_mapeo"]
                        else np.nan for r in g], "o-")
        ax[2].plot(LS, [r["dif_tv"] for r in g], "o-")
    # El polígono rodea la raya dilatada, de ancho 4 + 2 y largo 4L + 2, así
    # que su razón de aspecto efectiva es (4L + 2)/6.
    Lef = (4 * np.array(LS) + 2) / 6
    ax[0].semilogy(LS, 8 * np.exp(-np.pi * Lef / 2), "k--",
                   label="8 exp(-pi L_ef/2), L_ef=(4L+2)/6")
    ax[0].set_title("Separación mínima de prevértices"); ax[0].legend(fontsize=7)
    ax[1].set_title("PSNR directa − PSNR conforme (armónico, dB)")
    ax[2].set_title("Diferencia media TV directa − TV del disco")
    for a in ax:
        a.set_xlabel("razón de aspecto L de la raya"); a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(SALIDA, "banco_rayas.png"), dpi=130)


if __name__ == "__main__":
    filas = leer_csv() if os.environ.get("SOLO_FIGURA") else correr()
    resumen_y_figura(filas)
