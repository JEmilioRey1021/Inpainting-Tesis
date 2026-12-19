"""
figuras_tesis.py — Las figuras del capítulo VII
===============================================

Cómo se corre
-------------
    python -m experimentos.figuras_tesis

Qué hace
--------
Dibuja, a partir de las corridas guardadas en datos_tesis/, las tres figuras
de resultados que dependen del banco y del costo:

    banco_armonico.png   Figura VII.3  aglomeración y pérdida armónica en las rayas
    banco_tv.png         Figura VII.5  variación total en las rayas
    costo_escala.png     Figura VII.6  tiempos de las dos rutas contra la resolución

No vuelve a correr ningún experimento, solo lee los CSV. Para dibujar una
corrida nueva, pase la ruta de su CSV a las funciones (ver el final).
Las figuras de los capítulos I a VI están en figuras_marco.py.
"""

from __future__ import annotations

import csv
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from experimentos.banco import LS, leer_csv
from experimentos.comunes import DATOS_TESIS, SALIDA


def _imagenes_en_orden(filas):
    """Nombres de las imágenes en el orden en que aparecen en el CSV."""
    return list(dict.fromkeys(r["imagen"] for r in filas))


def figura_armonico(filas):
    """(a) separación mínima de prevértices y (b) pérdida de PSNR, contra L."""
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    for nom in _imagenes_en_orden(filas):
        g = {r["parametro"]: r for r in filas if r["imagen"] == nom and r["familia"] == "rayas"}
        ax[0].semilogy(LS, [g[L]["sep_min"] for L in LS], "o-", label=nom)
        # si la raya se quedó sin mapeo no hay pérdida que dibujar
        ax[1].plot(LS, [g[L]["psnr_arm_dir"] - g[L]["psnr_arm_conf"]
                        if g[L]["comp_mapeo"] else np.nan for L in LS], "o-", label=nom)
    # estimación asintótica, con la razón de aspecto efectiva del polígono
    Lef = (4 * np.array(LS) + 2) / 6
    ax[0].semilogy(LS, 8 * np.exp(-np.pi * Lef / 2), "k--",
                   label=r"$8e^{-\pi L_{ef}/2}$, $L_{ef}=(4L+2)/6$")
    ax[0].set_title("(a) Separación mínima entre prevértices")
    ax[1].axhline(0, color="k", lw=0.6)
    ax[1].set_title("(b) PSNR directa − PSNR conforme, armónico (dB)")
    for a in ax:
        a.set_xlabel("Razón de aspecto L de la raya"); a.grid(alpha=0.3)
    ax[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(SALIDA, "banco_armonico.png"), dpi=150)


def figura_tv(filas):
    """(a) pérdida de PSNR y (b) diferencia media de la TV del disco, contra L."""
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    for nom in _imagenes_en_orden(filas):
        g = {r["parametro"]: r for r in filas if r["imagen"] == nom and r["familia"] == "rayas"}
        ok = lambda L: g[L]["comp_mapeo"] > 0
        ax[0].plot(LS, [g[L]["psnr_tv_dir"] - g[L]["psnr_tv_disco"] if ok(L) else np.nan
                        for L in LS], "o-", label=nom)
        ax[1].plot(LS, [g[L]["dif_tv"] if ok(L) else np.nan for L in LS], "o-", label=nom)
    ax[0].axhline(0, color="k", lw=0.6)
    ax[0].set_title("(a) PSNR TV directa − PSNR TV del disco (dB)")
    ax[1].set_title("(b) Diferencia media entre las dos versiones de TV")
    for a in ax:
        a.set_xlabel("Razón de aspecto L de la raya"); a.grid(alpha=0.3)
    ax[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(SALIDA, "banco_tv.png"), dpi=150)


def figura_costo(ruta_csv=None):
    """Tiempos de la corrida de costo_escala en escala log-log."""
    ruta_csv = ruta_csv or os.path.join(DATOS_TESIS, "costo_escala_emilio.csv")
    filas = list(csv.DictReader(open(ruta_csv, encoding="utf-8")))
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for a, (masc, titulo) in zip(ax, [("mancha", "(a) Mancha"), ("raya", "(b) Raya")]):
        g = [r for r in filas if r["mascara"] == masc]
        n = np.array([float(r["pixeles"]) for r in g])
        # línea continua = etapa por máscara; discontinua = etapa por dato
        serie = [("Factorización", [float(r["factorizacion_ms"]) / 1e3 for r in g], "C0", "-"),
                 ("Mapeo", [float(r["mapeo_s"]) for r in g], "C3", "-"),
                 ("Por dato, directa", [float(r["dato_dir_ms"]) / 1e3 for r in g], "C0", "--"),
                 ("Por dato, conforme", [float(r["dato_conf_ms"]) / 1e3 for r in g], "C3", "--")]
        for nombre, t, col, est in serie:
            a.loglog(n, t, est, color=col, marker="o", label=nombre)
        a.set_xlabel("Píxeles en la máscara"); a.set_ylabel("Tiempo (s)")
        a.set_title(titulo); a.grid(alpha=0.3, which="both")
    ax[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(SALIDA, "costo_escala.png"), dpi=150)


if __name__ == "__main__":
    # Para dibujar una corrida nueva:  leer_csv(os.path.join(SALIDA, "banco.csv"))
    filas = leer_csv(os.path.join(DATOS_TESIS, "banco.csv"))
    figura_armonico(filas)
    figura_tv(filas)
    figura_costo()
    print("Figuras guardadas en resultados/")
