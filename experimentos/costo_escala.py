"""
costo_escala.py — Cómo crece el costo de cada ruta con la resolución
====================================================================

Cómo se corre
-------------
    python -m experimentos.costo_escala          # varios minutos (la de 1024 px tarda)

Qué hace
--------
Toma la misma escena (el camarógrafo) y la misma máscara geométrica, una
mancha y una raya de razón de aspecto 6, a 128, 256, 512 y 1024 píxeles de
lado. Solo cambia el número de píxeles, no la forma.

Para cada resolución mide
    - la etapa por máscara de cada ruta (factorización contra mapeo),
    - la etapa por dato de cada ruta,
    - el PSNR de las dos rutas en el modelo armónico,
y al final ajusta el exponente p de  tiempo ≈ (píxeles en la máscara)^p.

El número de términos de la serie crece con la resolución, M = 4N, para que
el dato de frontera se resuelva igual de bien en todas.

Dónde está en la tesis
----------------------
Cuadros VII.8 y VII.9, Figura VII.6 y el experimento de resolución de la
sección VII.C. La corrida de la tesis está en datos_tesis/costo_escala_emilio.csv.

Qué produce
-----------
    resultados/costo_escala.csv   los tiempos, con las mismas columnas que el
                                  de datos_tesis/
    (y lo imprime en pantalla)
"""

from __future__ import annotations

import csv
import os
import numpy as np
from skimage import data, transform

from inpainting import RutaConforme, SolverArmonico
from experimentos.comunes import SALIDA, psnr


def escena(N, tipo):
    """El camarógrafo a N × N y una máscara definida en coordenadas relativas.

    Como la máscara se define en fracciones del lado (x, y entre 0 y 1), es
    la misma forma a cualquier resolución.
    """
    ref = transform.resize(data.camera().astype(float) / 255, (N, N),
                           anti_aliasing=True, order=3)
    y, x = np.mgrid[0:N, 0:N].astype(float) / N
    if tipo == "mancha":
        r, th = np.hypot(x - 0.586, y - 0.43), np.arctan2(y - 0.43, x - 0.586)
        D = r < 0.125 * (1 + 0.3 * np.cos(3 * th))
    else:  # raya de razón de aspecto 6
        D = (np.abs(x - 0.5) < 0.12) & (np.abs(y - 0.55) < 0.02)
    return ref, D


if __name__ == "__main__":
    filas_csv = []
    for tipo in ["mancha", "raya"]:
        print(f"\nMáscara: {tipo}")
        print(f"{'N':>5} {'píx D':>7} | {'factoriz.':>9} {'dato dir':>9} |"
              f" {'mapeo':>8} {'dato conf':>9} | {'vértices':>8} {'PSNR dir':>8}"
              f" {'PSNR conf':>9}")
        filas = []
        for N in [128, 256, 512, 1024]:
            ref, D = escena(N, tipo)
            dato = np.where(D, 0.0, ref)
            sd = SolverArmonico(D)                  # etapa por máscara, directa
            rc = RutaConforme(D, M=4 * N)           # etapa por máscara, conforme
            ud, uc = sd.resolver(dato).u, rc.resolver(dato).u
            # etapa por dato: mediana de varias repeticiones, para quitar ruido
            td = np.median([sd.resolver(dato).tiempo for _ in range(5)])
            tc = np.median([rc.resolver(dato).tiempo for _ in range(3)])
            nv = sum(c.mapa.n for c in rc.componentes)
            filas.append((D.sum(), sd.tiempo_factorizacion, td, rc.tiempo_mapeo, tc))
            filas_csv.append(dict(mascara=tipo, N=N, pixeles=int(D.sum()),
                                  factorizacion_ms=round(1e3 * sd.tiempo_factorizacion, 2),
                                  dato_dir_ms=round(1e3 * td, 3),
                                  mapeo_s=round(rc.tiempo_mapeo, 3),
                                  dato_conf_ms=round(1e3 * tc, 2), vertices=nv))
            print(f"{N:5d} {D.sum():7d} | {1e3 * sd.tiempo_factorizacion:7.1f}ms"
                  f" {1e3 * td:7.2f}ms | {rc.tiempo_mapeo:7.2f}s {1e3 * tc:7.1f}ms |"
                  f" {nv:8d} {psnr(ud, ref, D):8.2f} {psnr(uc, ref, D):9.2f}"
                  + ("" if not rc.fallas else "  (sin mapeo)"))
        # exponente p de cada etapa: pendiente de log(tiempo) contra log(píxeles)
        F = np.array(filas)
        p = [np.polyfit(np.log(F[:, 0]), np.log(F[:, j]), 1)[0] for j in (1, 2, 3, 4)]
        print(f"exponentes p (tiempo ~ píxeles^p): factorización {p[0]:.2f}, "
              f"dato directa {p[1]:.2f}, mapeo {p[2]:.2f}, dato conforme {p[3]:.2f}")
    with open(os.path.join(SALIDA, "costo_escala.csv"), "w", newline="",
              encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(filas_csv[0].keys()))
        w.writeheader(); w.writerows(filas_csv)
