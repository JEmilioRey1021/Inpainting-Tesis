"""
demo_danos_pequenos.py — Las dos rutas con daños realistas
==========================================================

Cómo se corre
-------------
    python -m experimentos.demo_danos_pequenos      # menos de un minuto

Qué hace
--------
Sobre el camarógrafo a resolución completa (512 × 512) pone cinco manchas
pequeñas y tres rayones cortos, que es el tipo de daño en el que el
inpainting por EDP tiene sentido, y compara:
    - el armónico por las dos rutas,
    - la variación total directa y la estándar del disco,
    - Perona–Malik directo.

Dónde está en la tesis
----------------------
Figura VII.2 (sección VII.C). El rayón de arriba a la izquierda se amplía en
la Figura VII.4, que hace medir_p2.py.

Qué produce
-----------
    resultados/demo_danos_pequenos.png
"""


from __future__ import annotations

import os
import numpy as np
from skimage import data, draw
from skimage.morphology import disk, dilation

from inpainting import (RutaConforme, SolverArmonico, perona_malik,
                        variacion_total_estacionaria)
from experimentos.comunes import SALIDA, psnr



def mascara(forma):
    """Cinco manchas elípticas (radio 4 a 8 px) y tres rayones de unos 4 px."""
    M = np.zeros(forma, bool)
    # manchas pequeñas, de radio 4 a 8 píxeles
    for (f, c, r) in [(120, 250, 7), (200, 330, 5), (290, 220, 8), (150, 380, 4),
                      (330, 300, 6)]:
        rr, cc = draw.ellipse(f, c, r, r * 1.3, shape=forma, rotation=0.6)
        M[rr, cc] = True
    # rayones cortos de unos 4 píxeles de ancho
    T = np.zeros(forma, bool)
    for (f0, c0, f1, c1) in [(90, 160, 120, 190), (250, 380, 265, 410),
                             (360, 150, 345, 185)]:
        rr, cc = draw.line(f0, c0, f1, c1)
        T[rr, cc] = True
    return M | dilation(T, disk(2))


if __name__ == "__main__":
    ref = data.camera().astype(float) / 255
    D = mascara(ref.shape)
    dato = np.where(D, 0.0, ref)

    rc = RutaConforme(D, verbose=True)
    res = {
        "Armónico, ruta directa": SolverArmonico(D).resolver(dato).u,
        "Armónico, ruta conforme": rc.resolver(dato).u,
        "TV, ruta directa": variacion_total_estacionaria(dato, D, eps=1e-2,
                                                         tol=1e-5).u,
        "TV estándar en el disco": rc.resolver_disco(dato, "tv", N_disco=120,
                                                     eps=1e-2, tol=1e-5).u,
        "Perona–Malik, ruta directa": perona_malik(dato, D, K=0.05, T=100, dt=2).u,
    }
    print(f"\nPíxeles dañados: {D.sum()}, componentes con mapeo: "
          f"{len(rc.componentes)}, sin mapeo: {len(rc.respaldo)}")
    for k, u in res.items():
        print(f"   {k:28s} PSNR en la máscara = {psnr(u, ref, D):6.2f} dB")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    vista = np.s_[70:380, 140:430]
    fig, ax = plt.subplots(2, 4, figsize=(15, 8.3))
    paneles = [("Original", ref), ("Dato dañado", np.where(D, 1.0, ref))] + \
              list(res.items())
    for a, (t, im) in zip(ax.ravel(), paneles):
        a.imshow(im[vista], cmap="gray", vmin=0, vmax=1)
        titulo = t if t in ("Original", "Dato dañado") else \
            f"{t}\n{psnr(im, ref, D):.1f} dB"
        a.set_title(titulo, fontsize=10); a.axis("off")
    # último panel: diferencia entre las dos rutas en el armónico
    dif = np.abs(res["Armónico, ruta directa"] - res["Armónico, ruta conforme"])
    dif = np.where(D, dif, np.nan)
    h = ax[1, 3].imshow(dif[vista], cmap="magma", vmin=0, vmax=0.05)
    ax[1, 3].set_title("|directa − conforme|, armónico", fontsize=10)
    ax[1, 3].axis("off"); fig.colorbar(h, ax=ax[1, 3], fraction=0.046)
    fig.tight_layout()
    fig.savefig(os.path.join(SALIDA, "demo_danos_pequenos.png"), dpi=130)
