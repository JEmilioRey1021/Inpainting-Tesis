"""
inpainting — Inpainting por EDP: ruta directa y ruta conforme
=============================================================

Biblioteca de la tesis de José Emilio Reyes Paniagua (UVG), "Inpainting de
imágenes mediante ecuaciones diferenciales parciales: resolución directa
frente a transplante conforme".

Los cuatro módulos, de lo más básico a lo más complejo:

    discretizacion  la malla de píxeles y el operador div(b ∇u)
    directa         la ruta directa: armónico, calor, Perona–Malik, TV
    sc              el mapeo de Schwarz–Christoffel del disco a un polígono
    conforme        la ruta conforme completa

Uso mínimo:

    from inpainting import SolverArmonico, RutaConforme
    u_directa  = SolverArmonico(mascara).resolver(imagen).u
    u_conforme = RutaConforme(mascara).resolver(imagen).u

La guía paso a paso está en docs/GUIA_DEL_CODIGO.md.
"""

from .discretizacion import Malla
from .directa import (
    Resultado,
    SolverArmonico,
    armonico,
    calor,
    perona_malik,
    variacion_total,
    variacion_total_estacionaria,
)
from .sc import MapeoSC
from .conforme import RutaConforme
