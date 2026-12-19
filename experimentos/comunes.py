"""
comunes.py — Pequeñas herramientas que comparten todos los experimentos
=======================================================================

Antes cada programa tenía su propia copia de estas funciones. Ahora viven
aquí, una sola vez.
"""

from __future__ import annotations

import os
import unicodedata

import numpy as np

# Carpeta raíz del proyecto (la que contiene inpainting/, experimentos/, ...)
RAIZ = os.path.normpath(os.path.join(os.path.dirname(__file__), ".."))

# Donde los programas guardan lo que producen. Se puede borrar sin miedo:
# todo se vuelve a generar corriendo los programas.
SALIDA = os.path.join(RAIZ, "resultados")

# Las corridas exactas cuyos números aparecen en la tesis (ver su LEEME.md).
# Los programas NUNCA escriben aquí.
DATOS_TESIS = os.path.join(RAIZ, "datos_tesis")

os.makedirs(SALIDA, exist_ok=True)


def psnr(u, ref, D):
    """Relación señal a ruido de pico, en decibeles, medida solo en la máscara.

        PSNR = 10 · log10( 1 / MSE ),   MSE = promedio de (u − ref)² en D

    Las intensidades van de 0 a 1, así que el valor máximo es 1. Más alto es
    mejor: cada 6 dB más equivalen, más o menos, a la mitad del error.
    Es la métrica de la subsección VI.E.2.
    """
    return 10 * np.log10(1 / np.mean((u[D] - ref[D]) ** 2))


def nombre_archivo(texto):
    """Convierte un texto en un nombre de archivo sin tildes ni espacios.

    "daños pequeños" -> "danos_pequenos". Así los archivos se ven bien en
    Windows, en GitHub y en cualquier otro lado.
    """
    sin_tildes = unicodedata.normalize("NFKD", texto).encode("ascii", "ignore")
    return sin_tildes.decode().replace(" ", "_").replace("=", "")
