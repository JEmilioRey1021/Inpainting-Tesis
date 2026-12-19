# Datos de la tesis

Esta carpeta guarda las corridas **exactas** cuyos números aparecen en la tesis.
No se sobrescriben al correr los experimentos: los programas escriben en
`resultados/`, y estos archivos quedan como referencia fija.

Todas se hicieron en la computadora de Emilio (noviembre de 2026):
Intel Core i5-1235U, 8 GB de RAM, Windows 11, Python 3.11.9, NumPy 2.1.3,
SciPy 1.15.3.

| Archivo | Lo produce | Se usa en la tesis en |
|---|---|---|
| `banco.csv` | `python -m experimentos.banco` | Cuadro VII.6 (promedios), anexo C (por imagen), Figuras VII.3 y VII.5 |
| `banco_resumen.txt` | el mismo programa | los promedios del Cuadro VII.6 y el párrafo de costos de la sección VII.E |
| `costo_escala_emilio.csv` | `python -m experimentos.costo_escala` | Cuadros VII.8 y VII.9, Figura VII.6 |

## Por qué guardar estas corridas aparte

- Los **tiempos** cambian de una corrida a otra y de una computadora a otra.
- La máscara de **texto** se dibuja con la fuente del sistema, así que su número
  de píxeles cambia entre computadoras (1736 en la de Emilio).
- Algunos casos están **al límite** de la convergencia del mapeo (la raya
  `L = 14` del astronauta), y el resultado puede depender de la versión de SciPy.

Los PSNR de las manchas y de las rayas, en cambio, salen iguales en cualquier
computadora.

## Resúmenes de otras corridas

`costo_escala`, mancha a 1024 px: factorización 311.8 ms, dato directa 28.63 ms,
mapeo 34.78 s, dato conforme 304.5 ms. Exponentes: factorización 0.94,
dato directa 0.97, mapeo 0.58, dato conforme 1.06.

`costo_escala`, raya a 1024 px: factorización 32.9 ms, dato directa 6.69 ms,
mapeo 17.52 s, dato conforme 165.8 ms. Exponentes: 0.81, 0.80, 0.79, 0.94.

`comparar_rutas`, mancha: Spearman armónico 0.21, Perona–Malik 0.35, TV 0.39.
La raya `L = 16` se quedó sin mapeo.
