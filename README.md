# Inpainting por EDP: resolución directa frente a transplante conforme

Código de la tesis de licenciatura en Matemática Aplicada de **José Emilio
Reyes Paniagua** (Universidad del Valle de Guatemala), asesorada por Alan
Reyes.

El inpainting consiste en reconstruir una región perdida de una imagen. Este
código lo resuelve de dos maneras y las compara:

- **Ruta directa.** Resuelve la ecuación diferencial directamente en los
  píxeles de la región dañada.
- **Ruta conforme.** Lleva la región al disco unitario con un mapeo conforme de
  Schwarz–Christoffel, resuelve ahí con la fórmula de Poisson y regresa la
  solución a los píxeles.

Se implementan cuatro modelos: armónico, ecuación del calor, Perona–Malik y
variación total.

## Instalación

Hace falta Python 3.10 o posterior.

```
pip install -r requirements.txt
```

Las imágenes de prueba vienen con scikit-image, así que no hay que descargar
nada más.

## Primeros pasos

Todos los programas se corren **desde esta carpeta** con `python -m`:

```
python -m verificacion.verificar_directa       # menos de un minuto
python -m verificacion.verificar_conforme      # unos 3 minutos
```

Si las dos terminan con "Resumen: N de N pruebas OK", el código funciona.

Desde Python:

```python
from inpainting import SolverArmonico, RutaConforme

sd = SolverArmonico(mascara)      # ruta directa, etapa por máscara
rc = RutaConforme(mascara)        # ruta conforme, etapa por máscara (el mapeo)

u_directa  = sd.resolver(imagen).u
u_conforme = rc.resolver(imagen).u
```

La explicación paso a paso de cómo funciona todo, con una tabla que conecta
cada sección de la tesis con su función, está en
**[docs/GUIA_DEL_CODIGO.md](docs/GUIA_DEL_CODIGO.md)**.

## Estructura

```
inpainting/      la biblioteca: discretización, ruta directa, mapeo SC, ruta conforme
verificacion/    pruebas contra resultados exactos
experimentos/    los programas que producen los resultados y las figuras de la tesis
datos_tesis/     las corridas exactas cuyos números aparecen en la tesis
resultados/      lo que producen los programas (se puede borrar y regenerar)
docs/            guía del código y notas de metodología
```

## Reproducir la tesis

| Programa | Produce | Tiempo |
|---|---|---|
| `verificacion.verificar_directa` | Cuadro VII.1, Figura VII.1 | < 1 min |
| `verificacion.verificar_conforme` | Cuadros VII.2 a VII.5 | ~3 min |
| `experimentos.demo_danos_pequenos` | Figura VII.2 | < 1 min |
| `experimentos.medir_p2` | Cuadros VII.5 y VII.7, Figura VII.4 | ~3 min |
| `experimentos.banco` | Cuadro VII.6, anexo C | ~10 min |
| `experimentos.costo_escala` | Cuadros VII.8 y VII.9 | varios min |
| `experimentos.figuras_tesis` | Figuras VII.3, VII.5 y VII.6 | segundos |
| `experimentos.figuras_marco` | Figuras I.1 a VI.3 | ~15 s |
| `experimentos.tabla_anexo` | Cuadros del anexo C | segundos |

Los tiempos y la máscara de texto cambian un poco de una computadora a otra.
Por eso las corridas exactas de la tesis se guardan aparte, en `datos_tesis/`
(ver su `LEEME.md`).
