# Guía del código

Esta guía explica, en lenguaje sencillo, qué hace cada parte del código y cómo
se conecta con la tesis. Está pensada para leerse de arriba abajo, con el
código abierto al lado.

## 1. El mapa

```
inpainting/            La biblioteca. Todo el cálculo vive aquí.
  discretizacion.py      La malla de píxeles y el operador div(b ∇u)
  directa.py             La ruta directa (los cuatro modelos)
  sc.py                  El mapeo de Schwarz–Christoffel
  conforme.py            La ruta conforme completa

verificacion/          Pruebas que comparan el código con la teoría
  verificar_directa.py   7 pruebas de la ruta directa
  verificar_conforme.py  6 pruebas de la ruta conforme

experimentos/          Los programas que producen los resultados de la tesis
  comunes.py             psnr() y las carpetas, compartidos por todos
  banco.py               El banco de pruebas (5 imágenes × 9 máscaras)
  costo_escala.py        Tiempos contra resolución
  medir_p2.py            La predicción P2 (modelos no invariantes)
  demo_danos_pequenos.py Las dos rutas con daños realistas
  figuras_marco.py       Las figuras de los capítulos I a VI
  figuras_tesis.py       Las figuras del capítulo VII
  tabla_anexo.py         Los cuadros del anexo C
  demo_directa.py        Primeras pruebas (no producen resultados de la tesis)
  comparar_rutas.py      Primeras pruebas (no producen resultados de la tesis)

datos_tesis/           Las corridas exactas cuyos números están en la tesis
resultados/            Lo que producen los programas (se puede borrar)
docs/                  Esta guía y las notas de metodología
```

La regla para orientarse: **`inpainting/` calcula, `verificacion/` comprueba,
`experimentos/` mide y dibuja.** Los programas de `experimentos/` nunca hacen
matemáticas por su cuenta, solo llaman a la biblioteca.

## 2. Cómo se representa todo

- Una **imagen** es un arreglo de NumPy de forma `(filas, columnas)`, con
  intensidades entre 0 y 1.
- Una **máscara** es un arreglo booleano de la misma forma. `True` es un píxel
  dañado (una incógnita) y `False` un píxel conocido (un dato).
- Los **puntos del plano** se guardan como números complejos, `z = x + 1j*y`,
  con `x` = columna e `y` = fila. Así las fórmulas de variable compleja se
  escriben igual que en la tesis.
- Todos los métodos devuelven un **`Resultado`**, que tiene la imagen
  reconstruida en `.u`, el tiempo en `.tiempo` y el número de iteraciones.

## 3. El recorrido de la ruta directa

Cuando se escribe

```python
u = SolverArmonico(mascara).resolver(imagen).u
```

pasa lo siguiente.

1. **`Malla(mascara)`** (`discretizacion.py`) numera los píxeles de la máscara
   de 0 a n−1. Esos son las incógnitas.
2. **`Malla.ensamblar`** arma el sistema `A x = rhs` del laplaciano de cinco
   puntos (ecuación VI.2, Figura VI.1). Cada píxel de la máscara da una
   ecuación: su valor es el promedio de sus cuatro vecinos. Los vecinos que son
   datos pasan al lado derecho.
3. **`splu`** factoriza `A` una sola vez (etapa por máscara).
4. **`resolver`** arma el lado derecho con los valores de la imagen y resuelve
   con la factorización (etapa por dato).

Los modelos no lineales (`perona_malik`, `variacion_total_estacionaria`) hacen
lo mismo, pero en cada paso recalculan las **conductancias** `b` de las aristas
con la solución actual (`conductancia_pm`, `conductancia_tv`) y vuelven a
resolver. Por eso todos los modelos comparten `Malla.ensamblar`: solo cambia `b`.

## 4. El recorrido de la ruta conforme

Cuando se escribe

```python
rc = RutaConforme(mascara)
u = rc.resolver(imagen).u
```

pasa lo siguiente.

**Etapa por máscara** (`RutaConforme.__init__`, se hace una vez):

1. Se dilata la máscara un píxel y se separa en **componentes conexas**. Cada
   una tendrá su propio mapeo.
2. Si una componente **tiene huecos**, no hay mapeo de Riemann. Se guarda en
   `rc.respaldo` y se resolverá por la ruta directa.
3. Para las demás, `_preparar` hace:
   - **El polígono** (Figura VI.2): la curva de nivel 0.9 de la máscara
     dilatada, simplificada con Douglas–Peucker.
   - **El centro conforme**: el punto que irá al centro del disco.
   - **El mapeo** `MapeoSC(vertices, centro)` (`sc.py`), que resuelve el
     problema de parámetros y encuentra las prevértices (Figura IV.4). Si no
     converge (aglomeración), la componente pasa a `rc.respaldo`.
   - **La cuadratura del círculo**: nodos `tq` y pesos `wq`, más densos cerca
     de las prevértices.
   - **`psi_circulo(tq)`**: los puntos del polígono donde se leerá el dato.
   - **`phi(píxeles)`**: a qué punto del disco va cada píxel (`c.w`).
   - **`_preparar_cercanos`**: pesos especiales para los píxeles que caen
     muy cerca del borde del disco.

**Etapa por dato** (`resolver`, se repite por cada imagen):

4. **`_dato_frontera`**: lee la imagen en los puntos del polígono. Es la
   función `G` del círculo.
5. **`coeficientes`**: calcula los coeficientes de Fourier `c_n` de `G` con la
   cuadratura.
6. **`serie`**: evalúa `Re(c_0 + 2 Σ c_n wⁿ)` en cada píxel. Es la fórmula de
   Poisson en su forma de serie. Para los píxeles muy cerca del borde se usa la
   integral de Poisson directamente.
7. Las componentes de respaldo se resuelven con `SolverArmonico`.

La Figura I.2 de la tesis dibuja exactamente este recorrido.

## 5. Los modelos no lineales en la ruta conforme

Resolver Perona–Malik o TV "en el disco" y regresar es lo mismo que resolver en
los píxeles originales un modelo modificado con un campo `ρ` (ecuaciones VI.11
y VI.12). Por eso:

```python
rho = rc.campo_rho()
u_disco = variacion_total_estacionaria(dato, mascara, eps=1e-2, rho=rho).u
```

da la ruta conforme de la variación total, en la misma malla que la directa.
`rc.resolver_disco(...)` hace lo mismo en una malla del disco, pero solo se
usa para comprobar que las dos formas coinciden.

## 6. De la tesis al código

| En la tesis | En el código |
|---|---|
| Laplaciano de cinco puntos, ec. (VI.2) | `Malla.ensamblar` |
| Gradiente en las aristas, ec. (VI.3) | `Malla.gradiente_en_aristas` |
| Esquema semi-implícito, ec. (VI.9) | `directa._evolucion` |
| Difusividad retardada | `variacion_total_estacionaria` |
| Coeficiente de Perona–Malik, ec. (IV.28) | `conductancia_pm` |
| Ángulos interiores α_k | `MapeoSC.alpha` (dividido entre π) |
| Fórmula de Schwarz–Christoffel, ec. (IV.42) | `MapeoSC._f`, `psi`, `dpsi` |
| Problema de parámetros | `MapeoSC._residuos`, `_resolver_parametros` |
| Prevértices w_k | `MapeoSC.w` y `MapeoSC.theta` |
| Factor conforme \|ψ'\| | `MapeoSC.dpsi`, `Componente.factor` |
| Aglomeración (Obs. IV.61) | `MapeoSC.separacion_min` |
| Mapeo inverso φ | `MapeoSC.phi` (método de Newton) |
| Polígono de frontera (VI.C.1) | `RutaConforme._preparar` |
| Cuadratura graduada (VI.C.3) | `MapeoSC.cuadratura_circulo` |
| Coeficientes de Fourier | `RutaConforme.coeficientes` |
| Serie de Poisson, ec. (IV.11) | `RutaConforme.serie` |
| Campo ρ, ecs. (VI.11) y (VI.12) | `RutaConforme.campo_rho` |
| \|∇ log ρ\| (predicción P2) | `RutaConforme.grad_log_rho` |
| PSNR (VI.E.2) | `experimentos.comunes.psnr` |

## 7. Nombres cortos que aparecen mucho

| Nombre | Qué es |
|---|---|
| `D` | la máscara (booleana) |
| `dato` | la imagen con la máscara puesta a cero |
| `ref` | la imagen original, sin daño (para medir el error) |
| `h` | el paso de la malla (1 en imágenes) |
| `z`, `zs` | puntos del polígono o píxeles, como complejos |
| `w` | puntos del disco |
| `zc` | el centro conforme, ψ(0) |
| `alpha`, `beta` | ángulo interior entre π, y el exponente β = α − 1 |
| `tq`, `wq` | nodos (ángulos) y pesos de la cuadratura del círculo |
| `G` | el dato trasplantado al círculo |
| `cf` | los coeficientes de Fourier c_n |
| `M` | el número de términos de la serie es M/2 − 1 |
| `cond_h`, `cond_v` | conductancias en aristas horizontales y verticales |
| `lu` | una factorización LU ya calculada |

## 8. Preguntas frecuentes

**¿Por qué los tiempos no salen iguales que en la tesis?** Dependen de la
computadora y hasta de qué más está corriendo. Lo que se compara en la tesis
son los cocientes entre las dos rutas, no los valores absolutos. La corrida de
la tesis está en `datos_tesis/`.

**¿Por qué la máscara de texto tiene otro número de píxeles?** Se dibuja con la
fuente instalada en cada computadora. En la de la tesis tiene 1736 píxeles.

**¿Qué pasa si el mapeo no converge?** `MapeoSC` lanza un `RuntimeError`,
`RutaConforme` lo atrapa, guarda el mensaje en `rc.fallas` y resuelve esa
componente por la ruta directa. Nunca se detiene el programa.

**¿Por qué no se usa la FFT para los coeficientes de Fourier?** Porque el dato
trasplantado tiene singularidades en las prevértices y la FFT produce aliasing
(subsección VI.C.3). La opción `RutaConforme(..., muestreo="uniforme")` la
usa, solo para comparar.

**¿Cómo sé que el código está bien?** Corriendo las dos verificaciones. Cada
prueba compara con un resultado exacto y dice OK o FALLA.
