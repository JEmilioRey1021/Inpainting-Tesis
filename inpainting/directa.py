"""
directa.py — La ruta directa: los cuatro modelos sobre los píxeles
==================================================================

Qué hace este archivo
---------------------
Resuelve el inpainting directamente en la máscara de píxeles, con los cuatro
modelos de la tesis:

    armonico          Δu = 0 en D, u = dato fuera de D        (un sistema lineal)
    calor             u_t = Δu                                (Euler implícito)
    perona_malik      u_t = div( c(|∇u|²) ∇u )                (semi-implícito)
    variacion_total   u_t = div( ∇u / |∇u|_ε )                (semi-implícito)
    variacion_total_estacionaria
                      div( ∇u / |∇u|_ε ) = 0                   (difusividad retardada)

Dónde está en la tesis
----------------------
Sección VI.A.3 (esquemas y estabilidad) y sección VI.B (ruta directa).

Qué significa "semi-implícito"
------------------------------
En cada paso de tiempo, la conductancia b se calcula con la solución del paso
ANTERIOR (así el problema se vuelve lineal) y luego se resuelve

    (I + dt·A(uⁿ)) xⁿ⁺¹ = xⁿ + dt·rhs(uⁿ).

La matriz es definida positiva, así que el esquema es estable para cualquier
dt. Eso permite pasos grandes. El esquema explícito, en cambio, exige
dt ≤ h²/4, y en variación total dt ≤ ε h²/4, que es diminuto.

Los modelos con ρ
-----------------
Perona–Malik y la variación total aceptan un campo `rho`. Con él se resuelve,
sobre los mismos píxeles, el modelo estándar del DISCO visto en la región
original (ecuaciones VI.11 y VI.12). Así la ruta conforme de los modelos no
lineales se puede comparar con la directa sin errores de otra malla.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from .discretizacion import Malla


@dataclass
class Resultado:
    """Lo que devuelven todos los métodos de inpainting.

    u           : la imagen completa reconstruida.
    iteraciones : número de pasos o iteraciones que se hicieron.
    tiempo      : segundos de cómputo.
    historia    : cambio relativo ||xⁿ⁺¹ − xⁿ|| / ||xⁿ|| en cada paso, para
                  ver cómo convergió el método.
    """
    u: np.ndarray
    iteraciones: int = 0
    tiempo: float = 0.0
    historia: list = field(default_factory=list)


def _valor_inicial(malla: Malla, imagen: np.ndarray) -> np.ndarray:
    """Relleno inicial de la máscara: el promedio del dato en su borde.

    Los modelos evolutivos necesitan un punto de partida. Se usa una constante,
    el promedio de los píxeles conocidos que tocan la máscara (el anillo).

    Truco: con b = 1, cada fila de A suma (número de vecinos conocidos)/h², y
    rhs es la suma de esos vecinos entre h². El cociente de los totales es
    justo el promedio buscado, sin tener que localizar el anillo a mano.
    """
    A, rhs = malla.ensamblar(imagen)
    peso = np.asarray(A.sum(axis=1)).ravel()
    m = peso > 0
    media = rhs[m].sum() / peso[m].sum()
    return np.full(malla.n, media)


# ======================================================================
#  Modelo armónico
# ======================================================================
class SolverArmonico:
    """Inpainting armónico con la matriz factorizada una sola vez.

    La matriz A depende solo de la MÁSCARA, no de la imagen. Por eso se
    separa el trabajo en dos etapas, como en el argumento de amortización
    del capítulo V:

        etapa por máscara  (constructor)  armar A y factorizarla, A = LU
        etapa por dato     (resolver)     armar rhs y hacer dos sustituciones

    Si se quieren reconstruir muchas imágenes con la misma máscara (por
    ejemplo, los tres canales de una imagen a color), solo se paga la
    factorización una vez.

    Ejemplo
    -------
        s = SolverArmonico(mascara)
        u = s.resolver(imagen).u
    """

    def __init__(self, mascara: np.ndarray, h: float = 1.0):
        t0 = time.perf_counter()
        self.malla = Malla(mascara, h)
        # La imagen que se pasa aquí no importa: A no depende de ella.
        A, _ = self.malla.ensamblar(np.zeros(self.malla.forma))
        self.A = A
        # Factorización LU dispersa. COLAMD reordena las incógnitas para que
        # los factores L y U tengan pocos elementos no nulos.
        self.lu = spla.splu(A, permc_spec="COLAMD")
        self.tiempo_factorizacion = time.perf_counter() - t0

    def resolver(self, imagen: np.ndarray) -> Resultado:
        """Etapa por dato: rhs con los valores conocidos y dos sustituciones."""
        t0 = time.perf_counter()
        _, rhs = self.malla.ensamblar(imagen)
        x = self.lu.solve(rhs)
        u = self.malla.a_imagen(x, imagen)
        return Resultado(u=u, iteraciones=1, tiempo=time.perf_counter() - t0)


def armonico(imagen, mascara, h=1.0) -> Resultado:
    """Atajo para reconstruir un solo dato. El tiempo incluye la factorización."""
    s = SolverArmonico(mascara, h)
    r = s.resolver(imagen)
    r.tiempo += s.tiempo_factorizacion
    return r


# ======================================================================
#  Esquema semi-implícito general (lo usan calor, Perona–Malik y TV)
# ======================================================================
def _evolucion(imagen, mascara, conductancia, dt, pasos, h=1.0, tol=0.0,
               x0=None, conductancia_fija=False, masa=None) -> Resultado:
    """Integra  m·u_t = div(b ∇u)  con el esquema semi-implícito.

    Parámetros
    ----------
    conductancia : función (malla, u) -> (b en aristas horizontales,
        b en aristas verticales), o None para b = 1.
    dt, pasos : tamaño del paso de tiempo y número de pasos.
    tol : si el cambio relativo de un paso baja de tol, se detiene antes.
    x0 : relleno inicial; por defecto, el promedio del borde.
    conductancia_fija : si b no depende de u (ecuación del calor), la matriz
        se factoriza una sola vez en lugar de en cada paso.
    masa : imagen con el coeficiente m(z) delante de u_t (por defecto 1).
        Con m = ρ² se obtiene la evolución del modelo estándar del disco
        vista en la región original (ecuación VI.12).
    """
    t0 = time.perf_counter()
    malla = Malla(mascara, h)
    u = np.array(imagen, dtype=float, copy=True)
    x = _valor_inicial(malla, u) if x0 is None else np.asarray(x0, float).copy()
    u = malla.a_imagen(x, u)
    m = np.ones(malla.n) if masa is None else malla.a_vector(masa)
    I = sp.diags(m, format="csc")              # "matriz de masa", diagonal
    historia = []
    lu = None
    for k in range(pasos):
        # 1. Conductancias con la solución actual y factorización de
        #    (M + dt·A). Si la conductancia es fija, solo la primera vez.
        if lu is None or not conductancia_fija:
            ch, cv = conductancia(malla, u) if conductancia else (None, None)
            A, rhs = malla.ensamblar(u, ch, cv)
            lu = spla.splu((I + dt * A).tocsc(), permc_spec="COLAMD")
        # 2. Un paso:  (M + dt·A) xⁿ⁺¹ = M xⁿ + dt·rhs
        x_nuevo = lu.solve(m * x + dt * rhs)
        # 3. Registro del cambio relativo y criterio de parada
        cambio = np.linalg.norm(x_nuevo - x) / max(np.linalg.norm(x), 1e-300)
        historia.append(cambio)
        x = x_nuevo
        u = malla.a_imagen(x, u)
        if cambio < tol:
            break
    return Resultado(u=u, iteraciones=k + 1,
                     tiempo=time.perf_counter() - t0, historia=historia)


# ======================================================================
#  Ecuación del calor
# ======================================================================
def calor(imagen, mascara, T, dt, h=1.0, x0=None) -> Resultado:
    """u_t = Δu hasta el tiempo T, con Euler implícito.

    Como b = 1, la matriz no cambia y se factoriza una sola vez. Cuando T
    crece, la solución tiende a la armónica (Proposición IV.36).
    """
    pasos = max(1, int(round(T / dt)))
    return _evolucion(imagen, mascara, None, dt, pasos, h, x0=x0,
                      conductancia_fija=True)


# ======================================================================
#  Perona–Malik
# ======================================================================
def conductancia_pm(K, rho=None):
    """Devuelve la función de conductancia de Perona–Malik.

        c(|∇u|²) = 1 / (1 + |∇u|²/K²)        (ecuación IV.28)

    K es el umbral: donde |∇u| < K el modelo difunde casi como el calor, y
    donde |∇u| > K casi no difunde (lo considera un borde).

    Con un campo rho, el umbral pasa a ser K·ρ(z), que depende de la
    posición. Es el modelo estándar del disco visto en D.
    """
    def cond(malla, u):
        g2h, g2v = malla.gradiente_en_aristas(u)
        if rho is None:
            Kh = Kv = K
        else:
            rh, rv = malla.promedio_en_aristas(rho)
            Kh, Kv = K * rh, K * rv
        return 1.0 / (1.0 + g2h / Kh**2), 1.0 / (1.0 + g2v / Kv**2)
    return cond


def perona_malik(imagen, mascara, K, T, dt, h=1.0, x0=None, rho=None) -> Resultado:
    """Perona–Malik hasta el tiempo T.

    Sin rho:  u_t = div( c(|∇u|²) ∇u ).
    Con rho:  ρ² u_t = div( c(|∇u|²/(Kρ)²) ∇u ),  el modelo del disco visto en D.
    """
    pasos = max(1, int(round(T / dt)))
    return _evolucion(imagen, mascara, conductancia_pm(K, rho), dt, pasos, h,
                      x0=x0, masa=None if rho is None else rho**2)


# ======================================================================
#  Variación total
# ======================================================================
def conductancia_tv(eps, rho=None):
    """Devuelve la función de conductancia de la variación total.

        b = 1 / |∇u|_ε,    |∇u|_ε = sqrt(ε² + |∇u|²)

    El ε evita dividir entre cero donde la imagen es plana.
    Con un campo rho, b = ρ / sqrt((ρε)² + |∇u|²), que es la variación total
    ponderada por ρ, es decir, la del disco vista en D (ecuación VI.11).
    """
    def cond(malla, u):
        g2h, g2v = malla.gradiente_en_aristas(u)
        if rho is None:
            return 1.0 / np.sqrt(eps**2 + g2h), 1.0 / np.sqrt(eps**2 + g2v)
        rh, rv = malla.promedio_en_aristas(rho)
        return (rh / np.sqrt((rh * eps)**2 + g2h),
                rv / np.sqrt((rv * eps)**2 + g2v))
    return cond


def variacion_total(imagen, mascara, eps, T, dt, h=1.0, x0=None) -> Resultado:
    """Flujo de variación total  u_t = div(∇u/|∇u|_ε)  hasta el tiempo T."""
    pasos = max(1, int(round(T / dt)))
    return _evolucion(imagen, mascara, conductancia_tv(eps), dt, pasos, h, x0=x0)


def variacion_total_estacionaria(imagen, mascara, eps, h=1.0, tol=1e-6,
                                 max_iter=500, x0=None, rho=None) -> Resultado:
    """Minimizador de la variación total con el dato fijo fuera de D.

    Es la versión que se usa en los experimentos. En lugar de hacer evolucionar
    el flujo, se busca directamente el estado estacionario con el método de
    difusividad retardada de Vogel y Oman:

        repetir:  A(uᵏ) uᵏ⁺¹ = rhs(uᵏ)

    hasta que el cambio relativo sea menor que tol. Es el esquema
    semi-implícito con dt = ∞. Cada iteración resuelve un sistema lineal con
    las conductancias de la iteración anterior.
    """
    t0 = time.perf_counter()
    malla = Malla(mascara, h)
    cond = conductancia_tv(eps, rho)
    u = np.array(imagen, dtype=float, copy=True)
    x = _valor_inicial(malla, u) if x0 is None else np.asarray(x0, float).copy()
    u = malla.a_imagen(x, u)
    historia = []
    for k in range(max_iter):
        A, rhs = malla.ensamblar(u, *cond(malla, u))
        x_nuevo = spla.spsolve(A.tocsc(), rhs)
        cambio = np.linalg.norm(x_nuevo - x) / max(np.linalg.norm(x), 1e-300)
        historia.append(cambio)
        x = x_nuevo
        u = malla.a_imagen(x, u)
        if cambio < tol:
            break
    return Resultado(u=u, iteraciones=k + 1,
                     tiempo=time.perf_counter() - t0, historia=historia)
