"""
sc.py — El mapeo de Schwarz–Christoffel del disco unitario a un polígono
========================================================================

Qué hace este archivo
---------------------
Dado un polígono (los vértices de la frontera de la máscara), calcula el
mapeo conforme ψ que lleva el disco unitario a su interior, y su inversa φ.
Es la pieza que permite "trasplantar" el problema al disco.

Dónde está en la tesis
----------------------
La fórmula es el Teorema IV.59 (subsección IV.C.4, Figura IV.4). La manera
de calcularla está en la subsección VI.C.2.

La fórmula
----------
Si el polígono tiene vértices z_1, ..., z_n en sentido antihorario y ángulos
interiores α_k·π, el mapeo conforme del disco sobre su interior es

    ψ(w) = A + C · ∫_0^w  Π_k (1 − ζ/w_k)^(β_k)  dζ,      β_k = α_k − 1,

donde las w_k = e^{iθ_k} son las PREVÉRTICES, los puntos del círculo que van
a parar a los vértices. A, C y los θ_k son desconocidos, y encontrarlos es
"el problema de parámetros".

OJO con la convención: en este archivo `alpha` es el ángulo dividido entre π
(0.5 en una esquina convexa de 90°, 1.5 en una reentrante de 270°). En la
tesis α_k es el ángulo en radianes, de modo que el exponente se escribe
α_k/π − 1. Es la misma cantidad.

Cómo se fijan las incógnitas (normalización)
--------------------------------------------
Se pide ψ(0) = z_c, un punto interior que elige quien llama (el "centro
conforme"), y que la última prevértice sea w_n = 1. Quedan n−1 incógnitas
reales (las separaciones entre prevértices) y n−1 ecuaciones:
    - n−3 ecuaciones piden que los cocientes entre las longitudes de los
      lados del polígono imagen coincidan con los del polígono dado,
    - 2 ecuaciones reales piden ψ(0) = z_c.
Se resuelven por mínimos cuadrados (Levenberg–Marquardt).

Cómo se calculan las integrales (cuadratura)
--------------------------------------------
El integrando tiene singularidades |ζ − w_k|^(β_k) en las prevértices, que
en las esquinas convexas son infinitas (β_k = −1/2). Se usa la técnica de
Driscoll y Trefethen (2002):
    - si el camino EMPIEZA en una prevértice, el primer tramo se integra con
      Gauss–Jacobi, una regla cuyo peso (1+x)^β absorbe la singularidad;
    - el resto del camino se recorre por tramos, cada uno más corto que la
      mitad de la distancia a la singularidad más cercana, con Gauss–Legendre.
Así cada tramo ve un integrando suave y la cuadratura converge muy rápido.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares
from scipy.special import roots_jacobi, roots_legendre
from scipy.spatial import cKDTree


# ======================================================================
#  Geometría del polígono
# ======================================================================
# Los puntos del plano se guardan como números complejos z = x + i·y.

def area_con_signo(z):
    """Área del polígono, positiva si los vértices van en sentido antihorario.

    Es la fórmula del "cordón de zapato": (1/2) Im Σ conj(z_k) z_{k+1}.
    """
    return 0.5 * np.imag(np.sum(np.conj(z) * np.roll(z, -1)))


def angulos_interiores(z):
    """Ángulo interior de cada vértice, dividido entre π.

    Se mide cuánto gira la dirección de avance en cada vértice (el ángulo
    exterior) y se resta de π. Resultado: 0.5 en esquinas convexas de 90°,
    1.5 en reentrantes de 270°, 1 si el vértice es colineal.
    Supone sentido antihorario.
    """
    d_in = z - np.roll(z, 1)             # lado que llega al vértice
    d_out = np.roll(z, -1) - z           # lado que sale del vértice
    giro = np.angle(d_out / d_in)        # ángulo de giro, en (−π, π]
    return 1.0 - giro / np.pi


def limpiar_poligono(z, tol_ang=1e-3):
    """Deja el polígono listo para el mapeo.

    Quita vértices repetidos, lo orienta en sentido antihorario y elimina
    vértices colineales (ángulo π), que no aportan nada y complican el
    problema de parámetros.
    """
    z = np.asarray(z, complex)
    z = z[np.abs(z - np.roll(z, -1)) > 1e-12]       # vértices repetidos
    if area_con_signo(z) < 0:                        # sentido horario
        z = z[::-1]
    while True:
        a = angulos_interiores(z)
        colin = np.abs(a - 1) < tol_ang
        if not colin.any() or len(z) <= 3:
            break
        z = z[~colin]
    return z


# ======================================================================
class MapeoSC:
    """El mapeo ψ: disco → polígono y su inversa φ.

    Ejemplo
    -------
        m = MapeoSC(vertices, centro)   # resuelve el problema de parámetros
        z = m.psi(w)                    # puntos del disco -> polígono
        w = m.phi(z)                    # puntos del polígono -> disco
        dz = m.dpsi(w)                  # derivada ψ'(w); |ψ'| es el factor conforme

    Atributos que se usan en el resto del código
    --------------------------------------------
    z        : vértices del polígono (ya limpios), en sentido antihorario.
    n        : número de vértices.
    alpha    : ángulos interiores divididos entre π.
    beta     : exponentes de la fórmula, beta = alpha − 1.
    zc       : el centro conforme, ψ(0).
    theta, w : las prevértices, como ángulos y como puntos e^{iθ}.
    A, C     : las constantes de la fórmula.
    separacion_min : la menor distancia angular entre dos prevértices
               consecutivas. Mide la aglomeración (Figura IV.5).
    error_vertices : max |ψ(w_k) − z_k|, para verificar el resultado.
    """

    def __init__(self, vertices, centro, n_nodos=16, tol=1e-10, verbose=False):
        z = limpiar_poligono(vertices)
        self.z = z
        self.n = n = len(z)
        if n < 3:
            raise ValueError("El polígono necesita al menos 3 vértices.")
        self.alpha = angulos_interiores(z)
        self.beta = self.alpha - 1.0
        # En un polígono simple los ángulos interiores suman (n − 2)π.
        if not np.isclose(self.alpha.sum(), n - 2, atol=1e-8):
            raise ValueError("Los ángulos no suman (n-2)pi. ¿Polígono simple?")
        if np.any(self.alpha <= 0) or np.any(self.alpha >= 2):
            raise ValueError("Hay ángulos interiores degenerados (0 o 2pi).")
        self.zc = complex(centro)
        self.escala = np.max(np.abs(z - z.mean()))     # tamaño del polígono
        # Nodos y pesos de Gauss–Legendre en [−1, 1], para los tramos regulares
        self.nn = n_nodos
        self.xl, self.wl = roots_legendre(n_nodos)
        # Nodos de Gauss–Jacobi, uno por cada exponente distinto (se guardan)
        self._jac = {}
        for b in self.beta:
            self._nodos_jacobi(b)
        # Lo más caro: encontrar las prevértices y las constantes A y C
        self._resolver_parametros(tol, verbose)

    # ------------------------------------------------------------------
    def _nodos_jacobi(self, b):
        """Nodos y pesos de Gauss–Jacobi con peso (1 + x)^b en [−1, 1]."""
        key = round(float(b), 14)
        if key not in self._jac:
            self._jac[key] = roots_jacobi(self.nn, 0.0, b)
        return self._jac[key]

    # ==================================================================
    #  El integrando de la fórmula
    # ==================================================================
    def _f(self, zeta, excluir=None, w=None):
        """Π_k (1 − ζ/w_k)^β_k, omitiendo opcionalmente el factor k = excluir.

        Se calcula como exp(Σ β_k · log(1 − ζ/w_k)), que es más estable que
        multiplicar potencias. Omitir un factor sirve en Gauss–Jacobi, donde
        ese factor ya está dentro del peso de la regla.

        zeta    : arreglo de forma (P, Q) con los puntos donde evaluar.
        excluir : arreglo de forma (P,) con el índice que se omite en cada
                  fila de zeta, o None.
        w       : prevértices a usar (por defecto, las ya calculadas).
        """
        w = self.w if w is None else w
        with np.errstate(divide="ignore", invalid="ignore"):
            L = np.log1p(-zeta[..., None] / w)        # forma (P, Q, n)
        B = np.broadcast_to(self.beta, L.shape).copy()
        if excluir is not None:
            ex = np.asarray(excluir)
            B[np.arange(len(ex)), :, ex] = 0.0      # exponente 0 = factor 1
        with np.errstate(invalid="ignore", over="ignore"):
            return np.exp(np.sum(B * L, axis=-1))

    def _dist_sing(self, p, w):
        """Distancia de cada punto p a la prevértice más cercana."""
        return np.min(np.abs(p[:, None] - w[None, :]), axis=1)

    def _f_trozos(self, zeta, excluir, w, trozo=4000):
        """Igual que _f, pero por bloques de filas para no agotar la memoria."""
        out = np.empty(zeta.shape, complex)
        for i in range(0, zeta.shape[0], trozo):
            ex = None if excluir is None else excluir[i:i + trozo]
            out[i:i + trozo] = self._f(zeta[i:i + trozo], ex, w)
        return out

    # ==================================================================
    #  Las dos cuadraturas (todas vectorizadas: integran muchos caminos a la vez)
    # ==================================================================
    def _marcha(self, a, b, w=None, tramos_max=200):
        """∫ f a lo largo del segmento de a hasta b, para puntos REGULARES.

        "Marcha" porque avanza por tramos. Cada tramo mide a lo sumo la mitad
        de la distancia de su punto inicial a la prevértice más cercana, así
        que cerca de una prevértice los tramos se achican solos. En cada
        tramo se usa Gauss–Legendre.

        a, b : arreglos de puntos iniciales y finales (un camino por pareja).
        """
        w = self.w if w is None else w
        a = np.asarray(a, complex).copy()
        b = np.asarray(b, complex)
        total = np.zeros(a.shape, complex)
        activo = np.abs(b - a) > 0                  # caminos que faltan
        for _ in range(tramos_max):
            if not activo.any():
                break
            idx = np.nonzero(activo)[0]
            c, d = a[idx], b[idx]
            largo = np.abs(d - c)
            # largo del tramo: lo que falta, o la mitad de la distancia a la
            # singularidad más cercana, lo que sea menor
            paso = np.minimum(largo, 0.5 * self._dist_sing(c, w))
            fin = c + (d - c) * np.divide(paso, largo, out=np.zeros_like(paso),
                                          where=largo > 0)
            # Gauss–Legendre en el tramo [c, fin]
            mid, half = 0.5 * (c + fin), 0.5 * (fin - c)
            zeta = mid[:, None] + half[:, None] * self.xl[None, :]
            total[idx] += half * (self._f_trozos(zeta, None, w) @ self.wl)
            a[idx] = fin
            activo[idx] = np.abs(b[idx] - fin) > 1e-15 * (1 + np.abs(b[idx]))
        return total

    def _desde_prevertice(self, k, b, w=None):
        """∫ f desde la prevértice w_k hasta los puntos b.

        El primer tramo, que empieza en la singularidad, se hace con
        Gauss–Jacobi. El resto se le pasa a `_marcha`.

        k : índice (o arreglo de índices) de la prevértice de partida.
        b : puntos de llegada.
        """
        w = self.w if w is None else w
        k = np.broadcast_to(np.asarray(k), np.shape(b)).astype(int)
        b = np.asarray(b, complex)
        wk = w[k]
        # distancia de cada w_k a la prevértice vecina más cercana
        D = np.abs(w[:, None] - w[None, :]) + np.diag(np.full(len(w), np.inf))
        dk = D.min(axis=1)[k]
        # el tramo de Gauss–Jacobi llega hasta la mitad de esa distancia
        largo = np.abs(b - wk)
        s = np.minimum(largo, 0.5 * dk)
        frac = np.divide(s, largo, out=np.zeros_like(s), where=largo > 0)
        fin = wk + (b - wk) * frac
        total = np.zeros(b.shape, complex)
        for kk in np.unique(k):
            sel = k == kk
            beta = self.beta[kk]
            x, wj = self._nodos_jacobi(beta)
            half = 0.5 * (fin[sel] - wk[sel])
            zeta = wk[sel][:, None] + half[:, None] * (1 + x[None, :])
            # el factor singular k se omite en f porque va dentro del peso
            g = self._f_trozos(zeta, np.full(sel.sum(), kk), w)
            # sobre el tramo, (1 − ζ/w_k) = p·(1 + x)/2, con p constante
            p = 1 - fin[sel] / w[kk]
            with np.errstate(all="ignore"):
                val = half * p**beta * 2.0**(-beta) * (g @ wj)
            total[sel] = np.where(half != 0, val, 0)
        total += self._marcha(fin, b, w)
        return total

    def _lados(self, w):
        """Integrales de f sobre las cuerdas w_k → w_{k+1}.

        Su valor absoluto, multiplicado por |C|, es la longitud de cada lado
        del polígono imagen. Cada cuerda se parte en su punto medio y cada
        mitad se integra desde su prevértice.
        """
        n = self.n
        k = np.arange(n)
        k1 = (k + 1) % n
        mid = 0.5 * (w[k] + w[k1])
        # el punto medio puede quedar muy cerca del círculo si las
        # prevértices están juntas, pero sigue siendo interior
        return (self._desde_prevertice(k, mid, w)
                - self._desde_prevertice(k1, mid, w))

    # ==================================================================
    #  El problema de parámetros
    # ==================================================================
    @staticmethod
    def _theta(y):
        """De las variables libres y a los ángulos de las prevértices.

        Las separaciones son  θ_k − θ_{k−1} = 2π e^{y_k} / Σ_j e^{y_j},  con
        y_n = 0. Así son siempre positivas y suman 2π, aunque sean tan
        pequeñas como 1e−8: el optimizador nunca puede desordenarlas.
        (Restar el máximo antes de exponenciar evita desbordes.)
        """
        e = np.exp(np.concatenate([y, [0.0]]) - np.max(np.concatenate([y, [0.0]])))
        d = 2 * np.pi * e / e.sum()
        return np.cumsum(d)          # θ_n = 2π, es decir, w_n = 1

    def _residuos(self, y):
        """Las n−1 ecuaciones del problema de parámetros, que deben dar cero.

        - n−3 ecuaciones: log(|lado_k|/|lado_0|) del polígono imagen menos lo
          mismo para el polígono dado (cocientes de longitudes).
        - 2 ecuaciones: parte real e imaginaria de (ψ(0) − z_c), escaladas
          por el tamaño del polígono.
        """
        n = self.n
        w = np.exp(1j * self._theta(y))
        I = self._lados(w)
        lz = np.abs(np.roll(self.z, -1) - self.z)
        r = [np.log(np.abs(I[k]) / np.abs(I[0])) - np.log(lz[k] / lz[0])
             for k in range(1, n - 2)]
        # C se elige para que el primer lado tenga el largo y la dirección
        # correctos, y A para que ψ(w_0) = z_0. Con eso, ψ(0) = A + C·∫_{w_0}^0.
        C = (self.z[1] - self.z[0]) / I[0]
        A = self.z[0] + C * self._desde_prevertice(0, np.array([0j]), w)[0]
        e = (A - self.zc) / self.escala
        return np.array(r + [e.real, e.imag])

    def _residuos_seguros(self, y):
        """Residuos, con un valor grande si la cuadratura falla (NaN o inf).

        Así el optimizador se aleja de esa zona en lugar de detenerse.
        """
        with np.errstate(all="ignore"):
            r = self._residuos(y)
        return np.where(np.isfinite(r), r, 1e3)

    def _resolver_parametros(self, tol, verbose):
        """Encuentra las prevértices por mínimos cuadrados y calcula A y C."""
        n = self.n
        # Dos valores iniciales posibles:
        #   1. los ángulos con que se ven los vértices desde el centro (buena
        #      aproximación si la región es "estrellada" respecto de él),
        #   2. separaciones proporcionales a las longitudes de los lados.
        # Con cada uno se prueba Levenberg–Marquardt ("lm") y, si no
        # converge, región de confianza ("trf"). Se comprobó que con un solo
        # intento la convergencia depende de la versión de SciPy; estos
        # reintentos la hacen robusta.
        iniciales = []
        ang = np.angle(self.z - self.zc)
        th = np.mod(ang - ang[-1], 2 * np.pi)
        th[-1] = 2 * np.pi
        d = np.diff(np.concatenate([[0.0], th]))
        if np.all(d > 0):                 # solo si quedan en orden
            iniciales.append(d)
        lz = np.abs(np.roll(self.z, -1) - self.z)
        iniciales.append(2 * np.pi * lz / lz.sum())
        mejor = None
        for d in iniciales:
            d = np.maximum(d, 1e-6)
            y0 = np.log(d[:-1] / d[-1])   # inversa de _theta
            for metodo in ("lm", "trf"):
                sol = least_squares(self._residuos_seguros, y0, method=metodo,
                                    xtol=1e-14, ftol=1e-14, gtol=1e-14,
                                    max_nfev=200 * n)
                res = np.max(np.abs(sol.fun))
                if mejor is None or res < mejor[0]:
                    mejor = (res, sol)
                if res <= 1e-10:
                    break
            if mejor[0] <= 1e-10:
                break
        self.residuo_parametros, sol = mejor
        if verbose:
            print(f"   SC: n = {n}, evaluaciones = {sol.nfev}, "
                  f"residuo = {self.residuo_parametros:.1e}")
        # Si ni así converge (típicamente por aglomeración extrema), se avisa
        # con un error. La ruta conforme lo atrapa y usa la ruta directa.
        if self.residuo_parametros > 1e-6:
            raise RuntimeError("El problema de parámetros no convergió "
                               f"(residuo {self.residuo_parametros:.1e}).")
        # Se guardan las prevértices y las constantes finales
        self.theta = self._theta(sol.x)
        self.w = np.exp(1j * self.theta)
        I = self._lados(self.w)
        self.C = (self.z[1] - self.z[0]) / I[0]
        self.A = self.z[0] + self.C * self._desde_prevertice(0, np.array([0j]))[0]
        self.separacion_min = np.min(np.diff(np.concatenate(
            [self.theta, [self.theta[0] + 2 * np.pi]])))
        # Comprobación: ¿las prevértices caen en los vértices?
        self.error_vertices = np.max(np.abs(self.psi_frontera_vertices() - self.z))

    # ==================================================================
    #  Evaluar ψ y ψ'
    # ==================================================================
    def psi_frontera_vertices(self):
        """ψ(w_k) para cada prevértice. Debe coincidir con z_k."""
        k = np.arange(self.n)
        return self.A - self.C * self._desde_prevertice(k, np.zeros(self.n, complex))

    def dpsi(self, w):
        """ψ'(w) = C · Π_k (1 − w/w_k)^β_k. Su módulo es el factor conforme."""
        w = np.asarray(w, complex)
        return self.C * self._f_trozos(w.reshape(-1, 1), None, self.w).reshape(w.shape)

    def psi(self, w):
        """ψ(w) en puntos interiores del disco, integrando desde el origen."""
        w = np.asarray(w, complex)
        return self.A + self.C * self._marcha(np.zeros(w.size, complex),
                                              w.ravel()).reshape(w.shape)

    def psi_circulo(self, t):
        """ψ(e^{it}) para ángulos t en [0, 2π): la correspondencia de fronteras.

        Devuelve los puntos de la frontera del polígono y, para cada uno, el
        índice del lado en que cae.

        Cada punto se integra desde la prevértice más cercana (el camino más
        corto) y, como tiene que caer sobre un lado, se proyecta sobre él para
        quitar el error de redondeo.
        """
        t = np.mod(np.asarray(t, float), 2 * np.pi)
        th = np.mod(self.theta, 2 * np.pi)
        orden = np.argsort(th)
        ths = th[orden]
        # en qué arco entre prevértices cae cada t: lado de k a k+1
        pos = np.searchsorted(ths, t, side="right") - 1
        k = orden[pos % self.n]
        k1 = (k + 1) % self.n
        # se integra desde el extremo más cercano del arco
        dk = np.abs(np.angle(np.exp(1j * (t - th[k]))))
        dk1 = np.abs(np.angle(np.exp(1j * (t - th[k1]))))
        desde = np.where(dk <= dk1, k, k1)
        b = np.exp(1j * t)
        zk = self.z[desde]
        p = zk + self.C * self._desde_prevertice(desde, b)
        # a distancia de redondeo de una prevértice, el punto es el vértice
        p = np.where(np.abs(b - self.w[desde]) < 1e-13, zk, p)
        # proyección sobre el lado k -> k1
        a0, a1 = self.z[k], self.z[k1]
        s = np.real((p - a0) * np.conj(a1 - a0)) / np.abs(a1 - a0)**2
        s = np.clip(s, 0, 1)
        return a0 + s * (a1 - a0), k

    # ==================================================================
    #  Cuadratura sobre el círculo (para los coeficientes de Fourier)
    # ==================================================================
    def cuadratura_circulo(self, N=1024, paneles=12, nodos=8, razon=0.25):
        """Nodos t_j y pesos para integrar funciones G(t) = g(ψ(e^{it})).

        Por qué hace falta (subsección VI.C.3): el dato trasplantado G tiene
        singularidades del tipo |t − t_k|^α_k en las prevértices. Con nodos
        equiespaciados (la FFT) esas singularidades producen aliasing y el
        error se queda en 1e−4 aunque se usen muchos nodos.

        Construcción:
            - cada arco entre prevértices se parte por la mitad,
            - cada mitad se parte en `paneles` paneles que se achican
              geométricamente hacia la prevértice (factor `razon`),
            - cada panel se subdivide hasta medir menos que nodos/N, para
              resolver la oscilación de e^{−int} hasta n = N,
            - en cada panel se usa Gauss–Legendre con `nodos` nodos.

        Devuelve (t, pesos), ordenados por t. Además guarda los paneles en
        self.paneles, que la ruta conforme usa para refinar cerca del círculo.
        """
        th = np.sort(np.mod(self.theta, 2 * np.pi))
        ext = np.r_[th, th[0] + 2 * np.pi]
        x, wl = roots_legendre(nodos)
        # puntos de corte relativos en [0, 1/2], cada vez más juntos hacia 0
        cortes = np.r_[0.0, 0.5 * razon ** np.arange(paneles - 1, -1, -1)]
        T, W, PAN = [], [], []
        for a, b in zip(ext[:-1], ext[1:]):
            L = b - a
            for lado in (0, 1):           # mitad pegada a a, mitad pegada a b
                bordes = a + L * cortes if lado == 0 else b - L * cortes[::-1]
                for p0, p1 in zip(bordes[:-1], bordes[1:]):
                    m_sub = max(1, int(np.ceil((p1 - p0) * N / nodos)))
                    sub = np.linspace(p0, p1, m_sub + 1)
                    for q0, q1 in zip(sub[:-1], sub[1:]):
                        m, hlf = 0.5 * (q0 + q1), 0.5 * (q1 - q0)
                        T.append(m + hlf * x); W.append(hlf * wl)
                        PAN.append((q0, q1))
        T, W = np.concatenate(T), np.concatenate(W)
        ipan = np.repeat(np.arange(len(PAN)), nodos)
        orden = np.argsort(np.mod(T, 2 * np.pi))
        self.paneles = np.array(PAN)
        self.panel_de_nodo = ipan[orden]
        return np.mod(T, 2 * np.pi)[orden], W[orden]

    # ==================================================================
    #  La inversa φ = ψ⁻¹, por el método de Newton
    # ==================================================================
    def phi(self, zs, iter_max=30, tol=1e-11):
        """φ(z) para puntos z dentro del polígono (por ejemplo, los píxeles).

        Newton:  w ← w − (ψ(w) − z)/ψ'(w).
        Lo delicado es el valor inicial, porque Newton solo converge si
        empieza cerca. Se toma de una tabla de valores de ψ calculada una vez
        (ver _construir_tabla) y se busca el más cercano con un árbol k-d.
        """
        zs = np.asarray(zs, complex).ravel()
        if not hasattr(self, "_arbol"):
            self._construir_tabla()
        _, j = self._arbol.query(np.c_[zs.real, zs.imag])
        w = self._tabla_w[j].copy()
        pw = self._tabla_z[j].copy()              # ψ(w) actual
        for it in range(iter_max):
            e = pw - zs
            listo = np.abs(e) < tol * self.escala
            if listo.all():
                break
            idx = np.nonzero(~listo)[0]
            paso = -e[idx] / self.dpsi(w[idx])
            # si el paso saca al iterado del disco, se divide entre dos
            for _ in range(60):
                fuera = np.abs(w[idx] + paso) >= 1
                if not fuera.any():
                    break
                paso[fuera] *= 0.5
            nuevo = w[idx] + paso
            # ψ en el nuevo punto: ψ anterior + integral sobre el paso corto
            pw[idx] = pw[idx] + self.C * self._marcha(w[idx], nuevo)
            w[idx] = nuevo
        self.residuo_inversa = np.max(np.abs(pw - zs)) / self.escala
        return w

    def _construir_tabla(self, n_r=40, n_t=256, n_off=25):
        """Tabla de ψ en una malla polar del disco, para los valores iniciales.

        La malla se refina geométricamente hacia el círculo y hacia cada
        prevértice, que es donde ψ cambia más rápido. ψ se calcula integrando
        a lo largo de cada rayo de un radio al siguiente y acumulando, de
        modo que cada integral es corta y barata.
        """
        r = np.concatenate([np.linspace(0, 0.9, 15, endpoint=False),
                            1 - np.geomspace(0.1, 1e-7, n_r)])
        t = list(np.linspace(0, 2 * np.pi, n_t, endpoint=False))
        gaps = np.diff(np.concatenate([self.theta, [self.theta[0] + 2 * np.pi]]))
        for k, th in enumerate(self.theta):
            g = min(gaps[k], gaps[k - 1])
            off = np.geomspace(1e-9, 0.5, n_off) * g
            t += list(th + off) + list(th - off)
        t = np.mod(np.array(t), 2 * np.pi)
        E = np.exp(1j * t)
        a = (r[:-1, None] * E[None, :]).ravel()
        b = (r[1:, None] * E[None, :]).ravel()
        I = self._marcha(a, b).reshape(len(r) - 1, len(t))
        Z = self.A + self.C * np.vstack([np.zeros((1, len(t))),
                                         np.cumsum(I, axis=0)])
        W = r[:, None] * E[None, :]
        W, Z = W[1:].ravel(), Z[1:].ravel()
        W = np.r_[0j, W]; Z = np.r_[self.A, Z]
        self._tabla_w, self._tabla_z = W, Z
        self._arbol = cKDTree(np.c_[Z.real, Z.imag])
