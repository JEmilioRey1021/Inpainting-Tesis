"""
discretizacion.py — La malla de píxeles y el operador div(b ∇u)
================================================================

Qué hace este archivo
---------------------
Convierte una EDP sobre la región dañada en un sistema de ecuaciones
lineales sobre los píxeles. Es la pieza más básica del código: todo lo demás
(los cuatro modelos de la ruta directa y la versión con ρ de la ruta
conforme) la usa.

Dónde está en la tesis
----------------------
Sección VI.A.1 (operadores diferenciales discretos), ecuación (VI.2), y la
Figura VI.1, que dibuja el esténcil.

La idea en pocas palabras
-------------------------
Los cuatro modelos de la tesis se escriben en forma de divergencia,

    u_t = div( b · ∇u ),

y solo cambia quién es b, la "conductancia":

    armónico y calor   b = 1
    Perona–Malik       b = c(|∇u|²) = 1 / (1 + |∇u|²/K²)
    variación total    b = 1 / sqrt(ε² + |∇u|²)

Por eso basta UNA rutina que, dadas las conductancias b_pq en cada arista
entre dos píxeles vecinos p y q, arme la matriz del operador. Con b = 1 se
obtiene el laplaciano de cinco puntos.

La fórmula discreta (ecuación VI.2) es

    div(b ∇u)(p)  ≈  (1/h²) · Σ_{q vecino de p}  b_pq · (u_q − u_p).

Los píxeles de la máscara son incógnitas y los demás son datos. Cuando el
vecino q es un dato, el término b_pq·u_q es conocido y pasa al lado derecho.
Así se impone la condición de Dirichlet del inpainting. El resultado es un
sistema

    A · x = rhs,

donde x son los valores en los píxeles de la máscara. A es simétrica, y si
b > 0 y cada pedazo de la máscara toca algún píxel conocido, es definida
positiva (por eso se puede factorizar con seguridad).

Convenciones que se usan en todo el código
------------------------------------------
- La imagen es un arreglo 2D `u` de forma (filas, columnas), con
  intensidades entre 0 y 1.
- La máscara `D` es un arreglo booleano de la misma forma.
  True  = píxel dañado (incógnita).  False = píxel conocido (dato).
- El paso de la malla es h. En imágenes h = 1, es decir, las distancias se
  miden en píxeles. En las pruebas de convergencia se usa h < 1.
- En el borde de la imagen se repite el último píxel (condición de Neumann),
  aunque en la práctica las máscaras nunca tocan el borde.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp


class Malla:
    """Numeración de las incógnitas de una máscara y armado del sistema.

    Uso típico:

        malla = Malla(mascara)
        A, rhs = malla.ensamblar(imagen)          # b = 1, laplaciano
        x = resolver(A, rhs)                       # cualquier método
        u = malla.a_imagen(x, imagen)              # imagen reconstruida

    Atributos importantes
    ---------------------
    D       : la máscara (booleana).
    n       : número de incógnitas (píxeles de la máscara).
    filas, cols : coordenadas de cada incógnita, en el orden en que aparecen
              en el vector x.
    indice  : arreglo del tamaño de la imagen. indice[i, j] es la posición de
              ese píxel en x, o -1 si el píxel es un dato.
    """

    def __init__(self, mascara: np.ndarray, h: float = 1.0):
        D = np.asarray(mascara, dtype=bool)

        # Revisiones básicas: la máscara tiene que ser 2D, no vacía, y debe
        # quedar al menos un píxel conocido (si no, no hay dato de frontera).
        if D.ndim != 2:
            raise ValueError("La máscara debe ser un arreglo 2D.")
        if not D.any():
            raise ValueError("La máscara está vacía.")
        if D.all():
            raise ValueError("La máscara cubre toda la imagen, no hay datos.")

        self.D = D
        self.h = float(h)
        self.forma = D.shape

        # Se numeran las incógnitas de 0 a n-1, recorriendo la imagen por
        # filas. `indice` guarda esa numeración y vale -1 en los datos.
        self.indice = -np.ones(D.shape, dtype=np.int64)
        self.filas, self.cols = np.nonzero(D)
        self.n = self.filas.size
        self.indice[self.filas, self.cols] = np.arange(self.n)

        # Las aristas que importan se calculan una sola vez.
        self._aristas = self._construir_aristas()

    def _construir_aristas(self):
        """Lista de aristas (p, q) con al menos un extremo en la máscara.

        Una arista une dos píxeles vecinos. Solo interesan las que tocan la
        máscara, porque las que unen dos datos no aparecen en ninguna
        ecuación.

        Devuelve dos pares de arreglos:
            (hi, hj): aristas horizontales, de (hi, hj) a (hi, hj + 1)
            (vi, vj): aristas verticales,   de (vi, vj) a (vi + 1, vj)
        """
        D = self.D
        # horizontales: el píxel (i, j) o su vecino de la derecha está en D
        hi, hj = np.nonzero(D[:, :-1] | D[:, 1:])
        # verticales: el píxel (i, j) o su vecino de abajo está en D
        vi, vj = np.nonzero(D[:-1, :] | D[1:, :])
        return (hi, hj), (vi, vj)

    # ------------------------------------------------------------------
    #  Paso entre "imagen completa" y "vector de incógnitas"
    # ------------------------------------------------------------------
    def a_vector(self, u: np.ndarray) -> np.ndarray:
        """Extrae de la imagen u los valores en los píxeles de la máscara."""
        return u[self.filas, self.cols].copy()

    def a_imagen(self, x: np.ndarray, base: np.ndarray) -> np.ndarray:
        """Copia la imagen `base` y escribe el vector x dentro de la máscara."""
        u = np.array(base, dtype=float, copy=True)
        u[self.filas, self.cols] = x
        return u

    # ------------------------------------------------------------------
    #  El corazón del archivo: armar A y rhs
    # ------------------------------------------------------------------
    def ensamblar(self, u: np.ndarray, cond_h=None, cond_v=None):
        """Arma la matriz A y el lado derecho rhs de div(b ∇u).

        Parámetros
        ----------
        u : imagen completa. Solo se leen sus valores CONOCIDOS (fuera de la
            máscara), que son los que pasan al lado derecho.
        cond_h, cond_v : conductancias b_pq en las aristas horizontales y
            verticales, en el mismo orden que `self._aristas`. Si se omiten,
            b = 1 y el resultado es el laplaciano de cinco puntos.

        Devuelve
        --------
        A   : matriz dispersa n x n, simétrica, con
              (A x)_p = (1/h²) Σ_q b_pq (x_p − x_q)   (q incógnita)
        rhs : vector de largo n, con
              rhs_p   = (1/h²) Σ_q b_pq u_q           (q dato)

        De modo que, en los píxeles de la máscara,
              div(b ∇u) = rhs − A x.
        El problema estacionario div(b ∇u) = 0 es entonces A x = rhs.
        """
        (hi, hj), (vi, vj) = self._aristas
        if cond_h is None:
            cond_h = np.ones(hi.size)
        if cond_v is None:
            cond_v = np.ones(vi.size)

        # Se juntan todas las aristas en una sola lista. Para cada una:
        #   p, q   = índice de cada extremo en el vector x (o -1 si es dato)
        #   up, uq = valor de la imagen en cada extremo
        #   b      = conductancia dividida entre h²
        p = np.concatenate([self.indice[hi, hj], self.indice[vi, vj]])
        q = np.concatenate([self.indice[hi, hj + 1], self.indice[vi + 1, vj]])
        up = np.concatenate([u[hi, hj], u[vi, vj]])
        uq = np.concatenate([u[hi, hj + 1], u[vi + 1, vj]])
        b = np.concatenate([cond_h, cond_v]) / self.h**2

        # La matriz se arma en formato "coordenadas": tres listas con la fila,
        # la columna y el valor de cada entrada. Si una entrada aparece varias
        # veces, al convertir a matriz dispersa los valores se suman.
        filas, cols, vals = [], [], []
        rhs = np.zeros(self.n)

        # Cada arista p–q aporta b_pq (u_p − u_q) a la ecuación de p y
        # b_pq (u_q − u_p) a la de q. Se separan los casos según quién es
        # incógnita.

        # (1) p es incógnita: +b en la diagonal de la fila p
        mp = p >= 0
        filas.append(p[mp]); cols.append(p[mp]); vals.append(b[mp])
        # (2) q es incógnita: +b en la diagonal de la fila q
        mq = q >= 0
        filas.append(q[mq]); cols.append(q[mq]); vals.append(b[mq])
        # (3) los dos son incógnitas: −b fuera de la diagonal, en (p, q) y en
        #     (q, p). Por eso A es simétrica.
        mpq = mp & mq
        filas.append(p[mpq]); cols.append(q[mpq]); vals.append(-b[mpq])
        filas.append(q[mpq]); cols.append(p[mpq]); vals.append(-b[mpq])
        # (4) uno es dato: su valor pasa al lado derecho de la ecuación del
        #     otro. Aquí es donde entra la condición de Dirichlet.
        solo_p = mp & ~mq
        np.add.at(rhs, p[solo_p], b[solo_p] * uq[solo_p])
        solo_q = mq & ~mp
        np.add.at(rhs, q[solo_q], b[solo_q] * up[solo_q])

        A = sp.csc_matrix(
            (np.concatenate(vals), (np.concatenate(filas), np.concatenate(cols))),
            shape=(self.n, self.n),
        )
        return A, rhs

    # ------------------------------------------------------------------
    #  Gradiente en las aristas (para los modelos no lineales)
    # ------------------------------------------------------------------
    def gradiente_en_aristas(self, u: np.ndarray):
        """|∇u|² en el punto medio de cada arista (ecuación VI.3).

        Perona–Malik y la variación total necesitan |∇u| para calcular la
        conductancia de cada arista. En una arista horizontal entre (i, j) y
        (i, j+1):
            - la derivada en x es la diferencia a través de la arista,
            - la derivada en y es el promedio de las diferencias centradas en
              los dos extremos.
        En las aristas verticales se intercambian los papeles. Las dos
        aproximaciones son de segundo orden en el punto medio.

        Devuelve (|∇u|² en las horizontales, |∇u|² en las verticales).
        """
        (hi, hj), (vi, vj) = self._aristas
        h = self.h
        # Se agrega un marco de un píxel repitiendo el borde, para que las
        # diferencias centradas no se salgan de la imagen.
        # Con este marco, U[i+1, j+1] = u[i, j].
        U = np.pad(u, 1, mode="edge")

        # aristas horizontales
        ux = (U[hi + 1, hj + 2] - U[hi + 1, hj + 1]) / h
        uy = (U[hi + 2, hj + 1] - U[hi, hj + 1]
              + U[hi + 2, hj + 2] - U[hi, hj + 2]) / (4 * h)
        g2_h = ux**2 + uy**2

        # aristas verticales
        uy = (U[vi + 2, vj + 1] - U[vi + 1, vj + 1]) / h
        ux = (U[vi + 1, vj + 2] - U[vi + 1, vj]
              + U[vi + 2, vj + 2] - U[vi + 2, vj]) / (4 * h)
        g2_v = ux**2 + uy**2
        return g2_h, g2_v

    # ------------------------------------------------------------------
    def promedio_en_aristas(self, campo: np.ndarray):
        """Promedio de un campo de la imagen en los dos extremos de cada arista.

        Se usa para llevar el campo ρ (definido en los píxeles) a las aristas,
        donde viven las conductancias.
        """
        (hi, hj), (vi, vj) = self._aristas
        return (0.5 * (campo[hi, hj] + campo[hi, hj + 1]),
                0.5 * (campo[vi, vj] + campo[vi + 1, vj]))
