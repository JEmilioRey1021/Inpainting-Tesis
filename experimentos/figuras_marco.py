"""
Figuras explicativas de los capítulos I a VI.

    python -m experimentos.figuras_marco            # todas
    python -m experimentos.figuras_marco mapeo sc   # solo algunas

Estas figuras no miden nada nuevo. Sirven para que quien lee la tesis VEA los
objetos de los que hablan las fórmulas: el mapeo conforme, las prevértices, la
aglomeración, el factor conforme, el polígono que sale de la máscara, etc.
Todas se calculan con el mismo código de la biblioteca `inpainting`, así que
lo que se dibuja es exactamente lo que usan los experimentos.

Cada función `figura_*` guarda un PDF en resultados/figuras_marco/ con el
nombre que usa la tesis en \\includegraphics.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, Polygon, Rectangle
from scipy import ndimage as ndi
from skimage import data, draw, transform
from skimage.measure import approximate_polygon, find_contours

from inpainting import MapeoSC, RutaConforme, SolverArmonico, \
    variacion_total_estacionaria
from experimentos.banco import imagenes, manchas, raya, texto

SALIDA = os.path.join(os.path.dirname(__file__), "..", "resultados",
                      "figuras_marco")
os.makedirs(SALIDA, exist_ok=True)

# ----------------------------------------------------------------------
#  Estilo común: letra con serifa parecida a la de la tesis, tamaños pensados
#  para una figura de 15 cm de ancho, y dos colores fijos para las dos rutas
#  (los mismos de las figuras del capítulo VII).
# ----------------------------------------------------------------------
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["TeX Gyre Termes", "Times New Roman", "STIXGeneral",
                   "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 9,
    "axes.titlesize": 9,
    "axes.labelsize": 9,
    "legend.fontsize": 8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "axes.linewidth": 0.6,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
})
AZUL = "#1f77b4"      # ruta directa
ROJO = "#d62728"      # ruta conforme
GRIS = "#555555"      # texto y elementos neutros
ANCHO = 6.3           # pulgadas, unos 16 cm


def guardar(fig, nombre):
    ruta = os.path.join(SALIDA, nombre + ".pdf")
    fig.savefig(ruta)
    plt.close(fig)
    print("   guardada", ruta)


def flecha(fig, xy0, xy1, texto="", color=GRIS, dy=0.012):
    """Flecha en coordenadas de la figura (0 a 1), con una etiqueta encima."""
    fig.add_artist(FancyArrowPatch(xy0, xy1, transform=fig.transFigure,
                                   arrowstyle="-|>", mutation_scale=11,
                                   lw=1.0, color=color))
    if texto:
        fig.text(0.5 * (xy0[0] + xy1[0]), 0.5 * (xy0[1] + xy1[1]) + dy, texto,
                 ha="center", va="bottom", color=color, fontsize=8)


def sin_ejes(ax):
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


# Forma de L que se usa en varias figuras (la misma de las pruebas).
L_FORMA = np.array([0, 2, 2 + 1j, 1 + 1j, 1 + 2j, 2j])


def mascara_ejemplo(N=256, centro=(100, 128), radio=22):
    """Una mancha irregular, de tres lóbulos, fácil de ver en una figura."""
    y, x = np.mgrid[0:N, 0:N].astype(float)
    f0, c0 = centro
    r, th = np.hypot(x - c0, y - f0), np.arctan2(y - f0, x - c0)
    return r < radio * (1 + 0.25 * np.cos(3 * th) + 0.1 * np.sin(2 * th))


def camarografo(N=256):
    return transform.resize(data.camera().astype(float) / 255, (N, N),
                            anti_aliasing=True)


# ======================================================================
#  I.1  Ejemplo motivador
# ======================================================================
def figura_ejemplo():
    """Original, imagen con texto encima y dos reconstrucciones directas."""
    ref = camarografo()
    D = texto()
    dato = np.where(D, 1.0, ref)                  # el texto se ve blanco
    u_arm = SolverArmonico(D).resolver(np.where(D, 0, ref)).u
    u_tv = variacion_total_estacionaria(np.where(D, 0, ref), D, eps=1e-2,
                                        tol=1e-5).u
    fig, ax = plt.subplots(1, 4, figsize=(ANCHO, 1.75))
    for a, im, t in zip(ax, [ref, dato, u_arm, u_tv],
                        ["(a) Imagen original", "(b) Imagen dañada",
                         "(c) Reconstrucción armónica",
                         "(d) Variación total"]):
        a.imshow(im, cmap="gray", vmin=0, vmax=1)
        a.set_title(t); sin_ejes(a)
    guardar(fig, "intro-ejemplo")


# ======================================================================
#  I.2  Esquema de las dos rutas
# ======================================================================
def figura_rutas():
    """Las dos rutas sobre una misma mancha, con flechas entre los pasos."""
    ref = camarografo()
    # Una mancha sobre el abrigo del camarógrafo. Es del tamaño en que el
    # inpainting por EDP funciona bien; en huecos mucho más grandes sobre
    # zonas con detalle, ningún modelo local puede inventar lo que falta.
    centro = (130, 100)
    D = mascara_ejemplo(centro=centro, radio=13)
    dato = np.where(D, 0.0, ref)
    u_dir = SolverArmonico(D).resolver(dato).u
    rc = RutaConforme(D)
    u_conf = rc.resolver(dato).u
    c = rc.componentes[0]

    # recorte de 60 x 60 píxeles alrededor de la mancha
    f0, c0 = centro[0] - 30, centro[1] - 30
    f1, c1 = f0 + 60, c0 + 60
    ext = [c0 - 0.5, c1 - 0.5, f1 - 0.5, f0 - 0.5]
    rec = lambda im: im[f0:f1, c0:c1]
    danada = np.where(D, np.nan, ref)
    gris_mancha = plt.get_cmap("gray").copy()
    gris_mancha.set_bad("#f2c7c7")          # la máscara se pinta rosada

    # Solución en el disco: la misma serie de Fourier que usa la ruta
    # conforme, evaluada en una malla del disco para poder dibujarla.
    G = rc._dato_frontera(dato, c)
    cf = rc.coeficientes(G, c.tq, c.wq, rc.M // 2 - 1)
    s = np.linspace(-1, 1, 301)
    S, T = np.meshgrid(s, s)
    W = S + 1j * T
    V = np.full(W.shape, np.nan)
    dentro = np.abs(W) < 0.995
    V[dentro] = rc.serie(cf, W[dentro])
    blanco = plt.get_cmap("gray").copy(); blanco.set_bad("white")

    fig = plt.figure(figsize=(ANCHO, 3.4))
    # posiciones [izquierda, abajo, ancho, alto] en fracciones de la figura
    a_dano = fig.add_axes([0.00, 0.30, 0.19, 0.38])
    a_dir = fig.add_axes([0.80, 0.58, 0.19, 0.38])
    a_pol = fig.add_axes([0.27, 0.06, 0.19, 0.38])
    a_dis = fig.add_axes([0.535, 0.06, 0.19, 0.38])
    a_conf = fig.add_axes([0.80, 0.06, 0.19, 0.38])

    a_dano.imshow(rec(danada), cmap=gris_mancha, vmin=0, vmax=1, extent=ext)
    a_dano.set_xlabel("Imagen dañada")
    a_dir.imshow(rec(u_dir), cmap="gray", vmin=0, vmax=1, extent=ext)
    a_dir.set_xlabel("Reconstrucción directa", color=AZUL)
    a_conf.imshow(rec(u_conf), cmap="gray", vmin=0, vmax=1, extent=ext)
    a_conf.set_xlabel("Reconstrucción conforme", color=ROJO)

    a_pol.imshow(rec(danada), cmap=gris_mancha, vmin=0, vmax=1, extent=ext)
    z = np.r_[c.mapa.z, c.mapa.z[:1]]
    a_pol.plot(z.real, z.imag, "-o", color=ROJO, lw=1.1, ms=2)
    a_pol.plot(c.mapa.zc.real, c.mapa.zc.imag, "+", ms=7, color=ROJO, mew=1.2)
    a_pol.set_xlabel("Polígono y dato en $\\partial D$")

    a_dis.imshow(V, cmap=blanco, vmin=0, vmax=1, extent=[-1, 1, 1, -1])
    t = np.linspace(0, 2 * np.pi, 500)
    Gt = np.interp(t, np.r_[c.tq[-1] - 2 * np.pi, c.tq, c.tq[0] + 2 * np.pi],
                   np.r_[G[-1], G, G[0]])
    # el dato trasplantado G se dibuja como un anillo alrededor del disco
    a_dis.scatter(1.06 * np.cos(t), 1.06 * np.sin(t), c=Gt, cmap="gray",
                  vmin=0, vmax=1, s=9, edgecolors="none")
    a_dis.set_xlim(-1.15, 1.15); a_dis.set_ylim(1.15, -1.15)
    a_dis.set_xlabel("Poisson en el disco")
    for a in (a_dano, a_dir, a_pol, a_dis, a_conf):
        a.set_xticks([]); a.set_yticks([]); a.set_aspect("equal")
    for a in (a_dis,):
        for sp in a.spines.values():
            sp.set_visible(False)

    flecha(fig, (0.20, 0.60), (0.79, 0.77), "", AZUL)
    fig.text(0.47, 0.73, "Ruta directa: se resuelve en los píxeles de la máscara",
             color=AZUL, ha="center", fontsize=9, rotation=11)
    flecha(fig, (0.20, 0.38), (0.265, 0.30), "", ROJO)
    fig.text(0.215, 0.43, "Ruta conforme", color=ROJO, ha="left", fontsize=9)
    flecha(fig, (0.465, 0.25), (0.53, 0.25), "$\\varphi$", ROJO)
    flecha(fig, (0.73, 0.25), (0.795, 0.25), "$\\psi$", ROJO)
    guardar(fig, "esquema-rutas")


# ======================================================================
#  IV.2  Un mapeo conforme visto
# ======================================================================
def malla_polar(mapa, radios=(0.3, 0.5, 0.7, 0.85, 0.95), n_rayos=16):
    """Imágenes por psi de circunferencias |w| = r y de rayos arg w = cte."""
    circ = []
    t = np.linspace(0, 2 * np.pi, 400)
    for r in radios:
        circ.append((r, mapa.psi(r * np.exp(1j * t))))
    rayos = []
    s = np.linspace(0, 0.97, 120)
    for k in range(n_rayos):
        rayos.append(mapa.psi(s * np.exp(2j * np.pi * k / n_rayos)))
    return circ, rayos


def figura_mapeo():
    """La malla polar del disco y su imagen en una L y en una mancha real."""
    m_L = MapeoSC(L_FORMA, 0.5 + 0.5j)
    rc = RutaConforme(mascara_ejemplo())
    m_M = rc.componentes[0].mapa
    colores = plt.get_cmap("viridis")(np.linspace(0.05, 0.9, 5))

    fig, ax = plt.subplots(1, 3, figsize=(ANCHO, 2.25))
    t = np.linspace(0, 2 * np.pi, 400)
    for i, r in enumerate((0.3, 0.5, 0.7, 0.85, 0.95)):
        ax[0].plot(r * np.cos(t), r * np.sin(t), color=colores[i], lw=0.9)
    for k in range(16):
        a = 2 * np.pi * k / 16
        ax[0].plot([0, 0.97 * np.cos(a)], [0, 0.97 * np.sin(a)], color=GRIS,
                   lw=0.4)
    ax[0].add_patch(Circle((0, 0), 1, fill=False, ec="k", lw=1))
    ax[0].set_xlim(-1.1, 1.1); ax[0].set_ylim(-1.1, 1.1)
    ax[0].set_title("(a) Disco unitario $\\mathbb{D}$")

    for a, m, tit in [(ax[1], m_L, "(b) Imagen por $\\psi$ en una L"),
                      (ax[2], m_M, "(c) Imagen por $\\psi$ en una mancha")]:
        circ, rayos = malla_polar(m)
        for (r, zc), col in zip(circ, colores):
            a.plot(zc.real, zc.imag, color=col, lw=0.9)
        for zr in rayos:
            a.plot(zr.real, zr.imag, color=GRIS, lw=0.4)
        z = np.r_[m.z, m.z[:1]]
        a.plot(z.real, z.imag, "k", lw=1)
        a.plot(m.zc.real, m.zc.imag, "o", ms=2.5, color="k")
        a.set_title(tit)
    ax[2].invert_yaxis()           # la mancha está en coordenadas de imagen
    for a in ax:
        a.set_aspect("equal"); sin_ejes(a)
    guardar(fig, "mapeo-conforme")


# ======================================================================
#  IV.4  Schwarz–Christoffel: vértices y prevértices
# ======================================================================
def figura_sc():
    """Polígono en L con sus ángulos y las prevértices en el círculo."""
    m = MapeoSC(L_FORMA, 0.5 + 0.5j)
    colores = plt.get_cmap("tab10")(np.arange(m.n))
    fig, ax = plt.subplots(1, 2, figsize=(ANCHO * 0.82, 2.6))

    # (a) el disco con las prevértices
    t = np.linspace(0, 2 * np.pi, 400)
    ax[0].plot(np.cos(t), np.sin(t), "k", lw=1)
    # Algunas prevértices quedan muy juntas (es la aglomeración, que se ve ya
    # en una L). Para que las etiquetas no se encimen, se separan sus ángulos
    # a por lo menos 0.42 rad y se unen a su punto con una línea fina.
    ang = np.angle(m.w)
    orden = np.argsort(ang)
    lab = ang[orden].copy()
    for _ in range(200):
        for i in range(1, len(lab)):
            if lab[i] - lab[i - 1] < 0.42:
                medio = 0.5 * (lab[i] + lab[i - 1])
                lab[i - 1], lab[i] = medio - 0.21, medio + 0.21
    ang_lab = np.empty_like(ang); ang_lab[orden] = lab
    for k in range(m.n):
        w = m.w[k]
        e = np.exp(1j * ang_lab[k])
        ax[0].plot([w.real, 1.12 * e.real], [w.imag, 1.12 * e.imag],
                   color=colores[k], lw=0.5)
        ax[0].plot(w.real, w.imag, "o", ms=5, color=colores[k], zorder=3)
        ax[0].text(1.24 * e.real, 1.24 * e.imag, f"$w_{{{k + 1}}}$",
                   ha="center", va="center", color=colores[k])
    ax[0].plot(0, 0, "+", color="k", ms=6)
    ax[0].text(0.06, 0.06, "$0$", fontsize=8)
    ax[0].set_xlim(-1.35, 1.35); ax[0].set_ylim(-1.35, 1.35)
    ax[0].set_title("(a) Prevértices $w_k$ en $\\partial\\mathbb{D}$")

    # (b) el polígono con los vértices y los ángulos interiores
    z = np.r_[m.z, m.z[:1]]
    ax[1].fill(z.real, z.imag, color="#eeeeee")
    ax[1].plot(z.real, z.imag, "k", lw=1)
    for k in range(m.n):
        zk = m.z[k]
        ax[1].plot(zk.real, zk.imag, "o", ms=6, color=colores[k], zorder=3)
        # dirección hacia afuera del polígono en el vértice: el polígono va en
        # sentido antihorario, así que el interior queda a la izquierda de la
        # dirección de avance
        t_in = zk - m.z[k - 1]
        t_out = m.z[(k + 1) % m.n] - zk
        d = -1j * (t_in / abs(t_in) + t_out / abs(t_out))
        ax[1].text(zk.real + 0.17 * d.real / abs(d),
                   zk.imag + 0.17 * d.imag / abs(d),
                   f"$z_{{{k + 1}}}$", ha="center", va="center",
                   color=colores[k])
        # ángulo interior escrito junto al vértice, hacia adentro
        a = m.alpha[k]
        txt = "$\\pi/2$" if abs(a - 0.5) < 1e-9 else "$3\\pi/2$"
        ax[1].text(zk.real - 0.2 * d.real / abs(d),
                   zk.imag - 0.2 * d.imag / abs(d), txt, fontsize=7,
                   ha="center", va="center", color=GRIS)
    ax[1].plot(m.zc.real, m.zc.imag, "+", color="k", ms=6)
    ax[1].text(m.zc.real + 0.05, m.zc.imag - 0.13, "$\\psi(0)$", fontsize=8)
    ax[1].set_xlim(-0.35, 2.35); ax[1].set_ylim(-0.35, 2.35)
    ax[1].set_title("(b) Vértices $z_k=\\psi(w_k)$ y ángulos $\\alpha_k$")
    for a in ax:
        a.set_aspect("equal"); sin_ejes(a)
    flecha(fig, (0.47, 0.5), (0.53, 0.5), "$\\psi$")
    guardar(fig, "schwarz-christoffel")


# ======================================================================
#  IV.5  Aglomeración
# ======================================================================
def figura_aglomeracion():
    """Prevértices de rectángulos alargados y su separación mínima."""
    fig = plt.figure(figsize=(ANCHO, 2.3))
    Ls_dib = [1, 3, 6]
    for i, L in enumerate(Ls_dib):
        a = fig.add_axes([0.0 + 0.16 * i, 0.08, 0.15, 0.78])
        m = MapeoSC(np.array([0, L, L + 1j, 1j]), L / 2 + 0.5j)
        t = np.linspace(0, 2 * np.pi, 400)
        a.plot(np.cos(t), np.sin(t), "k", lw=0.8)
        a.plot(m.w.real, m.w.imag, "o", ms=4, color=ROJO, zorder=3)
        # el rectángulo, reducido, dentro del disco como referencia
        esc = 0.9 / max(L, 1)
        rz = (np.array([0, L, L + 1j, 1j, 0]) - (L / 2 + 0.5j)) * esc
        a.plot(rz.real, rz.imag, color=GRIS, lw=0.8)
        a.set_title(f"$L={L}$")
        a.set_xlim(-1.15, 1.15); a.set_ylim(-1.15, 1.15)
        a.set_aspect("equal"); sin_ejes(a)
    # separación mínima contra L
    a = fig.add_axes([0.58, 0.2, 0.4, 0.66])
    Ls, sep = [], []
    for L in [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]:
        try:
            m = MapeoSC(np.array([0, L, L + 1j, 1j]), L / 2 + 0.5j)
            Ls.append(L); sep.append(m.separacion_min)
        except RuntimeError:
            pass
    Lc = np.linspace(1, 25, 60)
    a.semilogy(Lc, 8 * np.exp(-np.pi * Lc / 2), "--", color=GRIS, lw=0.9,
               label="$8e^{-\\pi L/2}$")
    a.semilogy(Ls, sep, "o", color=ROJO, ms=4, label="calculada")
    a.axhline(9e-16, color="k", lw=0.6)
    a.text(1.2, 2.2e-15, "espaciado de la doble precisión cerca de $2\\pi$",
           fontsize=7)
    a.set_xlabel("Razón de aspecto $L$")
    a.set_ylabel("Separación mínima")
    a.set_ylim(1e-17, 10); a.grid(alpha=0.3, which="major")
    a.legend(loc="upper right", frameon=False)
    guardar(fig, "aglomeracion")


# ======================================================================
#  IV.B  Isofotas y direcciones normal y tangencial
# ======================================================================
def figura_isofotas():
    """Curvas de nivel de una imagen con un borde curvo, y eta, xi en un punto."""
    s = np.linspace(-1, 1, 400)
    X, Y = np.meshgrid(s, s)
    # borde suave a lo largo de la curva y = 0.4 x^2 - 0.2
    u = 0.5 * (1 + np.tanh((Y - 0.4 * X**2 + 0.2) / 0.25))
    fig, ax = plt.subplots(figsize=(ANCHO * 0.45, 2.6))
    ax.imshow(u, cmap="gray", vmin=-0.6, vmax=1.4, extent=[-1, 1, -1, 1],
              origin="lower")
    ax.contour(X, Y, u, levels=np.linspace(0.1, 0.9, 5), colors=ROJO,
               linewidths=0.6)
    x0 = 0.15
    y0 = 0.4 * x0**2 - 0.2
    g = np.array([-0.8 * x0, 1.0]); g /= np.linalg.norm(g)    # dirección de ∇u
    xi = np.array([-g[1], g[0]])
    for v, nom, off in [(g, "$\\eta$", (0.03, 0.0)), (xi, "$\\xi$", (-0.04, -0.1))]:
        ax.annotate("", xy=(x0 + 0.45 * v[0], y0 + 0.45 * v[1]), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle="-|>", color=AZUL, lw=1.3))
        ax.text(x0 + 0.5 * v[0] + off[0], y0 + 0.5 * v[1] + off[1], nom,
                color=AZUL, fontsize=11)
    ax.plot(x0, y0, "o", color=AZUL, ms=3)
    ax.set_xlim(-1, 1); ax.set_ylim(-1, 1)
    sin_ejes(ax)
    guardar(fig, "isofotas")


# ======================================================================
#  V.F  Factor conforme y campo rho
# ======================================================================
def figura_factor():
    """Factor conforme |psi'(phi(z))|, normalizado, sobre una mancha y una raya.

    Se divide por su mediana lambda, de modo que el valor 1 (cero en escala
    logarítmica) es el "típico" de la región. El campo rho de la formulación
    del capítulo VI es exactamente el inverso de lo que se dibuja aquí.
    """
    D1 = mascara_ejemplo()
    D2 = raya(8, 103)
    fig, ax = plt.subplots(1, 2, figsize=(ANCHO * 0.8, 2.5),
                           gridspec_kw=dict(width_ratios=[1, 1.25]))
    norm = matplotlib.colors.TwoSlopeNorm(vmin=-3, vcenter=0, vmax=3)
    cmap = plt.get_cmap("RdBu_r").copy(); cmap.set_bad("white")
    for a, D, tit in [(ax[0], D1, "(a) Mancha"), (ax[1], D2, "(b) Raya, $L=8$")]:
        rc = RutaConforme(D)
        val = np.full(D.shape, np.nan)
        for cmp in rc.componentes:
            val[cmp.filas, cmp.cols] = np.log10(cmp.factor / np.median(cmp.factor))
        f, cc = np.nonzero(D)
        pad = 6
        f0, f1 = f.min() - pad, f.max() + pad + 1
        c0, c1 = cc.min() - pad, cc.max() + pad + 1
        im = a.imshow(val[f0:f1, c0:c1], cmap=cmap, norm=norm,
                      extent=[c0 - .5, c1 - .5, f1 - .5, f0 - .5])
        for cmp in rc.componentes:
            z = np.r_[cmp.mapa.z, cmp.mapa.z[:1]]
            a.plot(z.real, z.imag, color="k", lw=0.6)
            a.plot(cmp.mapa.zc.real, cmp.mapa.zc.imag, "+", color="k", ms=6)
        a.set_title(tit); sin_ejes(a); a.set_aspect("equal")
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cb.set_label("$\\log_{10}\\,(|\\psi'|/\\lambda)$")
    guardar(fig, "factor-conforme")


# ======================================================================
#  VI.A  Esténcil y conductancias
# ======================================================================
def figura_estencil():
    """Malla de píxeles, máscara, esténcil de 5 puntos y conductancias."""
    D = np.zeros((6, 7), bool)
    D[1:5, 2:5] = True; D[2:4, 1] = True; D[2, 5] = True
    fig, ax = plt.subplots(figsize=(ANCHO * 0.55, 2.9))
    for i in range(D.shape[0]):
        for j in range(D.shape[1]):
            col = "#f2c7c7" if D[i, j] else "#ffffff"
            ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fc=col, ec="#bbbbbb",
                                   lw=0.5))
            ax.plot(j, i, "o", ms=3.5, color=ROJO if D[i, j] else "k")
    p = (3, 3)                       # (columna, fila) del píxel central
    vec = [(4, 3), (2, 3), (3, 2), (3, 4)]
    for q in vec:
        ax.plot([p[0], q[0]], [p[1], q[1]], color=AZUL, lw=1.6)
        horizontal = q[1] == p[1]
        xm, ym = 0.3 * p[0] + 0.7 * q[0], 0.3 * p[1] + 0.7 * q[1]
        ax.text(xm, ym - 0.1, "$b_{pq}$", color=AZUL, fontsize=7,
                ha="center", va="bottom") if horizontal else \
            ax.text(xm + 0.1, ym, "$b_{pq}$", color=AZUL, fontsize=7,
                    ha="left", va="center")
    ax.plot(*p, "o", ms=6, color=AZUL)
    ax.text(p[0] - 0.12, p[1] + 0.12, "$p$", color=AZUL, fontsize=10,
            ha="right", va="top")
    # un píxel de la máscara junto a uno conocido: el dato entra al lado derecho
    ax.plot([1, 0], [2, 2], color=GRIS, lw=1.6, ls="--")
    ax.text(-0.45, 1.6, "dato", color=GRIS, fontsize=8)
    ax.set_xlim(-0.6, 6.6); ax.set_ylim(5.6, -0.6)
    ax.set_aspect("equal"); sin_ejes(ax)
    guardar(fig, "estencil")


# ======================================================================
#  VI.C.1  Del píxel al polígono
# ======================================================================
def figura_poligono():
    """Máscara, anillo de datos, curva de nivel y polígono simplificado."""
    D = np.zeros((40, 40), bool)
    rr, cc = draw.ellipse(20, 19, 9, 13, shape=D.shape, rotation=0.5)
    D[rr, cc] = True
    R = ndi.binary_dilation(D, structure=np.ones((3, 3)))
    anillo = R & ~D
    cont = max(find_contours(np.pad(R, 1).astype(float), 0.9), key=len) - 1
    pol = approximate_polygon(cont, tolerance=0.8)
    fig, ax = plt.subplots(1, 3, figsize=(ANCHO, 2.35))
    for k, a in enumerate(ax):
        img = np.zeros(D.shape + (3,)) + 1
        img[anillo] = (0.82, 0.88, 0.96)
        img[D] = (0.95, 0.78, 0.78)
        a.imshow(img, extent=[-0.5, 39.5, 39.5, -0.5])
        a.set_xlim(4, 34); a.set_ylim(33, 6)
        if k >= 1:
            a.plot(cont[:, 1], cont[:, 0], color=GRIS if k == 2 else ROJO,
                   lw=0.6 if k == 2 else 0.9)
        if k == 2:
            a.plot(pol[:, 1], pol[:, 0], "-o", color=ROJO, lw=1.1, ms=2.5)
        sin_ejes(a); a.set_aspect("equal")
    ax[0].set_title("(a) Máscara y anillo de datos")
    ax[1].set_title(f"(b) Curva de nivel 0.9 ({len(cont)} vért.)")
    ax[2].set_title(f"(c) Douglas–Peucker ({len(pol) - 1} vért.)")
    guardar(fig, "poligono")


# ======================================================================
#  VI.D  Banco de pruebas
# ======================================================================
def figura_banco():
    """Las cinco imágenes con una máscara de cada familia en rojo."""
    imgs = imagenes()
    filas = [("Manchas", lambda i: manchas(i)),
             ("Raya, $L=8$", lambda i: raya(8, 100 + i)),
             ("Texto", lambda i: texto())]
    fig, ax = plt.subplots(3, 5, figsize=(ANCHO, 3.95))
    for j, (nom, ref) in enumerate(imgs.items()):
        for i, (fam, fn) in enumerate(filas):
            D = fn(j)
            rgb = np.dstack([ref] * 3)
            rgb[D] = (0.84, 0.15, 0.16)
            ax[i, j].imshow(rgb)
            sin_ejes(ax[i, j])
            if i == 0:
                ax[i, j].set_title(nom)
            if j == 0:
                ax[i, j].set_ylabel(fam)
    fig.subplots_adjust(wspace=0.04, hspace=0.04)
    guardar(fig, "banco")


FIGURAS = {"ejemplo": figura_ejemplo, "rutas": figura_rutas,
           "mapeo": figura_mapeo, "sc": figura_sc,
           "aglomeracion": figura_aglomeracion, "isofotas": figura_isofotas,
           "factor": figura_factor, "estencil": figura_estencil,
           "poligono": figura_poligono, "banco": figura_banco}


if __name__ == "__main__":
    pedidas = sys.argv[1:] or list(FIGURAS)
    for nombre in pedidas:
        print(nombre)
        FIGURAS[nombre]()
