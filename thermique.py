#!/usr/bin/env python3
"""Indice thermique, geometrie des panneaux et mesures des anomalies.

1. Palettes : chaque couleur devient sa position t dans [0, 1] sur la palette (0 = froid, 1 = chaud).
   t est relatif a l'image (echelle choisie par la camera) : ce ne sont jamais des degres.
2. Grille des cellules : taille de cellule p par autocorrelation des joints, masque des modules.
3. Mesures d'une anomalie : contraste z, etendue en cellules, position, severite relative.
4. analyze_image() : enchaine le tout ; utilise par methode_maths.py et par l'application.
"""
from functools import lru_cache

import matplotlib
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from skimage import measure
from skimage.draw import line as draw_line


# =========================================================================== 1. palettes et indice t
def _iron_approx():
    """Approximation de la palette 'iron' (FLIR) par interpolation de points de controle."""
    pts = np.array([[0, 0, 0], [40, 0, 90], [120, 0, 150], [200, 30, 90], [240, 90, 20],
                    [255, 170, 0], [255, 230, 80], [255, 255, 255]], float)
    x = np.linspace(0, 1, len(pts))
    t = np.linspace(0, 1, 256)
    return np.stack([np.interp(t, x, pts[:, k]) for k in range(3)], axis=1)


def palette_lut(name):
    """Table 256 x 3 (RGB 0-255), du froid au chaud."""
    if name == "iron_approx":
        return _iron_approx()
    return matplotlib.colormaps[name](np.linspace(0, 1, 256))[:, :3] * 255


DEFAULT_CANDIDATES = ("inferno", "magma", "plasma", "iron_approx", "hot", "jet", "turbo", "rainbow")
_BITS = 6                     # cube RGB quantifie en 64 x 64 x 64 (erreur <= 2 niveaux par canal)
_STEP = 256 // (1 << _BITS)


@lru_cache(maxsize=None)
def _inverse_table(name):
    """Pour chaque cellule du cube RGB quantifie : indice de palette le plus proche et distance."""
    lut = palette_lut(name)
    tree = cKDTree(lut)
    c = np.arange(1 << _BITS) * _STEP + _STEP / 2
    grid = np.stack(np.meshgrid(c, c, c, indexing="ij"), -1).reshape(-1, 3)
    d, idx = tree.query(grid)
    side = 1 << _BITS
    return idx.reshape(side, side, side).astype(np.uint8), d.reshape(side, side, side).astype(np.float32)


@lru_cache(maxsize=None)
def _tree(name):
    return cKDTree(palette_lut(name))


def choose_palette(rgb, candidates=DEFAULT_CANDIDATES, n=4000, seed=0):
    """Palette dont la courbe passe le plus pres des couleurs de l'image. Retourne (nom, distance moyenne, toutes)."""
    flat = rgb.reshape(-1, 3)
    rng = np.random.default_rng(seed)
    s = flat[rng.choice(len(flat), size=min(n, len(flat)), replace=False)].astype(float)
    d = {c: float(_tree(c).query(s)[0].mean()) for c in candidates}
    best = min(d, key=d.get)
    return best, d[best], d


def invert_palette(rgb, name, max_dist=30.0, fill=True):
    """RGB -> (t dans [0, 1], distance a la palette, pixels fiables).

    Un pixel est fiable si sa couleur est a moins de max_dist de la palette ; les autres prennent
    la valeur du pixel fiable le plus proche."""
    q = (rgb >> (8 - _BITS)).astype(np.intp)
    idx_tab, d_tab = _inverse_table(name)
    idx = idx_tab[q[..., 0], q[..., 1], q[..., 2]]
    dist = d_tab[q[..., 0], q[..., 1], q[..., 2]]
    t = idx.astype(np.float32) / 255.0
    conf = (dist <= max_dist) & ~padding_mask(rgb)
    if fill and (~conf).any() and conf.any():
        _, (ii, jj) = ndi.distance_transform_edt(~conf, return_indices=True)
        t = t[ii, jj]
    return t, dist, conf


def padding_mask(rgb, dark=6, min_area_frac=0.005, min_solidity=0.9):
    """Bords noirs ajoutes par une rotation (augmentation Roboflow), exclus de tous les calculs.

    On les reconnait a trois criteres : zone quasi noire, convexe, et touchant le bord de l'image.
    Une vraie zone froide (noire en inferno) est rarement convexe et collee au bord."""
    d = rgb.max(-1) <= dark
    if not d.any():
        return np.zeros(d.shape, bool)
    lab = measure.label(d)
    border = set(np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))) - {0}
    keep = np.zeros(lab.max() + 1, bool)
    for r in measure.regionprops(lab):
        keep[r.label] = (r.label in border and r.area >= min_area_frac * d.size and r.solidity >= min_solidity)
    return keep[lab]


def luminance(rgb):
    """Niveau de gris Y = 0,299 R + 0,587 G + 0,114 B, dans [0, 1]."""
    r = rgb.astype(np.float32) / 255.0
    return 0.299 * r[..., 0] + 0.587 * r[..., 1] + 0.114 * r[..., 2]


# ----------------------------------------------------------------------------- masque des modules (texture)
def local_std(x, win):
    """Ecart-type local sur une fenetre carree de cote win."""
    m = ndi.uniform_filter(x, win)
    m2 = ndi.uniform_filter(x * x, win)
    return np.sqrt(np.maximum(m2 - m * m, 0))


def segment_modules(t, conf=None, close=5, bright_open=15, smooth=2.0, win=15, min_area_frac=0.003,
                    min_solidity=0.75, grow=3):
    """Masque des modules par la texture -> (masque, texture, nombre de modules).

    1. fermeture 5 px (efface la grille) puis ouverture 15 px (efface les points chauds) ;
    2. k-means a 2 classes sur le niveau lisse et l'ecart-type local : la classe la moins texturee = modules ;
    3. ouverture, fermeture, remplissage des trous ; on garde les formes pleines (solidite >= 0,75) ;
    4. dilatation de 3 px pour inclure les anomalies situees sur le cadre.
    """
    from scipy.cluster.vq import kmeans2
    t = t.astype(np.float32)
    c = ndi.grey_opening(ndi.grey_closing(t, size=(close, close)), size=(bright_open, bright_open))
    tex = local_std(ndi.gaussian_filter(c, smooth), win)
    lvl = ndi.gaussian_filter(c, 4)
    valid = conf if conf is not None else np.ones(t.shape, bool)
    X = np.stack([(lvl - lvl.mean()) / (lvl.std() + 1e-9), (tex - tex.mean()) / (tex.std() + 1e-9)], -1).reshape(-1, 2)
    sample = X[valid.ravel()][::7]
    if len(sample) < 50:
        return np.zeros(t.shape, bool), tex, 0
    rng_state = np.random.get_state()
    np.random.seed(0)                                   # k-means reproductible, y compris avec un ancien scipy
    try:
        cen, _ = kmeans2(sample, 2, minit="++", seed=0)
    except TypeError:
        cen, _ = kmeans2(sample, 2, minit="++")
    np.random.set_state(rng_state)
    lab = ((X[:, None, :] - cen[None]) ** 2).sum(-1).argmin(1).reshape(t.shape)
    means = [tex[lab == k].mean() if (lab == k).any() else np.inf for k in (0, 1)]
    mask = (lab == int(np.argmin(means))) & valid
    mask = ndi.binary_opening(mask, np.ones((5, 5), bool))
    mask = ndi.binary_closing(mask, np.ones((7, 7), bool))
    mask = ndi.binary_fill_holes(mask)
    lab_cc = measure.label(mask)
    keep = np.zeros(lab_cc.max() + 1, bool)
    min_area = max(16, int(min_area_frac * t.size))
    for r in measure.regionprops(lab_cc):
        keep[r.label] = r.area >= min_area and r.solidity >= min_solidity
    mask = keep[lab_cc]
    if grow > 0 and mask.any():
        mask = ndi.binary_dilation(mask, np.ones((2 * grow + 1, 2 * grow + 1), bool)) & valid
        mask = ndi.binary_fill_holes(mask)
    return mask, tex, int(keep.sum())


# =========================================================================== 2. grille des cellules
def line_response(t, size=5):
    """Joints entre cellules (lignes sombres fines) : fermeture - image (chapeau haut-de-forme noir)."""
    t = t.astype(np.float32)
    return ndi.grey_closing(t, size=(size, size)) - t


def _autocorr(g, m, R):
    """Autocorrelation 2D de g sur la region m, decalages dans [-R, R]^2, valant 1 au decalage nul.

    Calcul par FFT (theoreme de Wiener-Khinchin), avec un bourrage de zeros a deux fois la taille pour
    eviter le repliement ; la division par l'autocorrelation de m corrige le nombre de pixels superposes."""
    g = (g - g[m > 0].mean()) * m
    h, w = g.shape
    H, W = 2 * h, 2 * w
    Fg = np.fft.rfft2(g, (H, W)); Fm = np.fft.rfft2(m, (H, W))
    ac = np.fft.fftshift(np.fft.irfft2(Fg * np.conj(Fg), (H, W)))
    am = np.fft.fftshift(np.fft.irfft2(Fm * np.conj(Fm), (H, W)))
    cy, cx = H // 2, W // 2
    sub = ac[cy - R:cy + R + 1, cx - R:cx + R + 1] / np.maximum(am[cy - R:cy + R + 1, cx - R:cx + R + 1], 1.0)
    return sub / max(sub[R, R], 1e-12)


def _ray(ac, R, theta_deg, rmax, width=1):
    """Profil de l'autocorrelation le long de la direction theta (moyenne sur +-width px de part et d'autre)."""
    th = np.deg2rad(theta_deg)
    r = np.arange(0, rmax + 1, dtype=float)
    ux, uy = np.cos(th), np.sin(th)
    prof = 0
    for o in range(-width, width + 1):
        xs = R + r * ux - o * uy
        ys = R + r * uy + o * ux
        prof = prof + ndi.map_coordinates(ac, [ys, xs], order=1, mode="nearest")
    return prof / (2 * width + 1)


def _first_peak(p, pmin, pmax, prom=0.02, rel=0.4):
    """Periode = premier pic net du profil entre pmin et pmax -> (periode, prominence).

    Un pic est net si sa hauteur au-dessus du creux qui le precede atteint `rel` fois celle du pic le plus
    marque : on ignore ainsi les petits lobes parasites sans sauter au double de la periode.
    La position est affinee au sous-pixel par interpolation parabolique."""
    p = ndi.uniform_filter1d(p, 3)
    cands = []
    for k in range(pmin, min(pmax, len(p) - 4) + 1):
        if p[k] >= p[k - 3:k + 4].max():
            s = p[k] - p[max(1, k // 2):k].min()
            if s > prom:
                cands.append((k, s))
    if not cands:
        return np.nan, 0.0
    best = max(s for _, s in cands)
    k, s = next((k, s) for k, s in cands if s >= rel * best)
    y0, y1, y2 = p[k - 1], p[k], p[k + 1]
    den = y0 - 2 * y1 + y2
    return float(k + (0.5 * (y0 - y2) / den if den != 0 else 0.0)), float(s)


def grid_geometry(t, region=None, pmin=7, pmax=120, line_len=40):
    """Orientation des deux axes de la grille (degres) et taille des cellules le long de chacun (px).

    Valeurs nan si aucune grille n'est mesurable."""
    out = dict(angle_a=np.nan, angle_b=np.nan, pitch_a=np.nan, pitch_b=np.nan, pitch=np.nan, strength=0.0)
    h, w = t.shape
    m = np.ones((h, w), np.float32) if region is None else ndi.binary_erosion(region, iterations=2).astype(np.float32)
    if m.sum() < 4000:
        return out
    R = int(min(pmax + 6, min(h, w) // 3))
    if R < pmin + 8:
        return out
    ac = _autocorr(line_response(t), m, R)
    # orientation : direction de plus forte autocorrelation moyenne
    angles = np.arange(0, 180, 1.0)
    score = np.array([_ray(ac, R, a, R, 0)[pmin:].mean() for a in angles])
    sc = np.concatenate([score[-5:], score, score[:5]])
    score = ndi.uniform_filter1d(sc, 3)[5:-5]
    ia = int(np.argmax(score))
    far = np.abs(((angles - angles[ia]) + 90) % 180 - 90) >= 45
    ib = int(np.argmax(np.where(far, score, -np.inf)))
    for key, i in (("a", ia), ("b", ib)):
        # affinage au dixieme de degre
        fine = angles[i] + np.arange(-1.0, 1.01, 0.1)
        fs = [_ray(ac, R, a, R, 0)[pmin:].mean() for a in fine]
        out[f"angle_{key}"] = float(fine[int(np.argmax(fs))]) % 180
    lr = line_response(t)
    R2 = int(min(2.6 * pmax, min(h, w) // 2 - 8))      # au moins deux periodes, meme pour les grandes cellules
    for key, other in (("a", "b"), ("b", "a")):
        # la taille le long de l'axe `key` est l'espacement des lignes paralleles a l'autre axe ; l'ouverture
        # par un segment ne garde que les lignes droites et longues (joints de cellules) et efface les stries
        # courtes de la vegetation, qui creeraient une fausse periode
        g = ndi.grey_opening(lr, footprint=_line_footprint(line_len, out[f"angle_{other}"]))
        if not (g * m).any():
            continue
        prof = _ray(_autocorr(g, m, R2), R2, out[f"angle_{key}"], R2, 1)
        p, s = _first_peak(prof, pmin, pmax)
        out[f"pitch_{key}"], out[f"prom_{key}"] = p, s
    if np.isfinite(out["pitch_a"]) and np.isfinite(out["pitch_b"]):
        out["pitch"] = float(np.sqrt(out["pitch_a"] * out["pitch_b"]))
    elif np.isfinite(out["pitch_a"]) or np.isfinite(out["pitch_b"]):
        out["pitch"] = float(np.nanmax([out["pitch_a"], out["pitch_b"]]))
    out["strength"] = float(min(out.get("prom_a", 0), out.get("prom_b", 0)))
    return out


# ----------------------------------------------------------------------------- morphologie par un carre
# Dilatation, erosion, fermeture et ouverture par un carre de cote k, avec des filtres max/min : meme resultat
# que scipy.ndimage.binary_*, mais sans saturer la memoire pour les grands carres (100 a 150 px).
def _dilate(m, k):
    return ndi.maximum_filter(m.astype(np.uint8), size=int(k)) > 0 if k > 1 else m


def _erode(m, k):
    return ndi.minimum_filter(m.astype(np.uint8), size=int(k), mode="constant", cval=1) > 0 if k > 1 else m


def _close(m, k):
    return _erode(_dilate(m, k), k)


def _open(m, k):
    return _dilate(_erode(m, k), k)


def _sure_size(geom, default_size=25.0):
    """Taille de cellule fiable : mediane des mesures de confiance haute ou moyenne, sinon valeur par defaut."""
    sizes = [geom.get(f"size_{k}") for k in "ab" if geom.get(f"conf_{k}") in ("haute", "moyenne")]
    sizes = [x for x in sizes if x is not None and np.isfinite(x)]
    if not sizes:
        sizes = [geom.get(k, np.nan) for k in ("pitch_a", "pitch_b")]
        sizes = [x for x in sizes if np.isfinite(x)]
    return float(np.clip(np.median(sizes), 8, 80)) if sizes else default_size


# ----------------------------------------------------------------------------- masque des modules (grille)
def _line_footprint(length, angle_deg):
    """Element structurant : segment de `length` px oriente a angle_deg degres."""
    L = max(3, int(round(length)))
    th = np.deg2rad(angle_deg)
    dx, dy = (L - 1) / 2 * np.cos(th), (L - 1) / 2 * np.sin(th)
    n = int(np.ceil(max(abs(dx), abs(dy)))) + 1
    fp = np.zeros((2 * n + 1, 2 * n + 1), bool)
    rr, cc = draw_line(int(round(n - dy)), int(round(n - dx)), int(round(n + dy)), int(round(n + dx)))
    fp[rr, cc] = True
    return fp


def long_lines(t, geom, valid=None, line_len=30, q=88):
    """Joints droits d'au moins line_len px le long de chacun des deux axes de la grille (deux cartes booleennes)."""
    lr = line_response(t)
    la = ndi.grey_opening(lr, footprint=_line_footprint(line_len, geom["angle_a"]))
    lb = ndi.grey_opening(lr, footprint=_line_footprint(line_len, geom["angle_b"]))
    v = np.ones(t.shape, bool) if valid is None else valid
    L = np.maximum(la, lb)
    if not L[v].any():
        z = np.zeros(t.shape, bool)
        return z, z
    thr = max(np.percentile(L[v], q), 1e-6)
    return (la > thr) & v, (lb > thr) & v


def module_mask(t, geom, valid=None, cells=2.0, min_cells=4, default_size=25.0):
    """Masque des modules par la grille -> (masque, part de l'image couverte).

    Un pixel est sur un module s'il a, a moins de `cells` cellules, des joints longs dans les deux directions."""
    if not np.isfinite(geom.get("angle_a", np.nan)):
        return None, np.nan
    size = _sure_size(geom, default_size)
    La, Lb = long_lines(t, geom, valid)
    win = int(round(cells * size)) | 1
    da = ndi.uniform_filter(La.astype(np.float32), win) > 0.5 / win
    db = ndi.uniform_filter(Lb.astype(np.float32), win) > 0.5 / win
    mod = da & db
    mod = _open(mod, max(3, int(0.5 * size)) | 1)
    mod = ndi.binary_fill_holes(mod)
    lab, n = ndi.label(mod)
    if n:
        area = ndi.sum(mod, lab, range(1, n + 1))
        keep = np.zeros(n + 1, bool)
        keep[1:] = area >= min_cells * size * size
        mod = keep[lab]
    if valid is not None:
        mod &= valid
    return mod, float(mod.mean())


# ----------------------------------------------------------------------------- decoupage des cellules
def _mode(x, lo, hi, bw=1.0):
    """Valeur la plus frequente d'un echantillon, et part des valeurs a +-15 % de cette valeur."""
    x = np.asarray(x, float)
    x = x[(x >= lo) & (x <= hi)]
    if len(x) < 5:
        return np.nan, 0.0
    bins = np.arange(lo, hi + 2, bw)
    hcount, _ = np.histogram(x, bins)
    hs = ndi.gaussian_filter1d(hcount.astype(float), 1.5)
    k = int(np.argmax(hs))
    mo = 0.5 * (bins[k] + bins[k + 1])
    near = np.abs(x - mo) <= 0.15 * mo
    return float(np.median(x[near])), float(near.mean())


def cell_regions(t, geom, valid=None, line_len=30, q=88, min_side=6, max_side=140, min_fill=0.72):
    """Decoupe les cellules (regions entre les joints) -> (carte des cellules, taille la plus frequente par axe)."""
    info = dict(size_a=np.nan, size_b=np.nan, share_a=0.0, share_b=0.0, n_cells=0)
    if not np.isfinite(geom.get("angle_a", np.nan)):
        return None, info
    h, w = t.shape
    valid = np.ones((h, w), bool) if valid is None else valid
    lr = line_response(t)
    la = ndi.grey_opening(lr, footprint=_line_footprint(line_len, geom["angle_a"]))
    lb = ndi.grey_opening(lr, footprint=_line_footprint(line_len, geom["angle_b"]))
    L = np.maximum(la, lb)
    if not L[valid].any():
        return None, info
    lines = (L > np.percentile(L[valid], q)) & (L > 0)
    regions, n = ndi.label(valid & ~lines)
    if n == 0:
        return None, info
    yy, xx = np.mgrid[:h, :w]
    ua = np.deg2rad(geom["angle_a"]); ub = np.deg2rad(geom["angle_b"])
    u = (xx * np.cos(ua) + yy * np.sin(ua)).ravel()
    v = (xx * np.cos(ub) + yy * np.sin(ub)).ravel()
    lab = regions.ravel()
    order = np.argsort(lab, kind="stable")
    bounds = np.searchsorted(lab[order], np.arange(1, n + 2))
    sin_ab = abs(np.sin(ub - ua)) or 1.0
    ea, eb, keep = [], [], np.zeros(n + 1, bool)
    for k in range(1, n + 1):
        idx = order[bounds[k - 1]:bounds[k]]
        if len(idx) < min_side * min_side * 0.7 or len(idx) > max_side * max_side:
            continue
        sa = np.ptp(u[idx]) + 1; sb = np.ptp(v[idx]) + 1
        if not (min_side <= sa <= max_side and min_side <= sb <= max_side):
            continue
        if len(idx) / (sa * sb / sin_ab) < min_fill:
            continue
        keep[k] = True
        ea.append(sa); eb.append(sb)
    info["size_a"], info["share_a"] = _mode(ea, min_side, max_side)
    info["size_b"], info["share_b"] = _mode(eb, min_side, max_side)
    info["n_cells"] = int(keep.sum())
    return np.where(keep[regions], regions, 0), info


# ----------------------------------------------------------------------------- taille finale et masque final
def cell_geometry(t, valid=None, line_width=2.0):
    """Taille finale des cellules, en recoupant l'autocorrelation et le decoupage des cellules.

    Si les deux mesures concordent a 20 % : leur moyenne (confiance haute) ; sinon la plus sure."""
    g = grid_geometry(t, valid)
    cells, ci = cell_regions(t, g, valid)
    out = dict(angle_a=g["angle_a"], angle_b=g["angle_b"], n_cells=ci["n_cells"], cells=cells)
    for k in ("a", "b"):
        pa, sa = g[f"pitch_{k}"], g.get(f"prom_{k}", 0.0)
        cs = ci[f"size_{k}"] + line_width if np.isfinite(ci[f"size_{k}"]) else np.nan
        csh = ci[f"share_{k}"]
        cell_ok = np.isfinite(cs) and csh >= 0.6 and ci["n_cells"] >= 8
        ac_ok = np.isfinite(pa) and sa >= 0.05
        if np.isfinite(pa) and np.isfinite(cs) and abs(pa - cs) <= 0.2 * max(pa, cs):
            val, conf = 0.5 * (pa + cs), "haute"
        elif cell_ok:
            val, conf = cs, "moyenne"
        elif ac_ok:
            val, conf = pa, "moyenne"
        elif np.isfinite(pa) or np.isfinite(cs):
            val, conf = (pa if np.isfinite(pa) else cs), "faible"
        else:
            val, conf = np.nan, "aucune"
        out[f"size_{k}"], out[f"conf_{k}"] = float(val), conf
    sa, sb = out["size_a"], out["size_b"]
    out["pitch"] = float(np.sqrt(sa * sb)) if np.isfinite(sa) and np.isfinite(sb) else float(np.nanmax([sa, sb])) \
        if (np.isfinite(sa) or np.isfinite(sb)) else np.nan
    return out


def combined_mask(old_mask, grid_mask, geom, valid=None, close_cells=1.5, near_cells=1.0, default_size=25.0):
    """Masque final : masque par la grille, plus les zones lisses (masque par la texture) proches de la grille."""
    if grid_mask is None or not grid_mask.any():
        return old_mask
    size = _sure_size(geom, default_size)
    k = int(round(close_cells * size)) | 1
    g = ndi.binary_fill_holes(_close(grid_mask, k))
    near = _dilate(g, int(round(2 * near_cells * size)) | 1)
    out = g | (old_mask & near)
    if valid is not None:
        out &= valid
    return out


# =========================================================================== 3. mesures d'une anomalie
CATEGORIES = ("point_chaud", "cellule_chaude", "bande_sous_chaine", "points_multiples",
              "faible_contraste", "hors_module")
DEFAULT_RULES = dict(z_min=3.0, n_spots_multi=3, band_len_cells=2.5, band_elong=2.5, cell_area=0.5,
                     sev_moderee=5.0, sev_elevee=10.0)


def cell_pitch(t, mask, pmin=8, pmax=90):
    """Taille de cellule de secours, par moyenne radiale de l'autocorrelation (si cell_geometry echoue)."""
    if mask is None or mask.mean() < 0.05:
        return np.nan
    m = ndi.binary_erosion(mask, iterations=3).astype(np.float32)
    if m.sum() < 2000:
        return np.nan
    g = (ndi.grey_closing(t.astype(np.float32), size=(5, 5)) - t) * m
    g = (g - g[m > 0].mean()) * m
    h, w = g.shape
    H, W = 2 * h, 2 * w                                   # bourrage de zeros : pas de repliement
    Fg = np.fft.rfft2(g, (H, W)); Fm = np.fft.rfft2(m, (H, W))
    ac = np.fft.irfft2(Fg * np.conj(Fg), (H, W))
    am = np.fft.irfft2(Fm * np.conj(Fm), (H, W))
    ac = np.fft.fftshift(ac); am = np.fft.fftshift(am)
    cy, cx = H // 2, W // 2
    R = pmax + 4
    sub = ac[cy - R:cy + R + 1, cx - R:cx + R + 1] / np.maximum(am[cy - R:cy + R + 1, cx - R:cx + R + 1], 1.0)
    yy, xx = np.mgrid[-R:R + 1, -R:R + 1]
    rr = np.sqrt(xx ** 2 + yy ** 2)
    rint = np.rint(rr).astype(int)
    prof = np.bincount(rint.ravel(), weights=sub.ravel()) / np.maximum(np.bincount(rint.ravel()), 1)
    prof = prof / max(prof[0], 1e-12)                     # 1 au decalage nul
    prof = ndi.uniform_filter1d(prof, 3)
    for k in range(pmin, min(pmax, len(prof) - 2) + 1):
        # premier maximum local net : plus haut que ses voisins a +-3 px et que le creux qui le precede
        if prof[k] >= prof[k - 3:k + 4].max():
            dip = prof[max(1, k // 2):k].min()
            if prof[k] - dip > 0.03:
                # interpolation parabolique pour une precision sous-pixel
                y0, y1, y2 = prof[k - 1], prof[k], prof[k + 1]
                den = y0 - 2 * y1 + y2
                return float(k + (0.5 * (y0 - y2) / den if den != 0 else 0.0))
    return np.nan


def flatten_grid(t, size=5):
    """Efface les joints entre cellules par une fermeture, en gardant les zones chaudes.

    Sans cela, les joints gonflent la dispersion de reference et coupent une zone chaude en morceaux."""
    return ndi.grey_closing(t.astype(np.float32), size=(size, size))


# ----------------------------------------------------------------------------- mesure d'une anomalie
_MASK_CACHE = {}


def _mask_maps(mask):
    """Masque dilate et distance au bord du module, calcules une seule fois par image."""
    key = (id(mask), mask.shape)
    if key not in _MASK_CACHE:
        _MASK_CACHE.clear()
        _MASK_CACHE[key] = (ndi.binary_dilation(mask, np.ones((7, 7), bool)), ndi.distance_transform_edt(mask))
    return _MASK_CACHE[key]


def describe(t, mask, box, pitch, margin=8, min_ring=30, default_pitch=25.0, ring_cells=2.0, t_raw=None,
             ext_cells=3.0, ext_z=2.0):
    """Mesures d'une boite sur t (joints effaces) : contraste z_pic, zone chaude, forme, position.

    Retourne None si la boite est vide."""
    h, w = t.shape
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
    if x2 <= x1 or y2 <= y1:
        return None
    pe = pitch if np.isfinite(pitch) else default_pitch
    m_loc = max(margin, int(0.5 * max(x2 - x1, y2 - y1)))
    m = max(m_loc, int(ring_cells * pe))
    X1, Y1, X2, Y2 = max(0, x1 - m), max(0, y1 - m), min(w, x2 + m), min(h, y2 + m)
    win = t[Y1:Y2, X1:X2].astype(np.float32)
    inbox = np.zeros(win.shape, bool)
    inbox[y1 - Y1:y2 - Y1, x1 - X1:x2 - X1] = True
    near = np.zeros(win.shape, bool)                      # anneau proche : marge m_loc autour de la boite
    near[max(0, y1 - m_loc - Y1):y2 + m_loc - Y1, max(0, x1 - m_loc - X1):x2 + m_loc - X1] = True
    p1, p99 = np.percentile(t, [1, 99])
    floor = 0.002 * max(float(p99 - p1), 1e-6)
    mwin = mask[Y1:Y2, X1:X2] if mask is not None else None

    def zmap(ring):
        on = False
        if mwin is not None and (ring & mwin).sum() >= min_ring:
            ring, on = ring & mwin, True
        vals = win[ring]
        if vals.size < 5:
            return None
        med = float(np.median(vals))
        mad = max(1.4826 * float(np.median(np.abs(vals - med))), floor)
        return ndi.gaussian_filter((win - med) / mad, 1.0), med, on, mad

    # deux references : l'anneau proche (petits foyers) et l'anneau large, a ring_cells cellules (utile quand
    # la boite est noyee dans une zone chaude plus grande qu'elle) ; on garde celle qui donne le plus fort contraste
    cand = [(zmap(near & ~inbox), "proche"), (zmap(~inbox), "large")]
    cand = [(r, nm) for r, nm in cand if r is not None]
    if not cand:
        return None
    (z, med, on_panel_ring, mad), ref = max(cand, key=lambda c: float(c[0][0][inbox].max()))
    zb = z[inbox]
    # pic du z lisse : un petit foyer de quelques pixels reste visible meme dans une grande boite
    z_pic = float(zb.max())
    dT = float(ndi.gaussian_filter(win, 1.0)[inbox].max() - med)

    thr = max(2.0, 0.5 * float(zb.max()))
    hot = (z >= thr)
    lab, n = ndi.label(hot)
    # foyers : zones chaudes d'au moins 4 px qui touchent la boite
    ids = np.unique(lab[inbox & hot])
    ids = ids[ids > 0]
    spots = [k for k in ids if (lab == k).sum() >= 4]
    cy, cx = np.unravel_index(np.argmax(np.where(inbox, z, -np.inf)), z.shape)
    main = lab[cy, cx]
    out = {"z_pic": z_pic, "dT_rel": dT, "reference": ref, "ring_on_module": on_panel_ring, "n_spots": len(spots),
           "box_w": x2 - x1, "box_h": y2 - y1}
    if main == 0:
        out.update(area_px=0.0, elongation=np.nan, solidity=np.nan, extent=np.nan, major_px=0.0)
    else:
        rp = measure.regionprops((lab == main).astype(np.uint8))[0]
        major = float(rp.axis_major_length)
        minor = float(max(rp.axis_minor_length, 1.0))
        out.update(area_px=float(rp.area), elongation=major / minor, solidity=float(rp.solidity),
                   extent=float(rp.extent), major_px=major)
    # position par rapport aux modules (centre du foyer principal)
    gy, gx = Y1 + cy, X1 + cx
    if mask is not None and mask.any():
        # deux indices : le pic tombe-t-il sur le masque, et quelle part de l'anneau autour de la boite est du
        # module ? Le second rattrape un foyer tres chaud exclu du masque, et ecarte une boite situee dans une allee
        dil, edt = _mask_maps(mask)
        peak_on = bool(dil[gy, gx])
        frac = float(mask[Y1:Y2, X1:X2][near & ~inbox].mean())   # anneau proche seulement
        on = frac >= 0.6 or (peak_on and frac >= 0.3)
        dist = edt[gy, gx]
    else:
        on, dist, frac = True, np.nan, np.nan
    out.update(on_module=on, module_frac_ring=frac, dist_bord_px=float(dist), peak_x=int(gx), peak_y=int(gy))
    out.update(_extended(t, t_raw, mask, (x1, y1, x2, y2), (gy, gx), med, mad, pe, z_pic, ext_cells, ext_z))
    p = pitch if np.isfinite(pitch) else np.nan
    out.update(pitch_px=p, area_cells=out["area_px"] / p ** 2 if np.isfinite(p) else np.nan,
               length_cells=out["major_px"] / p if np.isfinite(p) else np.nan,
               dist_bord_cells=dist / p if np.isfinite(p) and np.isfinite(dist) else np.nan)
    return out


def _extended(t, t_raw, mask, box, peak, med, mad, pe, z_pic, ext_cells=3.0, ext_z=2.0):
    """Mesures de la zone tiede (z >= 2) jusqu'a ext_cells cellules autour de la boite."""
    h, w = t.shape
    x1, y1, x2, y2 = box
    m = int(round(ext_cells * pe))
    X1, Y1, X2, Y2 = max(0, x1 - m), max(0, y1 - m), min(w, x2 + m), min(h, y2 + m)
    zz = ndi.gaussian_filter((t[Y1:Y2, X1:X2].astype(np.float32) - med) / mad, 1.0)
    py, px = peak[0] - Y1, peak[1] - X1
    out = dict(ext_area_cells=0.0, ext_len_cells=0.0, ext_width_cells=0.0, ext_elong=np.nan, ext_out_frac=0.0,
               ext_touch_edge=False, ext_n_spots=0, ext_mean_z=np.nan, grid_ratio=np.nan)
    inbox = np.zeros(zz.shape, bool)
    inbox[y1 - Y1:y2 - Y1, x1 - X1:x2 - X1] = True
    near = ndi.binary_dilation(inbox, np.ones((int(pe) | 1,) * 2, bool))
    sl, ns = ndi.label(zz >= max(3.0, 0.5 * z_pic))
    ks = np.unique(sl[near & (sl > 0)])
    out["ext_n_spots"] = int(sum((sl == k).sum() >= 4 for k in ks))
    if not (0 <= py < zz.shape[0] and 0 <= px < zz.shape[1]) or zz[py, px] < ext_z:
        return out
    lab, _ = ndi.label(zz >= ext_z)
    reg = lab == lab[py, px]
    rp = measure.regionprops(reg.astype(np.uint8))[0]
    major, minor = float(rp.axis_major_length), float(max(rp.axis_minor_length, 1.0))
    edge = reg[0, :].any() or reg[-1, :].any() or reg[:, 0].any() or reg[:, -1].any()
    out.update(ext_area_cells=float(reg.sum()) / pe ** 2, ext_len_cells=major / pe, ext_width_cells=minor / pe,
               ext_elong=major / minor, ext_out_frac=float((reg & ~inbox).sum()) / max(reg.sum(), 1),
               ext_touch_edge=bool(edge), ext_mean_z=float(zz[reg].mean()))
    if t_raw is not None:
        lr = ndi.grey_closing(t_raw[Y1:Y2, X1:X2].astype(np.float32), size=(5, 5)) - t_raw[Y1:Y2, X1:X2]
        around = ~ndi.binary_dilation(reg, np.ones((5, 5), bool))
        if mask is not None:
            around &= mask[Y1:Y2, X1:X2]
        if around.sum() > 50 and reg.sum() > 20:
            out["grid_ratio"] = float(lr[reg].mean() / max(lr[around].mean(), 1e-6))
    return out


# ----------------------------------------------------------------------------- fiche d'une anomalie
def categorize(d, rules=DEFAULT_RULES, default_pitch=25.0):
    """Forme de l'anomalie et severite relative d'apres les mesures ; les regles sont testees dans l'ordre."""
    p = d["pitch_px"] if np.isfinite(d.get("pitch_px", np.nan)) else default_pitch
    area_cells = d["area_px"] / p ** 2
    length_cells = d["major_px"] / p
    if not d["on_module"]:
        cat = "hors_module"
    elif d["z_pic"] < rules["z_min"]:
        cat = "faible_contraste"
    elif d["n_spots"] >= rules["n_spots_multi"]:
        cat = "points_multiples"
    elif length_cells >= rules["band_len_cells"] and (d["elongation"] or 0) >= rules["band_elong"]:
        cat = "bande_sous_chaine"
    elif area_cells >= rules["cell_area"]:
        cat = "cellule_chaude"
    else:
        cat = "point_chaud"
    z = d["z_pic"]
    sev = "elevee" if z >= rules["sev_elevee"] else ("moderee" if z >= rules["sev_moderee"] else "faible")
    return cat, sev


def fiche(d, z_min=3.0):
    """Mesures retenues pour le rapport : etendue, longueur, position et alertes."""
    p = d.get("pitch_px", np.nan)
    ext = d.get("ext_area_cells", np.nan)
    area = max(x for x in (d.get("area_cells", np.nan), ext) if np.isfinite(x)) if any(
        np.isfinite(x) for x in (d.get("area_cells", np.nan), ext)) else np.nan
    length = max(x for x in (d.get("length_cells", np.nan), d.get("ext_len_cells", np.nan)) if np.isfinite(x)) if any(
        np.isfinite(x) for x in (d.get("length_cells", np.nan), d.get("ext_len_cells", np.nan))) else np.nan
    dist = d.get("dist_bord_cells", np.nan)
    if not d.get("on_module", True):
        pos = "hors module"
    elif np.isfinite(dist) and dist < 0.5:
        pos = "bord de module"
    else:
        pos = "sur module"
    return {"etendue_cellules": area, "longueur_cellules": length, "position": pos,
            "alerte_contraste_faible": bool(d["z_pic"] < z_min), "alerte_hors_module": not d.get("on_module", True),
            "pas_mesure": bool(not np.isfinite(p))}


def _num(x, nd=1):
    return f"{x:.{nd}f}".replace(".", ",")


def explain(d, cat=None, sev=None):
    """Phrase courte et factuelle sur une anomalie (contraste, etendue, position, alertes), sans avancer de cause."""
    f = fiche(d)
    parts = [f"ecart de chaleur au module voisin egal a {_num(d['z_pic'])} fois sa variabilite normale "
             f"(z = {_num(d['z_pic'])}, severite relative {sev or severity(d['z_pic'])})"]
    if np.isfinite(f["etendue_cellules"]):
        parts.append(f"etendue mesuree d'environ {_num(f['etendue_cellules'], 2)} cellule(s)"
                     + (" (taille de cellule estimee par defaut)" if f["pas_mesure"] else ""))
    parts.append(f["position"] + (f", a {_num(d['dist_bord_cells'])} cellule(s) du bord"
                                  if f["position"] == "sur module" and np.isfinite(d.get("dist_bord_cells", np.nan)) else ""))
    alerts = []
    if f["alerte_contraste_faible"]:
        alerts.append("contraste faible, a confirmer")
    if f["alerte_hors_module"]:
        alerts.append("hors du masque des modules : artefact possible (sol, reflet, structure)")
    return " ; ".join(parts) + (" ; ATTENTION : " + " ; ".join(alerts) if alerts else "") + "."


def severity(z, rules=DEFAULT_RULES):
    return "elevee" if z >= rules["sev_elevee"] else ("moderee" if z >= rules["sev_moderee"] else "faible")


# =========================================================================== 4. image complete
PALETTES = ("inferno", "magma", "iron_approx")
GEO_MAX = 1024


def analyze_image(rgb, boxes, scores, mask_mode="v2", default_pitch=25.0, rules=None):
    """Traitement complet d'une image.

    palette -> indice t -> masque des modules et taille des cellules -> mesures de chaque boite.
    Retourne (une fiche par boite, informations sur l'image, {"t": indice t, "mask": masque des modules}).
    Les grandes images sont reduites a GEO_MAX px pour la geometrie, puis le masque est remis a la taille d'origine."""
    rules = rules or DEFAULT_RULES
    h, w = rgb.shape[:2]
    pal, pal_dist, _ = choose_palette(rgb, PALETTES)
    t, _, conf = invert_palette(rgb, pal)
    mask_v1, _, _ = segment_modules(t, conf)
    geo = {}
    if mask_mode == "v2":
        valid = ~padding_mask(rgb)
        sc = min(1.0, GEO_MAX / max(h, w))
        if sc < 1.0:
            hs, ws = max(1, int(round(h * sc))), max(1, int(round(w * sc)))
            t_s = np.asarray(Image.fromarray(t.astype(np.float32)).resize((ws, hs), Image.BILINEAR))
            v_s = np.asarray(Image.fromarray(valid.astype(np.uint8) * 255).resize((ws, hs), Image.NEAREST)) > 0
            m_s = np.asarray(Image.fromarray(mask_v1.astype(np.uint8) * 255).resize((ws, hs), Image.NEAREST)) > 0
            geo = cell_geometry(t_s, v_s)
            gmask, _ = module_mask(t_s, geo, v_s)
            mk = combined_mask(m_s, gmask, geo, v_s)
            mask = np.asarray(Image.fromarray(mk.astype(np.uint8) * 255).resize((w, h), Image.NEAREST)) > 0
            for k in ("size_a", "size_b", "pitch"):
                geo[k] = geo[k] / sc
        else:
            geo = cell_geometry(t, valid)
            gmask, _ = module_mask(t, geo, valid)
            mask = combined_mask(mask_v1, gmask, geo, valid)
        geo.pop("cells", None)
        sure = geo["conf_a"] in ("haute", "moyenne") or geo["conf_b"] in ("haute", "moyenne")
        pitch = geo["pitch"] if sure and np.isfinite(geo["pitch"]) else cell_pitch(t, mask)
    else:
        mask = mask_v1
        pitch = cell_pitch(t, mask)
    tc = flatten_grid(t)
    out = []
    for k, (b, s) in enumerate(zip(boxes, scores)):
        d = describe(tc, mask, b, pitch, default_pitch=default_pitch, t_raw=t)
        if d is None:
            continue
        cat, sev = categorize(d, rules, default_pitch)
        out.append({"palette": pal, "box_id": k, "mask_coverage": float(mask.mean()),
                    "x1": b[0], "y1": b[1], "x2": b[2], "y2": b[3], "score": s,
                    **d, **fiche(d), "categorie": cat, "severite": sev, "explication": explain(d, cat, sev)})
    info = {"pitch_px": pitch, "mask_coverage": float(mask.mean()), "mask_v1_coverage": float(mask_v1.mean()),
            "palette": pal, "palette_dist": float(pal_dist)}
    for k in ("angle_a", "size_a", "conf_a", "angle_b", "size_b", "conf_b", "n_cells"):
        if k in geo:
            info[k] = geo[k]
    return out, info, {"t": t, "mask": mask}
