#!/usr/bin/env python3
"""Detection des points chauds par une methode mathematique, sans apprentissage.

Detecteur principal, detect() (sur l'indice t ou sur le niveau de gris) :
  1. indice t, domaine D = modules elargis d'une demi-cellule, taille de cellule p mesuree sur l'image ;
  2. joints effaces (fermeture 5 x 5), fond = mediane glissante sur un carre de 3p ;
  3. z = ecart au fond normalise par la mediane et le MAD (x 1,4826) ;
  4. candidats = maxima locaux de z distants d'au moins p/3 ;
  5. decision a contrario : NFA = N x max(P(Z >= z) loi normale, part des pixels a z <= -z), detection si NFA <= 1 ;
  6. boite = zone reliee au pic ou z >= z_pic / 2, puis NMS (IoU > 0,3).

Detecteur local, detect_local() : un point chaud est une tache compacte (chapeau haut-de-forme par segments
de longueur 2p), et chaque tache est comparee aux autres taches des panneaux.
fusion() : union des deux detecteurs.

    python methode_maths.py image.jpg [--rep t|luminance|gris_ferme] [--local]
"""

import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from scipy.stats import norm
from skimage.feature import peak_local_max
from skimage.filters import threshold_otsu
from skimage.measure import block_reduce
from skimage.transform import resize

import thermique as th


# =========================================================================== outils
def _odd(n):
    """Entier impair >= 3 le plus proche de n (taille de fenetre)."""
    n = max(3, int(round(n)))
    return n if n % 2 else n + 1


def background(I, region, win, down=4):
    """Fond local : mediane glissante sur un carre de cote win, calculee a resolution reduite pour la vitesse.

    Seuls les pixels de `region` comptent (les bords noirs ne tirent pas le fond vers le bas) ; les blocs
    hors region prennent la valeur du bloc le plus proche."""
    h, w = I.shape
    ph, pw = (-h) % down, (-w) % down
    R = region.astype(np.float32)
    Ip = np.pad(I * R, ((0, ph), (0, pw)))
    Rp = np.pad(R, ((0, ph), (0, pw)))
    cnt = block_reduce(Rp, (down, down), np.sum)
    small = block_reduce(Ip, (down, down), np.sum) / np.maximum(cnt, 1e-6)
    rsmall = cnt >= 0.5 * down * down
    if rsmall.any() and not rsmall.all():
        _, (ii, jj) = ndi.distance_transform_edt(~rsmall, return_indices=True)
        small = small[ii, jj]
    bg = ndi.median_filter(small, size=_odd(win / down), mode="nearest")
    return resize(bg, (h + ph, w + pw), order=1, mode="edge", anti_aliasing=False)[:h, :w].astype(np.float32)


def nms(boxes, scores, thr=0.5):
    """Suppression des non-maxima : garde la meilleure boite, retire celles qui la recouvrent (IoU >= thr), recommence."""
    if not len(boxes):
        return np.zeros(0, int)
    x1, y1, x2, y2 = boxes.T
    area = (x2 - x1) * (y2 - y1)
    order = np.argsort(-scores)
    keep = []
    while len(order):
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]]); yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]]); yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        iou = inter / (area[i] + area[order[1:]] - inter + 1e-9)
        order = order[1:][iou < thr]
    return np.array(keep, int)


# =========================================================================== detecteur principal
PALETTES = ("inferno", "magma", "iron_approx")
DEFAULT_PITCH = 25.0
GEO_MAX = 1024
EPS_NFA = 1.0          # nombre de fausses alarmes tolere par image


def prepare(rgb):
    """Etapes communes a toutes les variantes -> (t, zone valide, masque, p, origine de p, niveau de gris, palette).

    analyze_image() est appele sans boite : il ne calcule que la palette, t, le masque et la taille des cellules."""
    _, info, extra = th.analyze_image(rgb, np.zeros((0, 4)), np.zeros(0), "v2", DEFAULT_PITCH)
    t = extra["t"].astype(np.float32)
    valid = ~th.padding_mask(rgb)
    pitch = float(info["pitch_px"]) if np.isfinite(info["pitch_px"]) else DEFAULT_PITCH
    pconf = "mesuree" if np.isfinite(info["pitch_px"]) else "par defaut"
    return t, valid, extra["mask"], pitch, pconf, th.luminance(rgb), info["palette"]


def domain(valid, mask, pitch, min_cov=0.05):
    """Domaine de recherche : modules elargis d'une demi-cellule, ou toute l'image si aucun module n'est reconnu."""
    if mask is None or mask.mean() < min_cov:
        return valid, False
    r = max(1, int(round(pitch / 2)))
    return ndi.binary_dilation(mask, np.ones((2 * r + 1, 2 * r + 1), bool)) & valid, True


def robust_norm(x, valid):
    """(x - mediane) / (1,4826 x MAD), statistiques prises sur les pixels valides."""
    v = x[valid] if valid.sum() > 100 else x.ravel()
    med = float(np.median(v))
    mad = 1.4826 * float(np.median(np.abs(v - med)))
    return (x - med) / max(mad, 1e-6)


def nfa_score(z, n_tests, zs_dom=None):
    """Score -log10(NFA), avec NFA = N x max(P(Z >= z) loi normale, part observee des pixels a z <= -z).

    Score >= 0 <=> NFA <= 1 <=> detection."""
    z = np.asarray(z, float)
    lp = norm.logsf(z) / np.log(10)                        # log10 de la queue gaussienne
    if zs_dom is not None and zs_dom.size:
        neg = np.sort(-zs_dom[zs_dom < 0])                 # valeurs absolues du cote froid, triees
        cnt = neg.size - np.searchsorted(neg, z, side="left")   # nombre de pixels a z <= -z
        lp = np.maximum(lp, np.log10(np.maximum(cnt, 1e-300) / zs_dom.size))
    return -(np.log10(n_tests) + lp)


def z_threshold(n_tests, eps=EPS_NFA):
    """Seuil de z qui donne NFA = eps sous la seule loi normale (pour information)."""
    return float(norm.isf(eps / n_tests))


def zmap(I, valid, pitch, flatten=True):
    """Carte z : joints effaces, fond retire, normalisation robuste, leger lissage puis renormalisation."""
    I = I.astype(np.float32)
    if flatten:
        I = ndi.grey_closing(I, size=(5, 5))
    win = _odd(3 * pitch)
    B = background(I, valid if valid.sum() > 100 else np.ones_like(valid), win)
    z = robust_norm(I - B, valid)
    return robust_norm(ndi.gaussian_filter(z, 1.0), valid).astype(np.float32)


def detect(rgb, rep="t", z_floor=2.0, max_peaks=300, prep=None):
    """Detecteur principal -> (boites (N, 4) en px, scores -log10 NFA, infos).

    rep : "t" (indice thermique), "luminance" (niveau de gris) ou "gris_ferme" (niveau de gris + fermeture).
    Tous les candidats a z >= z_floor sont renvoyes (pour la courbe precision-rappel) ; les detections sont
    ceux de score >= 0. prep : resultat de prepare(rgb), pour ne pas le recalculer."""
    t, valid, mask, pitch, pconf, lum, pal = prep if prep is not None else prepare(rgb)
    dom, on_modules = domain(valid, mask, pitch)
    I = {"t": t, "luminance": lum, "gris_ferme": lum}[rep]
    zs = zmap(I, dom, pitch, flatten=(rep != "luminance"))
    n_tests = max(int(dom.sum()), 1)
    peaks = peak_local_max(np.where(dom, zs, -np.inf), min_distance=max(3, int(round(pitch / 3))),
                           threshold_abs=z_floor, exclude_border=False, num_peaks=max_peaks)
    h, w = zs.shape
    rad = int(2 * pitch)
    boxes, zp = [], []
    for y, x in peaks:
        pk = float(zs[y, x])
        Y1, Y2, X1, X2 = max(0, y - rad), min(h, y + rad + 1), max(0, x - rad), min(w, x + rad + 1)
        lab, _ = ndi.label((zs[Y1:Y2, X1:X2] >= 0.5 * pk) & valid[Y1:Y2, X1:X2])
        k = lab[y - Y1, x - X1]
        if k == 0:
            continue
        ys, xs = np.nonzero(lab == k)
        boxes.append([X1 + xs.min(), Y1 + ys.min(), X1 + xs.max() + 1, Y1 + ys.max() + 1])
        zp.append(pk)
    boxes = np.array(boxes, float).reshape(-1, 4)
    zp = np.array(zp, float)
    keep = nms(boxes, zp, 0.3)
    boxes, zp = boxes[keep], zp[keep]
    zd = zs[dom]
    info = {"palette": pal, "pitch_px": pitch, "pitch_conf": pconf, "n_tests": n_tests, "rep": rep,
            "domaine": "modules" if on_modules else "image entiere", "couverture_modules": float(mask.mean()),
            "z_seuil_gauss": z_threshold(n_tests),
            # verification de l'hypothese gaussienne : 0,13 % attendu de chaque cote
            "part_z_sup_3": float((zd > 3).mean()) if zd.size else np.nan,
            "part_z_inf_moins3": float((zd < -3).mean()) if zd.size else np.nan}
    return boxes, nfa_score(zp, n_tests, zd), info


# =========================================================================== detecteur local
DIST_PALETTE_MAX = 20.0   # au-dela, aucune palette connue ne colle : on passe au niveau de gris
N_ANGLES = 12             # directions des segments (tous les 15 degres)
LONGUEUR_CELLULES = 2.0   # L = 2p : une tache de moins de 2 cellules est "compacte"


def representation(rgb, prep):
    """Indice t si la palette est reconnue, sinon niveau de gris. -> (I, nom, distance a la palette)."""
    t, valid, mask, pitch, pconf, lum, pal = prep
    _, dist, _ = th.choose_palette(rgb, PALETTES)
    if dist <= DIST_PALETTE_MAX:
        return t.astype(np.float32), f"t ({pal})", float(dist)
    return lum.astype(np.float32), "niveau de gris", float(dist)


def tophat_segments(I, L):
    """Chapeau haut-de-forme par segments : R = I - max des ouvertures par un segment de longueur L.

    Une structure claire plus longue que L dans une direction survit a l'ouverture dans cette direction ;
    une tache compacte disparait dans toutes. R ne garde donc que les taches compactes (R >= 0)."""
    op = np.full(I.shape, -np.inf, np.float32)
    for a in np.arange(N_ANGLES) * 180.0 / N_ANGLES:
        op = np.maximum(op, ndi.grey_opening(I, footprint=th._line_footprint(L, a)))
    return I - op


def masque_panneaux(I, valid, p):
    """Masque des panneaux sans hypothese chaud ou froid -> (interieur des panneaux, masque).

    Zones lisses (seuil d'Otsu sur l'ecart-type local) et larges (ouverture de cote p), puis fermeture de cote p."""
    C = ndi.grey_closing(I, size=(5, 5))
    sg = max(1.0, p / 4)
    m1 = ndi.gaussian_filter(C, sg)
    m2 = ndi.gaussian_filter(C * C, sg)
    ls = np.log(np.sqrt(np.maximum(m2 - m1 * m1, 1e-10)))
    lisse = (ls <= threshold_otsu(ls[valid])) & valid if valid.any() else valid
    k = max(3, int(round(p))) | 1
    interieur = ndi.binary_fill_holes(ndi.binary_opening(lisse, np.ones((k, k), bool))) & valid
    if interieur.mean() < 0.05:                      # aucun panneau reconnu : toute la zone valide
        interieur = valid.copy()
    return interieur, ndi.binary_closing(interieur, np.ones((k, k), bool)) & valid


def detect_local(rgb, prep=None, max_peaks=600):
    """Detecteur local par la forme -> (boites (N, 4) en px, scores -log10 NFA, infos), comme detect().

    Chaque pic de R est compare (z robuste sur log R) aux pics de l'interieur des panneaux."""
    prep = prep if prep is not None else prepare(rgb)
    t, valid, mask, p, pconf, lum, pal = prep
    I, rep, dist = representation(rgb, prep)
    I = np.where(valid, I, np.median(I[valid]) if valid.any() else 0).astype(np.float32)
    interieur, masque = masque_panneaux(I, valid, p)
    R = ndi.gaussian_filter(tophat_segments(I, max(9, int(round(LONGUEUR_CELLULES * p)))), 1.0)
    md = max(3, int(round(p / 3)))
    pk = peak_local_max(np.where(masque, R, 0), min_distance=md, threshold_abs=1e-4, exclude_border=False,
                        num_peaks=max_peaks)
    ref = peak_local_max(np.where(interieur, R, 0), min_distance=md, threshold_abs=1e-4, exclude_border=False)
    info = {"representation": rep, "distance_palette": dist, "pitch_px": p, "pitch_conf": pconf,
            "masque_panneaux": float(masque.mean()), "n_tests": int(len(pk))}
    if not len(pk) or len(ref) < 10:
        return np.zeros((0, 4)), np.zeros(0), info
    vr = np.log(R[ref[:, 0], ref[:, 1]])
    med = float(np.median(vr))
    sd = 1.4826 * float(np.median(np.abs(vr - med))) + 1e-9
    z = (np.log(R[pk[:, 0], pk[:, 1]]) - med) / sd
    scores = -(np.log10(len(pk)) + norm.logsf(z) / np.log(10))
    h, w = R.shape
    rad = int(2 * p)
    boxes = []
    for y, x in pk:
        Y1, Y2, X1, X2 = max(0, y - rad), min(h, y + rad + 1), max(0, x - rad), min(w, x + rad + 1)
        lab, _ = ndi.label(R[Y1:Y2, X1:X2] >= 0.5 * R[y, x])
        ys, xs = np.nonzero(lab == lab[y - Y1, x - X1])
        boxes.append([X1 + xs.min(), Y1 + ys.min(), X1 + xs.max() + 1, Y1 + ys.max() + 1])
    boxes = np.array(boxes, float).reshape(-1, 4)
    keep = nms(boxes, scores, 0.3)
    info["z_seuil_gauss"] = float(norm.isf(EPS_NFA / len(pk)))
    return boxes[keep], scores[keep], info


def fusion(rgb, prep=None):
    """Union des detections de detect() sur t et de detect_local(), doublons retires par NMS."""
    prep = prep if prep is not None else prepare(rgb)
    b1, s1, _ = detect(rgb, "t", prep=prep)
    b2, s2, info = detect_local(rgb, prep)
    B = np.concatenate([b1.reshape(-1, 4), b2.reshape(-1, 4)])
    S = np.concatenate([s1, s2])
    if not len(B):
        return B, S, info
    keep = nms(B, S, 0.3)
    return B[keep], S[keep], info


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Methode mathematique sur une image")
    ap.add_argument("image")
    ap.add_argument("--rep", default="t", choices=["t", "luminance", "gris_ferme"])
    ap.add_argument("--local", action="store_true", help="detecteur local (forme) au lieu du detecteur principal")
    a = ap.parse_args()
    rgb = np.asarray(Image.open(a.image).convert("RGB"))
    b, s, _ = detect_local(rgb) if a.local else detect(rgb, a.rep)
    keep = np.asarray(s) >= 0                       # -log10 NFA >= 0  <=>  NFA <= 1
    b, s = np.asarray(b).reshape(-1, 4)[keep], np.asarray(s)[keep]
    print(f"{len(b)} detection(s) a NFA <= 1")
    for x, y in zip(b, s):
        print(f"  boite {[int(v) for v in x]}  -log10 NFA = {y:.2f}")
