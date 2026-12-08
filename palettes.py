#!/usr/bin/env python3
"""Figures pour montrer comment fonctionnent les palettes de couleurs et leur inversion, sur de vraies images.

  palettes.png          : les palettes inferno, magma et iron, et le niveau de gris le long de chacune ;
  lecture_couleur.png   : sur une vraie image, trois pixels (le plus chaud, un pixel de module, le plus froid)
                          et leur position t sur la palette reconnue ;
  inversion_sources.png : une image par source : image d'origine, indice t (inversion de palette),
                          niveau de gris, et distance des couleurs a la palette (clair = couleur mal reconnue).

    python palettes.py                          # images prises dans images/ (une par source)
    python palettes.py --images images/train
    python palettes.py --image ma_photo.jpg     # image utilisee pour lecture_couleur.png

Sorties (palettes_out/)
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

import donnees as DN  # noqa: E402
import methode_maths as MM  # noqa: E402
import thermique as th  # noqa: E402

HERE = Path(__file__).resolve().parent
NOMS = {"inferno": "inferno", "magma": "magma", "iron_approx": "iron"}


def gris(c):
    """Niveau de gris d'une ou plusieurs couleurs RGB (0-255), dans [0, 1]."""
    c = np.asarray(c, float)
    return (0.299 * c[..., 0] + 0.587 * c[..., 1] + 0.114 * c[..., 2]) / 255.0


def fig_palettes(out):
    """Les trois palettes et leur niveau de gris le long de t."""
    t = np.linspace(0, 1, 256)
    fig, axes = plt.subplots(2, 3, figsize=(11, 4.6), gridspec_kw={"height_ratios": [1, 3]})
    for k, pal in enumerate(th.PALETTES):
        lut = th.palette_lut(pal).astype(np.uint8)
        axes[0, k].imshow(lut[None, :, :], aspect="auto", extent=(0, 1, 0, 1))
        axes[0, k].set_yticks([]); axes[0, k].set_xticks([0, 0.5, 1])
        axes[0, k].set_title(f"palette {NOMS[pal]} (froid -> chaud)", fontsize=10)
        y = gris(lut)
        ax = axes[1, k]
        ax.scatter(t, y, c=lut / 255.0, s=8)
        ax.plot([0, 1], [0, 1], ls=":", c="gray", lw=1)
        ax.set_xlabel("position t sur la palette"); ax.set_ylabel("niveau de gris") if k == 0 else None
        ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.grid(alpha=.3)
        pf, pc = np.diff(y[:128]).mean() * 255, np.diff(y[192:]).mean() * 255
        ax.set_title(f"pente : {pf:.2f} cote froid, {pc:.2f} cote chaud", fontsize=9)
    fig.suptitle("Chaque couleur correspond a une position t entre 0 (froid) et 1 (chaud). "
                 "Le niveau de gris croit avec t, plus vite du cote chaud.", fontsize=10)
    fig.tight_layout(); fig.savefig(out / "palettes.png", dpi=150); plt.close(fig)


def fig_lecture(path, out):
    """Lecture de trois pixels d'une vraie image sur la palette reconnue."""
    rgb = np.asarray(Image.open(path).convert("RGB"))
    t, valid, mask, p, pconf, lum, pal = MM.prepare(rgb)
    _, dist, _ = th.choose_palette(rgb, th.PALETTES)
    zone = mask & valid if (mask & valid).sum() > 100 else valid
    tz = np.where(zone, t, np.nan)
    pts = {"le plus chaud de l'image": np.unravel_index(np.nanargmax(np.where(valid, t, np.nan)), t.shape),
           "module (valeur mediane)": np.unravel_index(np.nanargmin(np.abs(tz - np.nanmedian(tz))), t.shape),
           "le plus froid de l'image": np.unravel_index(np.nanargmin(np.where(valid, t, np.nan)), t.shape)}
    cols = dict(zip(pts, ("red", "lime", "cyan")))
    lut = th.palette_lut(pal).astype(np.uint8)
    fig = plt.figure(figsize=(11, 5.2))
    ax = fig.add_axes([0.02, 0.05, 0.45, 0.86]); ax.imshow(rgb); ax.axis("off")
    ax.set_title(f"palette reconnue : {NOMS.get(pal, pal)} (distance {dist:.0f})", fontsize=10)
    for k, (y, x) in pts.items():
        ax.plot(x, y, "o", mfc="none", mec=cols[k], mew=2.2, ms=14)
    ax2 = fig.add_axes([0.53, 0.55, 0.44, 0.12])
    ax2.imshow(lut[None, :, :], aspect="auto", extent=(0, 1, 0, 1)); ax2.set_yticks([])
    ax2.set_xticks([0, .25, .5, .75, 1]); ax2.set_xlabel("position t sur la palette (0 = froid, 1 = chaud)", fontsize=9)
    ax2.set_title("la couleur du pixel donne sa position t sur la palette", fontsize=10, pad=48)
    for k, (y, x) in pts.items():
        ax2.annotate("", xy=(t[y, x], 1.0), xytext=(t[y, x], 2.0), annotation_clip=False,
                     arrowprops=dict(arrowstyle="->", color=cols[k], lw=2.2))
    ax3 = fig.add_axes([0.53, 0.05, 0.44, 0.32]); ax3.axis("off")
    for i, (k, (y, x)) in enumerate(pts.items()):
        yy = 0.92 - i * 0.24
        ax3.plot([0.01], [yy], "o", color=cols[k], ms=9, transform=ax3.transAxes)
        ax3.text(0.05, yy, f"{k} : couleur RVB {tuple(int(v) for v in rgb[y, x])}  ->  t = {t[y, x]:.2f}",
                 transform=ax3.transAxes, va="center", fontsize=9.5)
    ax3.text(0.0, 0.08, "t ne donne pas des degres : seulement la place du pixel entre le plus froid\n"
                        "et le plus chaud de l'echelle choisie par la camera pour cette image.",
             transform=ax3.transAxes, fontsize=8.5, color="dimgray", va="bottom")
    fig.savefig(out / "lecture_couleur.png", dpi=150); plt.close(fig)


def fig_sources(rows, out):
    """Pour une image par source : image, indice t, niveau de gris, distance a la palette."""
    fig, axes = plt.subplots(len(rows), 4, figsize=(12, 3.05 * len(rows)), squeeze=False)
    for i, r in enumerate(rows):
        rgb = np.asarray(Image.open(r["path"]).convert("RGB"))
        pal, dist, _ = th.choose_palette(rgb, th.PALETTES)
        t, dmap, conf = th.invert_palette(rgb, pal)
        y = th.luminance(rgb)
        panneaux = [(rgb, None, f"{r['source']} : image d'origine"),
                    (t, "gray", f"indice t ({NOMS.get(pal, pal)})"),
                    (y, "gray", "niveau de gris"),
                    (np.clip(dmap, 0, 60), "magma", f"distance a la palette (moy. {dist:.0f})")]
        for j, (im, cm, ti) in enumerate(panneaux):
            ax = axes[i, j]; ax.imshow(im, cmap=cm); ax.axis("off"); ax.set_title(ti, fontsize=9)
    fig.suptitle("Inversion de palette sur une image de chaque source. Distance claire = couleurs absentes de la "
                 "palette : l'indice t y est peu fiable.", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.985)); fig.savefig(out / "inversion_sources.png", dpi=110); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="Figures des palettes de couleurs sur de vraies images")
    ap.add_argument("--images", default=str(DN.IMAGES))
    ap.add_argument("--image", default=None, help="image pour lecture_couleur.png (defaut : celle dont la palette est la mieux reconnue)")
    ap.add_argument("--seed", type=int, default=14571)
    ap.add_argument("--out", default=str(HERE / "palettes_out"))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    fig_palettes(out)
    rows = DN.tirer(a.images, 1, a.seed)
    if rows:
        fig_sources(rows, out)
    img = a.image
    if img is None and rows:   # par defaut : l'image dont les couleurs collent le mieux a une palette
        img = min(rows, key=lambda r: th.choose_palette(np.asarray(Image.open(r["path"]).convert("RGB")),
                                                         th.PALETTES)[1])["path"]
    if img:
        fig_lecture(img, out)
    print(f"Sorties : {out} (palettes.png" + (", inversion_sources.png, lecture_couleur.png)" if rows else ")"))


if __name__ == "__main__":
    main()
