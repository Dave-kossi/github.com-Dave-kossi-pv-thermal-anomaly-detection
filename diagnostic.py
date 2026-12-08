#!/usr/bin/env python3
"""Diagnostic par source, SANS annotation : ce qui rend chaque source facile ou difficile pour la methode.

Toutes les photos d'origine sont utilisables, annotees ou non (par exemple tout le dossier train/), avec le
MEME nombre d'images par source (--n-par-source). Pour chaque image, on mesure :
  - la palette reconnue et la distance des couleurs a cette palette (palette reconnue si distance <= 20) ;
  - si la grille des cellules a pu etre mesuree, et la taille de cellule p ;
  - si la recherche a pu etre limitee aux modules, et la part de l'image couverte par les modules ;
  - les queues de la carte z (part des pixels a z > 3 et a z < -3 ; loi normale : 0,13 % de chaque cote) ;
  - le nombre de detections par image (indice t, niveau de gris, detecteur local), au seuil NFA <= 1.
Puis, par source : un resume et la liste des difficultes reperees.

    python diagnostic.py                       # 30 images par source, tout le dossier images/
    python diagnostic.py --images images/train --n-par-source 50

Sorties (diagnostic_out/) : rapport_diagnostic.md, diagnostic_images.csv, exemples_sources.png
"""
import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402

import donnees as DN  # noqa: E402
import methode_maths as MM  # noqa: E402
import thermique as th  # noqa: E402

HERE = Path(__file__).resolve().parent
DIST_RECONNUE = 20.0          # palette reconnue si la distance moyenne des couleurs est <= 20 (sur 255)


def work(row):
    """Mesures de diagnostic sur une image -> (ligne de resultats, erreur eventuelle)."""
    try:
        rgb = np.asarray(Image.open(row["path"]).convert("RGB"))
        prep = MM.prepare(rgb)
        t, valid, mask, p, pconf, lum, pal = prep
        _, dist, toutes = th.choose_palette(rgb, th.PALETTES)
        bt, st, info = MM.detect(rgb, "t", prep=prep)
        bg, sg, _ = MM.detect(rgb, "luminance", prep=prep)
        bl, sl, _ = MM.detect_local(rgb, prep)
        return {"file": row["file"], "path": row["path"], "source": row["source"],
                "annotee": row["label_file"] is not None, "palette": pal, "distance_palette": dist,
                "palette_reconnue": dist <= DIST_RECONNUE, "grille_mesuree": pconf == "mesuree", "p_px": p,
                "domaine_modules": info["domaine"] == "modules", "couverture_modules": float(mask.mean()),
                "z_sup_3": info["part_z_sup_3"], "z_inf_moins3": info["part_z_inf_moins3"],
                "det_t": int((np.asarray(st) >= 0).sum()), "det_gris": int((np.asarray(sg) >= 0).sum()),
                "det_local": int((np.asarray(sl) >= 0).sum())}, None
    except Exception as e:  # une image illisible ne doit pas tout arreter
        return None, {"file": row.get("file"), "error": f"{type(e).__name__}: {e}"}


def difficultes(g):
    """Difficultes reperees pour une source (g : lignes de ses images)."""
    d = []
    if (~g["palette_reconnue"]).mean() > 0.5:
        d.append("palette mal reconnue : l'indice t est faux sur la plupart des images")
    elif (~g["palette_reconnue"]).mean() > 0.2:
        d.append("palette parfois mal reconnue")
    if (~g["grille_mesuree"]).mean() > 0.3:
        d.append("grille des cellules souvent non mesurable (gros plans, flou) : taille p par defaut")
    if (~g["domaine_modules"]).mean() > 0.3:
        d.append("modules souvent non reconnus : recherche sur toute l'image (sol, routes, allees)")
    elif g["couverture_modules"].median() > 0.85:
        d.append("masque des modules tres large : il englobe probablement les allees")
    if g["z_inf_moins3"].median() > 0.05:
        d.append("beaucoup de pixels tres froids dans le domaine (allees, ombres) : seuil releve")
    if g["z_sup_3"].median() > 0.05:
        d.append("beaucoup de pixels tres chauds hors points chauds (sol, routes, reflets) : risque de fausses alertes")
    if g["det_gris"].mean() > 2 * max(g["det_t"].mean(), 0.5):
        d.append("le niveau de gris detecte beaucoup plus que t : fausses alertes probables")
    return d or ["aucune difficulte particuliere reperee"]


def md(df):
    """Tableau en Markdown (ou en texte si le module tabulate manque)."""
    try:
        return df.to_markdown()
    except ImportError:
        return "```\n" + df.to_string() + "\n```"


def main():
    ap = argparse.ArgumentParser(description="Diagnostic par source, sans annotation")
    ap.add_argument("--images", default=str(DN.IMAGES), help="dossier des images (defaut : images/, sous-dossiers compris)")
    ap.add_argument("--n-par-source", type=int, default=30, help="images par source (0 = toutes)")
    ap.add_argument("--sources", nargs="+", default=None)
    ap.add_argument("--seed", type=int, default=14571)
    ap.add_argument("--workers", type=int, default=min(4, max(1, (os.cpu_count() or 2) - 1)))
    ap.add_argument("--out", default=str(HERE / "diagnostic_out"))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rows = DN.tirer(a.images, a.n_par_source, a.seed, a.sources, annotees=False)
    if not rows:
        raise SystemExit(f"Aucune image dans {a.images}")
    print(f"{len(rows)} images : " + ", ".join(f"{s} = {sum(r['source'] == s for r in rows)}"
                                              for s in sorted({r['source'] for r in rows})))
    it = ProcessPoolExecutor(a.workers).map(work, rows, chunksize=2) if a.workers > 1 else map(work, rows)
    try:
        from tqdm import tqdm
        it = tqdm(it, total=len(rows), unit="img")
    except ImportError:
        pass
    res, errs = [], []
    for r, e in it:
        res += [r] if r else []
        errs += [e] if e else []
    df = pd.DataFrame(res)
    df.to_csv(out / "diagnostic_images.csv", index=False)

    g = df.groupby("source")
    tab = pd.DataFrame({
        "images": g.size(),
        "annotees": g["annotee"].sum(),
        "palette la plus choisie": g["palette"].agg(lambda x: x.value_counts().index[0]),
        "distance a la palette (mediane)": g["distance_palette"].median().round(1),
        "palette reconnue (%)": (100 * g["palette_reconnue"].mean()).round(0),
        "grille mesuree (%)": (100 * g["grille_mesuree"].mean()).round(0),
        "p median (px)": g["p_px"].median().round(1),
        "recherche limitee aux modules (%)": (100 * g["domaine_modules"].mean()).round(0),
        "pixels z > 3 (%, mediane)": (100 * g["z_sup_3"].median()).round(2),
        "pixels z < -3 (%, mediane)": (100 * g["z_inf_moins3"].median()).round(2),
        "detections / image (t)": g["det_t"].mean().round(2),
        "detections / image (gris)": g["det_gris"].mean().round(2),
        "detections / image (local)": g["det_local"].mean().round(2),
    })
    L = [f"# Diagnostic par source (sans annotation) - {len(df)} images, le meme nombre par source (graine {a.seed})\n",
         f"- Palette reconnue si la distance moyenne des couleurs a la palette est <= {DIST_RECONNUE:.0f} (sur 255).",
         "- Loi normale : 0,13 % des pixels a z > 3 et autant a z < -3 ; au-dela, les queues sont plus lourdes.",
         f"- Erreurs de lecture : {len(errs)}\n",
         "## Resume par source\n", md(tab.T) + "\n",
         "## Difficultes reperees par source\n"]
    for s, gg in g:
        L.append(f"**{s}** ({len(gg)} images) :")
        L += [f"- {x}" for x in difficultes(gg)]
        L.append("")
    (out / "rapport_diagnostic.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    if errs:
        pd.DataFrame(errs).to_csv(out / "erreurs.csv", index=False)

    # une image par source : detections (t en vert, gris en orange) et domaine de recherche
    srcs = sorted(df["source"].unique())
    fig, axes = plt.subplots(2, len(srcs), figsize=(3.3 * len(srcs), 6.8), squeeze=False)
    for k, s in enumerate(srcs):
        r = df[df["source"] == s].iloc[0]
        rgb = np.asarray(Image.open(r["path"]).convert("RGB"))
        prep = MM.prepare(rgb)
        t, valid, mask, p, pconf, lum, pal = prep
        dom, _ = MM.domain(valid, mask, p)
        ax = axes[0, k]; ax.imshow(rgb); ax.axis("off"); ax.set_title(s, fontsize=10)
        for rep, c in (("t", "lime"), ("luminance", "orange")):
            b, sc, _ = MM.detect(rgb, rep, prep=prep)
            for bb, ss in zip(b, sc):
                if ss >= 0:
                    ax.add_patch(plt.Rectangle((bb[0], bb[1]), bb[2] - bb[0], bb[3] - bb[1], fill=False, ec=c, lw=1.2))
        ax = axes[1, k]; ax.imshow(t, cmap="gray"); ax.axis("off")
        ax.imshow(np.ma.masked_where(~dom, dom), cmap="cool", alpha=0.3)
        ax.set_title(f"{pal}, dist. {r['distance_palette']:.0f}\np = {p:.0f} px ({pconf})", fontsize=8)
    fig.suptitle("Haut : detections (vert = indice t, orange = niveau de gris). "
                 "Bas : indice t et zone de recherche (rose).", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig(out / "exemples_sources.png", dpi=110); plt.close(fig)
    print("\n".join(L))
    print(f"Sorties : {out}")


if __name__ == "__main__":
    main()
