#!/usr/bin/env python3
"""Donnees : inventaire des images par source et tirage equitable.

Toutes les images du dossier images/ sont parcourues, sous-dossiers compris (par exemple train/ et test/,
chacun avec images/ et labels/).
  - la source d'une image est le debut de son nom (1_guangfu, 4_mix, 6_Beatrix...) ;
  - une seule image est gardee par photo d'origine (les copies Roboflow ont le meme nom avant ".rf.") ;
  - une image est annotee si son fichier .txt existe (a cote, ou dans le dossier labels/ voisin).

Fonctions : inventaire(), tirer() (le meme nombre d'images par source), lire_annotation().
En ligne de commande : tableau par source, ecrit dans donnees_report.md.

    python donnees.py
    python donnees.py --images D:/mon_dataset
"""
import argparse
import random
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

RACINE = Path(__file__).resolve().parent
IMAGES = RACINE / "images"
EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def source_de(nom):
    """Source d'une image : les deux premiers mots de son nom (ex. 4_mix)."""
    return "_".join(Path(nom).stem.split("_")[:2])


def photo_de(nom):
    """Photo d'origine : le nom avant ".rf." (commun a toutes les copies Roboflow)."""
    return re.split(r"\.rf\.", Path(nom).stem)[0]


def _annotation(img):
    """Fichier .txt de l'image : a cote, ou dans le dossier labels/ voisin."""
    candidats = [img.with_suffix(".txt")]
    parts = list(img.with_suffix(".txt").parts)
    if "images" in parts[:-1]:                                    # .../images/x.jpg -> .../labels/x.txt
        i = len(parts) - 2 - parts[:-1][::-1].index("images")
        candidats.append(Path(*parts[:i], "labels", *parts[i + 1:]))
    for c in candidats:
        if c.exists():
            return c
    return None


def inventaire(dossier=None, sources=None):
    """Une entree par photo d'origine : {file, path, source, photo, label_file (ou None), n_copies}.
    Si une photo a plusieurs copies, on garde de preference une copie annotee."""
    dossier = Path(dossier) if dossier else IMAGES
    photos = {}
    for p in sorted(dossier.rglob("*")):
        if p.suffix.lower() not in EXT or not p.is_file():
            continue
        src = source_de(p.name)
        if sources and src not in sources:
            continue
        base = photo_de(p.name)
        lab = _annotation(p)
        r = photos.get(base)
        if r is None:
            photos[base] = {"file": p.name, "path": str(p), "source": src, "photo": base,
                            "label_file": str(lab) if lab else None, "n_copies": 1}
        else:
            r["n_copies"] += 1
            if r["label_file"] is None and lab is not None:
                r.update(file=p.name, path=str(p), label_file=str(lab))
    return list(photos.values())


def tirer(dossier=None, n_par_source=20, seed=14571, sources=None, annotees=False):
    """Tirage equitable : n_par_source photos d'origine au hasard dans chaque source (toutes si elle en a moins).

    annotees=True : seulement les photos annotees. n_par_source = 0 : toutes les photos."""
    par_source = defaultdict(list)
    for r in inventaire(dossier, sources):
        if annotees and r["label_file"] is None:
            continue
        par_source[r["source"]].append(r)
    rng = random.Random(seed)
    choix = []
    for s in sorted(par_source):
        v = sorted(par_source[s], key=lambda r: r["photo"])
        rng.shuffle(v)
        choix += v[:n_par_source] if n_par_source else v
    return choix


def lire_annotation(label_path: Path):
    """Lit un fichier d'annotation -> (liste de boites {class, cx, cy, w, h} normalisees, nombre de lignes invalides).

    Accepte les boites (classe cx cy w h) et les polygones (classe x1 y1 x2 y2 ...), ramenes a leur boite englobante."""
    objs, invalid = [], 0
    try:
        text = label_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return objs, 1
    for line in text.splitlines():
        t = line.split()
        if not t:
            continue
        try:
            vals = [float(v) for v in t]
            c = int(vals[0])
            if vals[0] != c or c < 0:
                raise ValueError("classe non entiere")
            coords = vals[1:]
            if len(coords) == 4:                                   # boite : cx cy w h
                cx, cy, w, h = coords
                poly = False
            elif len(coords) >= 6 and len(coords) % 2 == 0:        # polygone : x1 y1 x2 y2 ...
                xs, ys = np.array(coords[0::2]), np.array(coords[1::2])
                if xs.min() < 0 or ys.min() < 0 or xs.max() > 1 or ys.max() > 1:
                    raise ValueError("polygone hors image")
                cx, cy = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2
                w, h = xs.max() - xs.min(), ys.max() - ys.min()
                poly = True
            else:
                raise ValueError("nombre de champs inattendu")
            if not (0 <= cx <= 1 and 0 <= cy <= 1 and 0 < w <= 1 and 0 < h <= 1):
                raise ValueError("coordonnees hors limites")
            objs.append({"class": c, "cx": cx, "cy": cy, "w": w, "h": h, "polygon": poly})
        except (ValueError, IndexError):
            invalid += 1
    return objs, invalid


def md(df):
    """Tableau en Markdown (ou en texte si le module tabulate manque)."""
    try:
        return df.to_markdown()
    except ImportError:
        return "```\n" + df.to_string() + "\n```"


def main():
    ap = argparse.ArgumentParser(description="Inventaire des images par source")
    ap.add_argument("--images", default=str(IMAGES), help="dossier des images (defaut : images/)")
    ap.add_argument("--out", default=str(RACINE / "donnees_report.md"))
    a = ap.parse_args()
    root = Path(a.images).resolve()
    if not root.is_dir():
        raise SystemExit(f"Dossier introuvable : {root}")
    n_img = sum(1 for p in root.rglob("*") if p.suffix.lower() in EXT and p.is_file())
    inv = inventaire(root)
    if not inv:
        raise SystemExit(f"Aucune image dans {root}")
    rows = []
    for r in inv:
        n_ano = len(lire_annotation(Path(r["label_file"]))[0]) if r["label_file"] else 0
        rows.append({**r, "annotee": r["label_file"] is not None, "anomalies": n_ano})
    df = pd.DataFrame(rows)
    tab = df.groupby("source").agg(images=("n_copies", "sum"), photos_origine=("photo", "size"),
                                   photos_annotees=("annotee", "sum"), anomalies_annotees=("anomalies", "sum"))
    tab.loc["Total"] = tab.sum()
    L = [f"# Donnees - {root}\n",
         f"- Fichiers image : {n_img} | photos d'origine (une par photo, copies Roboflow regroupees) : {len(df)}",
         f"- Photos annotees : {int(df['annotee'].sum())} | anomalies annotees : {int(df['anomalies'].sum())}\n",
         "## Par source\n", md(tab.astype(int)) + "\n",
         "- Le diagnostic (`diagnostic.py`) utilise toutes les photos, annotees ou non : le meme nombre par source.",
         "- L'evaluation chiffree (`evaluer.py`) n'utilise que les photos annotees : le meme nombre par source.",
         "- Une source sans photo annotee ne peut etre que diagnostiquee (pas de rappel ni de precision).\n"]
    Path(a.out).write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    print(f"Rapport : {a.out}")


if __name__ == "__main__":
    main()
