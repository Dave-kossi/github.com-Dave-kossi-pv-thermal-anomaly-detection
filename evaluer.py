#!/usr/bin/env python3
"""Evaluation chiffree de la methode mathematique, EQUITABLE entre les sources.

Images : uniquement les photos annotees (les annotations ne servent qu'a la mesure), le MEME nombre par
source (--n-par-source, toutes si une source en a moins). Chaque source pese donc autant dans le resultat.

Variantes comparees (seuil NFA <= 1, aucun reglage) :
  "indice t"         : methode mathematique sur l'indice thermique t ;
  "niveau de gris"   : la meme chaine sur le niveau de gris ;
  "gris + fermeture" : niveau de gris avec la meme fermeture 5 x 5 que t ;
  "detecteur local"  : detecteur par la forme des taches ;
  "fusion"           : union de "indice t" et "detecteur local".

Resultats : moyenne sur les sources (chaque source compte pareil) et total, tableau PAR SOURCE,
intervalles de confiance a 95 % par bootstrap stratifie par source (indice t, niveau de gris, ecart gris - t).

    python evaluer.py                     # 20 images annotees par source
    python evaluer.py --n-par-source 0    # toutes les images annotees

Sorties (evaluation_out/) : rapport_evaluation.md, pr.png, exemples.png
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
import metrics as M  # noqa: E402

HERE = Path(__file__).resolve().parent
VARIANTES = ("indice t", "niveau de gris", "gris + fermeture", "detecteur local", "fusion")


def work(row):
    """Toutes les variantes sur une image annotee -> (detections et annotations, erreur eventuelle)."""
    try:
        rgb = np.asarray(Image.open(row["path"]).convert("RGB"))
        h, w = rgb.shape[:2]
        prep = MM.prepare(rgb)
        b, s, info = MM.detect(rgb, "t", prep=prep)
        det = {"indice t": (b, s),
               "niveau de gris": MM.detect(rgb, "luminance", prep=prep)[:2],
               "gris + fermeture": MM.detect(rgb, "gris_ferme", prep=prep)[:2],
               "detecteur local": MM.detect_local(rgb, prep)[:2],
               "fusion": MM.fusion(rgb, prep)[:2]}
        return {"file": row["file"], "path": row["path"], "source": row["source"],
                "gt": M.gt_boxes_px(row["label_file"], w, h), "det": det, "info": info}, None
    except Exception as e:  # une image illisible ne doit pas tout arreter
        return None, {"file": row.get("file"), "error": f"{type(e).__name__}: {e}"}


def recs(res, v):
    """Resultats d'une variante au format attendu par metrics.evaluate()."""
    return [{"pred": np.asarray(r["det"][v][0]).reshape(-1, 4), "scores": np.asarray(r["det"][v][1], float),
             "gt": r["gt"]} for r in res]


def fausses_alertes(rc):
    """Nombre moyen par image de detections (NFA <= 1) sans annotation correspondante (IoU >= 0,3)."""
    n = 0
    for r in rc:
        k = r["scores"] >= 0
        tp, _ = M.match_image(r["pred"][k], r["scores"][k], r["gt"], "iou", 0.3)
        n += int((~tp).sum())
    return n / max(len(rc), 1)


def mesures(rc):
    """Mesures au seuil NFA <= 1 (score >= 0) ; AP sur toute la courbe. Critere principal : le centre."""
    ec = M.evaluate(rc, "center", 0, 0.0)
    e3 = M.evaluate(rc, "iou", 0.3, 0.0)
    return {"rappel": ec["recall"], "precision": ec["precision"], "AP": ec["ap"],
            "AP IoU>=0,3": e3["ap"], "fausses alertes / image": fausses_alertes(rc)}


def md(df):
    """Tableau en Markdown (ou en texte si le module tabulate manque)."""
    try:
        return df.to_markdown()
    except ImportError:
        return "```\n" + df.to_string() + "\n```"


def main():
    ap = argparse.ArgumentParser(description="Evaluation equitable entre les sources (images annotees)")
    ap.add_argument("--images", default=str(DN.IMAGES), help="dossier des images (defaut : images/)")
    ap.add_argument("--n-par-source", type=int, default=20, help="images annotees par source (0 = toutes)")
    ap.add_argument("--sources", nargs="+", default=None, help="sources gardees (defaut : toutes)")
    ap.add_argument("--seed", type=int, default=14571, help="graine du tirage et du bootstrap")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=min(4, max(1, (os.cpu_count() or 2) - 1)))
    ap.add_argument("--out", default=str(HERE / "evaluation_out"))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    rows = DN.tirer(a.images, a.n_par_source, a.seed, a.sources, annotees=True)
    if not rows:
        raise SystemExit(f"Aucune image annotee dans {a.images} : l'evaluation chiffree a besoin des fichiers .txt. "
                         "Pour les images sans annotation, lance  python diagnostic.py")
    sans = sorted({r["source"] for r in DN.inventaire(a.images, a.sources)} - {r["source"] for r in rows})
    print(f"{len(rows)} images annotees, " + ", ".join(f"{s} = {sum(r['source'] == s for r in rows)}"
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
    sources = sorted({r["source"] for r in res})
    par_src = {s: [r for r in res if r["source"] == s] for s in sources}

    # 1. par source, puis moyenne sur les sources (chaque source compte pareil) et total
    tab_src = {}
    for v in VARIANTES:
        for s in sources:
            m = mesures(recs(par_src[s], v))
            tab_src.setdefault(f"{s} : rappel", {})[v] = m["rappel"]
            tab_src.setdefault(f"{s} : fausses alertes / image", {})[v] = m["fausses alertes / image"]
            tab_src.setdefault(f"{s} : AP", {})[v] = m["AP"]
    st = pd.DataFrame(tab_src).T
    moy = {v: {k: float(np.mean([mesures(recs(par_src[s], v))[k] for s in sources]))
               for k in ("rappel", "precision", "AP", "fausses alertes / image")} for v in VARIANTES}
    tot = {v: mesures(recs(res, v)) for v in VARIANTES}
    t_moy = pd.DataFrame(moy).T.round(3)
    t_tot = pd.DataFrame(tot).T.round(3)

    # 2. bootstrap stratifie par source : indice t, niveau de gris, ecart (memes tirages)
    rng = np.random.default_rng(a.seed)
    idx_src = {s: [i for i, r in enumerate(res) if r["source"] == s] for s in sources}
    R = {v: recs(res, v) for v in ("indice t", "niveau de gris")}
    bs = {v: {"rappel": [], "AP": []} for v in R}
    for _ in range(a.n_boot):
        tirage = [rng.choice(idx_src[s], size=len(idx_src[s]), replace=True) for s in sources]
        for v in R:
            vals = {"rappel": [], "AP": []}
            for ii in tirage:
                e = M.evaluate([R[v][i] for i in ii], "center", 0, 0.0)
                vals["rappel"].append(e["recall"]); vals["AP"].append(e["ap"])
            bs[v]["rappel"].append(np.mean(vals["rappel"])); bs[v]["AP"].append(np.mean(vals["AP"]))
    ic = {}
    for v in R:
        for k in ("rappel", "AP"):
            x = np.asarray(bs[v][k])
            ic.setdefault(v, {})[k] = f"{moy[v][k]:.3f} [{np.quantile(x, .025):.3f} ; {np.quantile(x, .975):.3f}]"
    for k in ("rappel", "AP"):
        d = np.asarray(bs["niveau de gris"][k]) - np.asarray(bs["indice t"][k])
        ic.setdefault("ecart gris - t", {})[k] = (f"{moy['niveau de gris'][k] - moy['indice t'][k]:+.3f} "
                                                  f"[{np.quantile(d, .025):+.3f} ; {np.quantile(d, .975):+.3f}]")
    t_ic = pd.DataFrame(ic).T

    info = pd.DataFrame([r["info"] for r in res])
    L = [f"# Evaluation equitable entre les sources - {len(res)} images annotees (graine {a.seed})\n",
         "- Le meme nombre d'images par source (toutes si une source en a moins) : "
         + ", ".join(f"{s} = {len(par_src[s])}" for s in sources) + f" | erreurs : {len(errs)}",
         f"- Anomalies annotees : {sum(len(r['gt']) for r in res)} ; seuil NFA <= 1, aucun reglage ; "
         "critere principal : le centre de la detection tombe dans l'annotation (ou l'inverse).",
         ("- Sources sans image annotee (diagnostic seulement, voir diagnostic.py) : " + ", ".join(sans)) if sans else "",
         "\n## Moyenne sur les sources (chaque source compte pareil)\n", md(t_moy) + "\n",
         "## Intervalles de confiance a 95 % (bootstrap stratifie par source, memes tirages)\n", md(t_ic) + "\n",
         "- Si l'intervalle de l'ecart ne contient pas 0, la difference n'est pas due au hasard du tirage.\n",
         "## Resultats par source\n", md(st.round(3)) + "\n",
         "## Total (toutes les images ensemble)\n", md(t_tot) + "\n",
         "## Verification de l'hypothese gaussienne (indice t)\n",
         f"- Part des pixels a z > 3 : mediane {100 * info['part_z_sup_3'].median():.2f} % ; a z < -3 : "
         f"{100 * info['part_z_inf_moins3'].median():.2f} % (loi normale : 0,13 % de chaque cote).\n"]
    (out / "rapport_evaluation.md").write_text("\n".join(x for x in L if x != "") + "\n", encoding="utf-8")
    if errs:
        pd.DataFrame(errs).to_csv(out / "erreurs.csv", index=False)

    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    for v in VARIANTES:
        e = M.evaluate(recs(res, v), "center", 0)
        _, p, r = e["curve"]
        ax.plot(r, p, lw=1.6, label=f"{v} (AP {e['ap']:.3f})")
        ax.plot(tot[v]["rappel"], tot[v]["precision"], "o", color=ax.lines[-1].get_color())
    ax.set_xlabel("rappel (critere du centre)"); ax.set_ylabel("precision"); ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
    ax.set_title("Courbes precision-rappel (point : NFA <= 1)", fontsize=10); ax.legend(fontsize=8); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(out / "pr.png", dpi=130); plt.close(fig)

    ex = [next((r for r in par_src[s] if len(r["gt"])), None) for s in sources]
    ex = [r for r in ex if r is not None]
    if ex:
        fig, axes = plt.subplots(1, len(ex), figsize=(3.6 * len(ex), 3.9), squeeze=False)
        for ax, r in zip(axes[0], ex):
            ax.imshow(np.asarray(Image.open(r["path"]).convert("RGB"))); ax.axis("off")
            for b in r["gt"]:
                ax.add_patch(plt.Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], fill=False, ec="cyan", lw=1.2))
            for v, c in (("indice t", "lime"), ("detecteur local", "red")):
                for b, s in zip(*r["det"][v]):
                    if s >= 0:
                        ax.add_patch(plt.Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], fill=False, ec=c,
                                                   ls="--", lw=1.2))
            ax.set_title(r["source"], fontsize=10)
        fig.suptitle("cyan = annotation, vert = indice t, rouge = detecteur local (NFA <= 1)", fontsize=10)
        fig.tight_layout(rect=(0, 0, 1, 0.93)); fig.savefig(out / "exemples.png", dpi=110); plt.close(fig)
    print("\n".join(L))
    print(f"Sorties : {out}")


if __name__ == "__main__":
    main()
