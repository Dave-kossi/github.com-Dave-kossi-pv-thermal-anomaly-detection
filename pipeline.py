#!/usr/bin/env python3
"""De l'image au rapport d'inspection : detection, mesures, image annotee, tableau et rapport.

    detection (methode_maths.py)  ->  mesures (thermique.py)  ->  rapport

Detecteurs : la methode mathematique sur l'indice t ou sur le niveau de gris, ou le detecteur local.
Le rapport est produit par un systeme deterministe (regles fixes), a partir des seules mesures : il n'avance
aucune cause et ne donne aucune temperature.

Utilise par app.py ; en ligne de commande, traite une image ou un dossier :
    python pipeline.py DOSSIER_D_IMAGES --detecteur maths --out rapport_out
"""
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import methode_maths as MM
import thermique as th

RACINE = Path(__file__).resolve().parent

SEV_ORDER = {"elevee": 0, "moderee": 1, "faible": 2}
SEV_COLOR = {"elevee": (220, 38, 38), "moderee": (234, 120, 12), "faible": (250, 204, 21)}
ALERT_COLOR = (160, 160, 160)
NOM_SEV = {"elevee": "élevée", "moderee": "modérée", "faible": "faible"}


class MathDetector:
    """Detecteur utilise par l'application : renvoie les detections a NFA <= 1 et leur score -log10 NFA.

    rep : "t" (indice thermique), "luminance" (niveau de gris) ou "local" (detecteur local)."""

    NOMS = {"t": "méthode mathématique (indice t)", "luminance": "méthode mathématique (niveau de gris)",
            "local": "détecteur local (forme)"}

    def __init__(self, rep="t"):
        self.rep = rep
        self.name = self.NOMS[rep]
        self.score_label = "-log10 NFA"

    def __call__(self, rgb):
        b, s, _ = MM.detect_local(rgb) if self.rep == "local" else MM.detect(rgb, self.rep)
        keep = np.asarray(s) >= 0
        return [list(map(float, x)) for x in np.asarray(b).reshape(-1, 4)[keep]], [float(x) for x in np.asarray(s)[keep]]


def analyze(rgb, detector=None, boxes=None, scores=None, default_pitch=25.0):
    """Analyse complete d'une image RGB : detection (ou boites fournies), puis mesures de chaque anomalie."""
    if boxes is None:
        if detector is None:
            raise ValueError("ni detecteur ni boites fournis")
        boxes, scores = detector(rgb)
    scores = scores if scores is not None else [1.0] * len(boxes)
    recs, info, extra = th.analyze_image(rgb, boxes, scores, "v2", default_pitch)
    # tri : anomalies fiables d'abord, puis par severite, puis par contraste
    recs.sort(key=lambda r: (r["alerte_hors_module"] or r["alerte_contraste_faible"],
                             SEV_ORDER.get(r["severite"], 3), -r["z_pic"]))
    for i, r in enumerate(recs, 1):
        r["num"] = i
    det = {"detecteur": getattr(detector, "name", "boites fournies"),
           "score": getattr(detector, "score_label", "score")}
    return {"anomalies": recs, "image": {**info, "height": rgb.shape[0], "width": rgb.shape[1]}, "extra": extra,
            "detection": det}


def facts(result, name):
    """Faits mesures sur l'image, seule matiere utilisee pour rediger le rapport."""
    im = result["image"]
    an = []
    for r in result["anomalies"]:
        an.append({
            "numero": r["num"],
            "confiance_detection": round(float(r["score"]), 2),
            "contraste_z": round(float(r["z_pic"]), 1),
            "severite_relative": r["severite"],
            "etendue_cellules": None if not np.isfinite(r["etendue_cellules"]) else round(float(r["etendue_cellules"]), 2),
            "position": r["position"],
            "distance_bord_cellules": None if not np.isfinite(r.get("dist_bord_cells", np.nan))
            else round(float(r["dist_bord_cells"]), 1),
            "alerte_contraste_faible": bool(r["alerte_contraste_faible"]),
            "alerte_hors_module": bool(r["alerte_hors_module"]),
            "boite_px": [int(round(r[k])) for k in ("x1", "y1", "x2", "y2")],
        })
    return {
        "image": name,
        "detecteur": result.get("detection", {}).get("detecteur", "inconnu"),
        "nature_du_score": result.get("detection", {}).get("score", "score"),
        "dimensions_px": [im["width"], im["height"]],
        "palette": im["palette"],
        "palette_fiable": bool(im["palette_dist"] <= 15),
        "taille_cellule_px": None if not np.isfinite(im["pitch_px"]) else round(float(im["pitch_px"]), 1),
        "couverture_modules": round(float(im["mask_coverage"]), 2),
        "nombre_anomalies": len(an),
        "anomalies": an,
        "definitions": {
            "contraste_z": "ecart de chaleur de la zone au module voisin, divise par la variabilite normale de ce "
                           "module (ecart absolu median). Mesure relative, sans unite, jamais en degres.",
            "severite_relative": "faible si z < 5, moderee si 5 <= z < 10, elevee si z >= 10",
            "etendue_cellules": "surface de la zone chaude mesuree, en nombre de cellules photovoltaiques",
        },
    }


def _font(size):
    """Police lisible disponible sur la machine, sinon police par defaut."""
    for name in ("DejaVuSans-Bold.ttf", "Arial Bold.ttf", "arialbd.ttf", "Arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def draw(rgb, result):
    """Image annotee : anomalies numerotees, couleur = severite relative, gris = a confirmer."""
    im = Image.fromarray(rgb).convert("RGB")
    scale = max(1, int(round(900 / max(im.size))))
    if scale > 1:
        im = im.resize((im.width * scale, im.height * scale), Image.NEAREST)
    d = ImageDraw.Draw(im)
    f = _font(max(12, int(0.022 * max(im.size))))
    lw = max(2, int(0.004 * max(im.size)))
    for r in result["anomalies"]:
        alert = r["alerte_hors_module"] or r["alerte_contraste_faible"]
        col = ALERT_COLOR if alert else SEV_COLOR.get(r["severite"], (255, 255, 255))
        x1, y1, x2, y2 = [v * scale for v in (r["x1"], r["y1"], r["x2"], r["y2"])]
        d.rectangle([x1, y1, x2, y2], outline=col, width=lw)
        lab = str(r["num"])
        tb = d.textbbox((0, 0), lab, font=f)
        tw, th_ = tb[2] - tb[0], tb[3] - tb[1]
        ty = y1 - th_ - 6 if y1 - th_ - 6 > 0 else y2 + 2
        d.rectangle([x1, ty, x1 + tw + 8, ty + th_ + 6], fill=col)
        d.text((x1 + 4, ty + 1), lab, fill=(0, 0, 0), font=f)
    return im


def table(result):
    """Tableau des anomalies, pour l'interface et l'export CSV."""
    import pandas as pd
    rows = []
    for r in result["anomalies"]:
        al = [a for a, k in (("contraste faible", "alerte_contraste_faible"), ("hors module", "alerte_hors_module"))
              if r[k]]
        rows.append({"n°": r["num"], "sévérité relative": r["severite"], "contraste z": round(float(r["z_pic"]), 1),
                     "étendue (cellules)": round(float(r["etendue_cellules"]), 2)
                     if np.isfinite(r["etendue_cellules"]) else None,
                     "position": r["position"], "alertes": ", ".join(al) or "aucune",
                     "score de détection": round(float(r["score"]), 2),
                     "boîte (px)": f"{int(r['x1'])},{int(r['y1'])},{int(r['x2'])},{int(r['y2'])}"})
    return pd.DataFrame(rows)


# =========================================================================== rapport
def _fmt(x, nd=1):
    return "n.d." if x is None else f"{x:.{nd}f}".replace(".", ",")


def rapport_deterministe(f):
    """Systeme deterministe : les memes mesures donnent toujours le meme rapport."""
    an = f["anomalies"]
    ok = [a for a in an if not (a["alerte_contraste_faible"] or a["alerte_hors_module"])]
    alert = [a for a in an if a["alerte_contraste_faible"] or a["alerte_hors_module"]]
    sev = {s: sum(a["severite_relative"] == s for a in ok) for s in ("elevee", "moderee", "faible")}
    L = [f"# Rapport d'inspection thermographique — {f['image']}", ""]
    L += ["## Synthèse", ""]
    if not an:
        L += ["Aucune anomalie n'a été détectée sur cette image au seuil de détection retenu.", ""]
    else:
        top = max(ok, key=lambda a: a["contraste_z"]) if ok else None
        L += [f"{len(an)} anomalie(s) détectée(s), dont {len(ok)} mesurée(s) de façon fiable "
              f"({sev['elevee']} de sévérité relative élevée, {sev['moderee']} modérée, {sev['faible']} faible)."
              + (f" La plus marquée est l'anomalie n° {top['numero']} (contraste z = {_fmt(top['contraste_z'])})."
                 if top else ""), ""]
    L += ["## Priorités d'intervention", ""]
    if ok:
        for i, a in enumerate(ok, 1):
            et = f", étendue d'environ {_fmt(a['etendue_cellules'], 2)} cellule(s)" if a["etendue_cellules"] is not None else ""
            L.append(f"{i}. Anomalie n° {a['numero']} : contraste z = {_fmt(a['contraste_z'])} "
                     f"(sévérité relative {NOM_SEV.get(a['severite_relative'], a['severite_relative'])}){et}, {a['position']}.")
    else:
        L.append("Aucune anomalie fiable à prioriser.")
    L += ["", "## Anomalies à confirmer", ""]
    if alert:
        for a in alert:
            why = " et ".join(w for w, k in (("contraste faible", "alerte_contraste_faible"),
                                              ("hors du masque des modules", "alerte_hors_module")) if a[k])
            L.append(f"- Anomalie n° {a['numero']} (z = {_fmt(a['contraste_z'])}) : {why}.")
    else:
        L.append("Aucune.")
    L += ["", "## Limites", "",
          "Les mesures sont relatives au module voisin (contraste z), sans données radiométriques : aucune température "
          "en degrés ni diagnostic de cause n'est établi. Une vérification sur site est recommandée pour les "
          "anomalies prioritaires." + ("" if f["palette_fiable"] else
                                         " La palette de couleurs de cette image est mal reconnue : les mesures "
                                         "sont à prendre avec prudence."), ""]
    return "\n".join(L)


def write_report(f):
    """Rapport d'inspection d'une image, a partir de ses faits mesures."""
    return rapport_deterministe(f)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Images -> detection -> mesures -> rapport")
    ap.add_argument("images", help="une image ou un dossier d'images")
    ap.add_argument("--out", default=str(RACINE / "rapport_out"))
    ap.add_argument("--detecteur", choices=["maths", "gris", "local"], default="maths",
                    help="maths (sur t), gris (sur le niveau de gris) ou local (forme des taches)")
    a = ap.parse_args()
    det = MathDetector({"maths": "t", "gris": "luminance", "local": "local"}[a.detecteur])
    src = Path(a.images)
    files = [src] if src.is_file() else sorted(p for p in src.iterdir()
                                              if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"})
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    for f in files:
        rgb = np.asarray(Image.open(f).convert("RGB"))
        res = analyze(rgb, det)
        draw(rgb, res).save(out / f"{f.stem}_annotee.png")
        table(res).to_csv(out / f"{f.stem}_anomalies.csv", index=False)
        txt = write_report(facts(res, f.name))
        (out / f"{f.stem}_rapport.md").write_text(txt, encoding="utf-8")
        print(f"{f.name} : {len(res['anomalies'])} anomalie(s)")
