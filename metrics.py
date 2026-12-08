#!/usr/bin/env python3
"""Mesures de performance, communes a toutes les variantes.

Appariement glouton par score decroissant ; une annotation ne peut etre trouvee qu'une fois. Deux criteres :
  - "center" : le centre de la detection tombe dans l'annotation, ou l'inverse (critere principal) ;
  - "iou"    : IoU >= seuil (0,3 par defaut).
Mesures : precision, rappel et F1 a un seuil ; AP = aire sous l'enveloppe decroissante de la courbe
precision-rappel.
"""
from pathlib import Path

import numpy as np
import pandas as pd


# ----------------------------------------------------------------------------- appariement
def iou_matrix(a, b):
    """a (N, 4), b (M, 4) en x1 y1 x2 y2 -> IoU (N, M)."""
    a, b = np.asarray(a, float).reshape(-1, 4), np.asarray(b, float).reshape(-1, 4)
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)))
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0]); iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2]); iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    area = lambda r: (r[:, 2] - r[:, 0]) * (r[:, 3] - r[:, 1])
    return inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-9)


def center_matrix(pred, gt):
    """Score de proximite (N, M) : > 0 si le centre de l'une tombe dans l'autre, plus grand si plus proche."""
    p, g = np.asarray(pred, float).reshape(-1, 4), np.asarray(gt, float).reshape(-1, 4)
    if not len(p) or not len(g):
        return np.zeros((len(p), len(g)))
    pc = (p[:, :2] + p[:, 2:]) / 2
    gc = (g[:, :2] + g[:, 2:]) / 2
    # pred_in_gt[i, j] : centre de la prediction i dans l'annotation j ; gt_in_pred[i, j] : l'inverse
    pred_in_gt = ((pc[:, None, 0] >= g[None, :, 0]) & (pc[:, None, 0] <= g[None, :, 2]) &
                  (pc[:, None, 1] >= g[None, :, 1]) & (pc[:, None, 1] <= g[None, :, 3]))
    gt_in_pred = ((gc[None, :, 0] >= p[:, None, 0]) & (gc[None, :, 0] <= p[:, None, 2]) &
                  (gc[None, :, 1] >= p[:, None, 1]) & (gc[None, :, 1] <= p[:, None, 3]))
    d = np.linalg.norm(pc[:, None, :] - gc[None, :, :], axis=-1)
    return np.where(pred_in_gt | gt_in_pred, 1.0 / (1.0 + d), 0.0)


def match_image(pred_boxes, scores, gt_boxes, mode="iou", thr=0.3):
    """Retourne (tp, matched_gt) : tp[i] = True si la prediction i (ordre d'entree) est un vrai positif,
    matched_gt[j] = True si l'annotation j est trouvee."""
    pred_boxes = np.asarray(pred_boxes, float).reshape(-1, 4)
    gt_boxes = np.asarray(gt_boxes, float).reshape(-1, 4)
    tp = np.zeros(len(pred_boxes), bool)
    found = np.zeros(len(gt_boxes), bool)
    if not len(pred_boxes) or not len(gt_boxes):
        return tp, found
    if mode == "iou":
        sim = iou_matrix(pred_boxes, gt_boxes)
        ok = sim >= thr
    else:
        sim = center_matrix(pred_boxes, gt_boxes)
        ok = sim > 0
    for i in np.argsort(-np.asarray(scores, float), kind="stable"):
        cand = np.where(ok[i] & ~found)[0]
        if len(cand):
            j = cand[np.argmax(sim[i, cand])]
            tp[i] = found[j] = True
    return tp, found


# ----------------------------------------------------------------------------- metriques globales
def pr_curve(scores, tp, n_gt):
    """Courbe precision-rappel -> (scores tries, precision, rappel)."""
    order = np.argsort(-np.asarray(scores, float), kind="stable")
    s = np.asarray(scores, float)[order]
    t = np.asarray(tp, bool)[order]
    ctp, cfp = np.cumsum(t), np.cumsum(~t)
    recall = ctp / max(n_gt, 1)
    precision = ctp / np.maximum(ctp + cfp, 1)
    return s, precision, recall


def average_precision(precision, recall):
    """Interpolation sur tous les points : enveloppe decroissante de la precision, integree sur le rappel."""
    if not len(precision):
        return 0.0
    mrec = np.concatenate([[0.0], recall, [recall[-1]]])
    mpre = np.concatenate([[1.0], precision, [0.0]])
    mpre = np.maximum.accumulate(mpre[::-1])[::-1]
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def evaluate(records, mode="iou", thr=0.3, score_thr=None):
    """Precision, rappel, F1 (au seuil score_thr, ou au meilleur F1 si None), AP et courbe precision-rappel.

    records : liste de dicts {"pred": boites, "scores": scores, "gt": annotations}, une entree par image."""
    all_s, all_tp, n_gt = [], [], 0
    for r in records:
        tp, _ = match_image(r["pred"], r["scores"], r["gt"], mode, thr)
        all_s.append(np.asarray(r["scores"], float)); all_tp.append(tp); n_gt += len(r["gt"])
    s = np.concatenate(all_s) if all_s else np.empty(0)
    tp = np.concatenate(all_tp) if all_tp else np.empty(0, bool)
    ss, prec, rec = pr_curve(s, tp, n_gt)
    out = {"ap": average_precision(prec, rec), "n_gt": n_gt, "n_pred": int(len(s)),
           "curve": (ss, prec, rec)}
    if not len(ss):
        out.update(precision=0.0, recall=0.0, f1=0.0, thr=score_thr if score_thr is not None else np.nan)
        return out
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-9)
    if score_thr is None:
        k = int(np.argmax(f1))
        out.update(thr=float(ss[k]), precision=float(prec[k]), recall=float(rec[k]), f1=float(f1[k]))
    else:
        keep = ss >= score_thr
        k = int(keep.sum()) - 1
        if k < 0:
            out.update(thr=score_thr, precision=0.0, recall=0.0, f1=0.0)
        else:
            out.update(thr=score_thr, precision=float(prec[k]), recall=float(rec[k]), f1=float(f1[k]))
    return out


def gt_recall_table(records, score_thr, mode="iou", thr=0.3, by="size"):
    """Rappel par classe de taille des anomalies (cote moyen en px) au seuil de score choisi."""
    rows = []
    for r in records:
        keep = np.asarray(r["scores"]) >= score_thr
        _, found = match_image(np.asarray(r["pred"]).reshape(-1, 4)[keep], np.asarray(r["scores"])[keep],
                               r["gt"], mode, thr)
        g = np.asarray(r["gt"], float).reshape(-1, 4)
        side = np.sqrt((g[:, 2] - g[:, 0]) * (g[:, 3] - g[:, 1]))
        for sd, f in zip(side, found):
            rows.append({"side_px": sd, "found": bool(f), **{k: r.get(k) for k in ("palette", "source", "mask_coverage")}})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- lecture des fichiers de boites
def lire_boites(path, w, h):
    """Fichier texte 'classe cx cy w h [score]' en coordonnees normalisees -> (boites x1 y1 x2 y2 en px, scores)."""
    boxes, scores = [], []
    if not path.exists():
        return np.empty((0, 4)), np.empty(0)
    for line in path.read_text().splitlines():
        t = line.split()
        if len(t) < 5:
            continue
        cx, cy, bw, bh = map(float, t[1:5])
        boxes.append([(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h])
        scores.append(float(t[5]) if len(t) > 5 else 1.0)
    return np.array(boxes).reshape(-1, 4), np.array(scores)


def gt_boxes_px(label_file, w, h):
    """Annotations d'une image en boites x1 y1 x2 y2 (px) ; tableau vide si l'image n'est pas annotee."""
    import donnees
    objs = donnees.lire_annotation(Path(label_file))[0] if label_file else []
    return np.array([[(o["cx"] - o["w"] / 2) * w, (o["cy"] - o["h"] / 2) * h,
                      (o["cx"] + o["w"] / 2) * w, (o["cy"] + o["h"] / 2) * h] for o in objs]).reshape(-1, 4)


def summary_table(records, score_thr=None):
    """Tableau AP, precision, rappel, F1 pour les criteres IoU >= 0,3, IoU >= 0,5 et centre."""
    rows = {}
    for name, mode, thr in (("IoU >= 0,3", "iou", 0.3), ("IoU >= 0,5", "iou", 0.5), ("centre", "center", 0)):
        e = evaluate(records, mode, thr, score_thr)
        rows[name] = {"AP": round(e["ap"], 3), "precision": round(e["precision"], 3),
                      "rappel": round(e["recall"], 3), "F1": round(e["f1"], 3), "seuil": round(e["thr"], 3)}
    return pd.DataFrame(rows).T
