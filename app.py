"""ThermoPV : application Streamlit d'inspection thermique de panneaux photovoltaiques.

    streamlit run app.py

On depose une ou plusieurs images, puis on choisit le detecteur (indice t, niveau de gris, detecteur local)
ou la comparaison de deux detecteurs sur la meme image. Pour chaque detection, l'application affiche les
mesures (contraste z, severite relative, etendue en cellules, position) et redige un rapport a partir de
ces seules mesures, par un systeme deterministe.
"""
import io
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image

import pipeline as P

st.set_page_config(page_title="ThermoPV — inspection thermique", page_icon="☀️", layout="wide")

DETECTEURS = {"Méthode mathématique (indice t)": "t",
              "Méthode mathématique (niveau de gris)": "luminance",
              "Détecteur local (forme)": "local"}


# ----------------------------------------------------------------------------- analyse (mise en cache)
@st.cache_resource(show_spinner=False)
def detecteur(code):
    return P.MathDetector(code)


@st.cache_data(show_spinner=False, max_entries=128)
def run_analysis(data: bytes, name: str, code: str):
    """Analyse une image avec un detecteur -> faits, tableau, image annotee (PNG) et nombre d'anomalies."""
    rgb = np.asarray(Image.open(io.BytesIO(data)).convert("RGB"))
    res = P.analyze(rgb, detecteur(code))
    buf = io.BytesIO()
    P.draw(rgb, res).save(buf, format="PNG")
    return {"facts": P.facts(res, name), "table": P.table(res), "png": buf.getvalue(), "n": len(res["anomalies"]),
            "detecteur": res["detection"]["detecteur"]}


# ----------------------------------------------------------------------------- barre laterale
with st.sidebar:
    st.header("Réglages")
    choix = st.radio("Détecteur", list(DETECTEURS) + ["Comparer deux détecteurs"],
                     help="Aucun apprentissage ni annotation : chaque détection est décidée par un nombre de fausses "
                          "alarmes (NFA ≤ 1).")
    comparer = choix.startswith("Comparer")
    if comparer:
        sel = st.multiselect("Détecteurs à comparer", list(DETECTEURS), default=list(DETECTEURS)[:2], max_selections=2)
        codes = [DETECTEURS[k] for k in sel] or ["t"]
    else:
        codes = [DETECTEURS[choix]]
    st.caption("Aucun réglage : seuil fixé par NFA ≤ 1 (au plus une fausse alarme attendue par image).")
    st.subheader("Légende")
    st.markdown("🟥 sévérité élevée (z ≥ 10)  \n🟧 modérée (5 ≤ z < 10)  \n🟨 faible (z < 5)  \n"
                "⬜ à confirmer (contraste faible ou hors module)")

# ----------------------------------------------------------------------------- page principale
st.title("ThermoPV")
st.caption("Détection des anomalies thermiques sur panneaux photovoltaïques : méthode mathématique sans apprentissage, "
           "mesures de chaque anomalie, rapport rédigé à partir des seules mesures.")

images = st.file_uploader("Images thermiques (JPG, PNG)", type=["jpg", "jpeg", "png"], accept_multiple_files=True) or []

if not images:
    st.info("Dépose une ou plusieurs images pour commencer.")
    with st.expander("Comment lire les résultats"):
        st.markdown(
            "- **Détecteur** : la méthode mathématique repère les points anormalement chauds par rapport à leur voisinage "
            "(sur l'indice t ou le niveau de gris) ; le détecteur local repère les taches chaudes compactes.\n"
            "- **Score de détection** : −log₁₀ NFA (plus il est grand, moins la détection peut être due au hasard ; "
            "détection si ≥ 0).\n"
            "- **Contraste z** : écart de chaleur de la zone au module voisin, divisé par la variabilité normale de ce "
            "module. Mesure relative, sans unité : jamais des degrés.\n"
            "- **Sévérité relative** : faible si z < 5, modérée si 5 ≤ z < 10, élevée si z ≥ 10.\n"
            "- **Étendue** : surface de la zone chaude mesurée, en nombre de cellules.\n"
            "- **Alertes** : *contraste faible* (z < 3) ou *hors module* (artefact possible : sol, reflet, structure).\n"
            "- **Aucune cause n'est avancée** : les mesures ne permettent pas d'établir un diagnostic.")
    st.stop()

results = {c: {} for c in codes}
prog = st.progress(0.0, text="Analyse des images…")
total = len(images) * len(codes)
k = 0
for f in images:
    for c in codes:
        try:
            results[c][f.name] = run_analysis(f.getvalue(), f.name, c)
        except Exception as e:  # une image illisible ne doit pas bloquer les autres
            results[c][f.name] = {"error": f"{type(e).__name__}: {e}"}
        k += 1
        prog.progress(k / total, text=f"Analyse des images… {k}/{total}")
prog.empty()


def ligne_resume(r):
    """Une ligne du tableau de vue d'ensemble."""
    if "error" in r:
        return {"anomalies": None, "à confirmer": None, "erreur": r["error"]}
    an = r["facts"]["anomalies"]
    return {"anomalies": len(an), "à confirmer": sum(a["alerte_contraste_faible"] or a["alerte_hors_module"] for a in an)}


# vue d'ensemble (plusieurs images ou comparaison)
if len(images) > 1 or comparer:
    st.subheader("Vue d'ensemble")
    rows = []
    for f in images:
        for c in codes:
            r = results[c][f.name]
            rows.append({"image": f.name, "détecteur": r.get("detecteur", c), **ligne_resume(r)})
    st.dataframe(rows, use_container_width=True, hide_index=True)

name = st.selectbox("Image à examiner", [f.name for f in images]) if len(images) > 1 else images[0].name


def bloc_image(r, cote_a_cote=False):
    """Affiche l'image annotee et ses mesures (en colonnes, ou empilees pour la comparaison)."""
    if "error" in r:
        st.error(f"Analyse impossible : {r['error']}")
        return
    fa = r["facts"]
    an = fa["anomalies"]
    ok = [a for a in an if not (a["alerte_contraste_faible"] or a["alerte_hors_module"])]
    st.markdown(f"**{r['detecteur']}**")
    if cote_a_cote:
        st.image(r["png"], use_container_width=True)
    else:
        c1, c2 = st.columns([1.1, 1])
        with c1:
            st.image(r["png"], use_container_width=True)
        with c2:
            infos_image(r, fa, an, ok)
        return
    infos_image(r, fa, an, ok)


def infos_image(r, fa, an, ok):
    """Chiffres cles et tableau des anomalies d'une image."""
    m1, m2, m3 = st.columns(3)
    m1.metric("Anomalies", len(an))
    m2.metric("Fiables", len(ok))
    m3.metric("Plus fort contraste z", f"{max((a['contraste_z'] for a in ok), default=0):.1f}".replace(".", ","))
    if not fa["palette_fiable"]:
        st.warning("Palette de couleurs mal reconnue : les mesures de cette image sont à prendre avec prudence.")
    st.dataframe(r["table"], use_container_width=True, hide_index=True)


st.subheader(name)
if comparer:
    cols = st.columns(len(codes))
    for col, c in zip(cols, codes):
        with col:
            bloc_image(results[c][name], cote_a_cote=True)
    code_rapport = st.radio("Rapport rédigé à partir des détections de :", codes, horizontal=True,
                            format_func=lambda c: results[c][name].get("detecteur", c))
else:
    bloc_image(results[codes[0]][name])
    code_rapport = codes[0]

r = results[code_rapport][name]
if "error" not in r:
    st.subheader("Rapport")
    key = f"rapport::{name}::{code_rapport}"
    if st.button("Rédiger le rapport", type="primary") or key in st.session_state:
        if key not in st.session_state:
            st.session_state[key] = P.write_report(r["facts"])
        text = st.session_state[key]
        st.caption(f"Détecteur : {r['detecteur']} — rapport construit à partir des seules mesures.")
        st.markdown(text)
        stem = Path(name).stem
        d1, d2, d3 = st.columns(3)
        d1.download_button("Rapport (.md)", text.encode("utf-8"), f"{stem}_rapport.md", "text/markdown")
        d2.download_button("Anomalies (.csv)", r["table"].to_csv(index=False).encode("utf-8"), f"{stem}_anomalies.csv",
                           "text/csv")
        d3.download_button("Image annotée (.png)", r["png"], f"{stem}_annotee.png", "image/png")
    with st.expander("Faits mesurés utilisés pour le rapport (JSON)"):
        st.json(r["facts"], expanded=False)
