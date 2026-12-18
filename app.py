"""ThermoPV : application Streamlit d'inspection thermique de panneaux photovoltaiques.

    streamlit run app.py

On depose une ou plusieurs images, puis on choisit le detecteur (indice t, niveau de gris, detecteur local)
ou la comparaison de deux detecteurs sur la meme image. Pour chaque detection, l'application affiche les
mesures (contraste z, severite relative, etendue en cellules, position) et redige un rapport a partir de
ces seules mesures, par un systeme deterministe.
"""
import io
import re
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image

import pipeline as P

st.set_page_config(page_title="ThermoPV — inspection thermique", page_icon="☀️", layout="wide")

DEPOT = "https://github.com/Dave-kossi/github.com-Dave-kossi-pv-thermal-anomaly-detection"
DETECTEURS = {"Méthode mathématique (indice t)": "t",
              "Méthode mathématique (niveau de gris)": "luminance",
              "Détecteur local (forme)": "local"}
AIDE = {"t": "Retrouve la chaleur relative de chaque pixel à partir de la palette de couleurs de la caméra.",
        "luminance": "Utilise la luminosité du pixel : fonctionne même si la palette n'est pas reconnue.",
        "local": "Cherche les petites taches chaudes compactes, plus petites qu'une rangée de cellules."}
SEVERITE = {"elevee": "🔴 élevée", "moderee": "🟠 modérée", "faible": "🟡 faible"}

# ----------------------------------------------------------------------------- style
st.markdown("""
<style>
.block-container {padding-top: 3.2rem; max-width: 1250px;}
.tp-hero {background: linear-gradient(120deg, #0B2545 0%, #134074 100%); color: #fff; border-bottom: 5px solid #E67814;
          border-radius: 16px; padding: 28px 32px; margin-bottom: 1.2rem;}
.tp-hero h1 {color: #fff; font-size: 2.3rem; margin: 0 0 .3rem 0; padding: 0;}
.tp-hero p {color: #DCE6F2; font-size: 1.05rem; margin: 0;}
.tp-badges span {display: inline-block; background: rgba(255,255,255,.14); border: 1px solid rgba(255,255,255,.25);
                 border-radius: 999px; padding: 3px 12px; margin: 12px 6px 0 0; font-size: .85rem; color: #fff;}
.tp-card {background: #F3F6FA; border: 1px solid #E1E7EF; border-radius: 12px; padding: 16px 18px; min-height: 190px;}
.tp-card .n {display: inline-block; width: 28px; height: 28px; border-radius: 50%; background: #134074; color: #fff;
             text-align: center; line-height: 28px; font-weight: 700; margin-bottom: 8px;}
.tp-card h4 {margin: 0 0 4px 0; font-size: 1rem; color: #0B2545;}
.tp-card p {margin: 0; font-size: .88rem; color: #4A5565;}
.tp-legend span {display: inline-block; padding: 2px 10px; border-radius: 6px; margin: 2px 4px 2px 0; font-size: .85rem;}
.tp-foot {color: #6B7685; font-size: .82rem; text-align: center; margin-top: 2.5rem;}
div[data-testid="stMetric"] {background: #F3F6FA; border: 1px solid #E1E7EF; border-radius: 12px; padding: 10px 14px;}
</style>""", unsafe_allow_html=True)

LEGENDE = ('<div class="tp-legend"><span style="background:#FDE2E2">🔴 élevée · z ≥ 10</span>'
           '<span style="background:#FDEBD8">🟠 modérée · 5 ≤ z &lt; 10</span>'
           '<span style="background:#FEF7D6">🟡 faible · z &lt; 5</span>'
           '<span style="background:#ECEFF3">⬜ à confirmer</span></div>')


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
    st.markdown("### ☀️ ThermoPV")
    st.caption("Inspection thermique de panneaux photovoltaïques")
    st.divider()
    choix = st.radio("Méthode de détection", list(DETECTEURS) + ["Comparer deux détecteurs"],
                     help="Chaque détection est décidée par un test statistique : NFA ≤ 1, "
                          "soit au plus une fausse alarme attendue par image.")
    comparer = choix.startswith("Comparer")
    if comparer:
        sel = st.multiselect("Détecteurs à comparer", list(DETECTEURS), default=list(DETECTEURS)[:2], max_selections=2)
        codes = [DETECTEURS[k] for k in sel] or ["t"]
    else:
        codes = [DETECTEURS[choix]]
        st.caption(AIDE[codes[0]])
    st.divider()
    st.markdown("**Sévérité relative**")
    st.markdown(LEGENDE, unsafe_allow_html=True)
    st.caption("⬜ = contraste faible ou zone hors module (sol, reflet) : à vérifier à l'œil.")
    st.divider()
    st.caption(f"Aucun réglage manuel · aucun modèle entraîné  \n[Code source]({DEPOT})")

# ----------------------------------------------------------------------------- en-tete
st.markdown("""
<div class="tp-hero">
  <h1>☀️ ThermoPV</h1>
  <p>Détection automatique des points chauds sur des images thermiques de panneaux photovoltaïques,
     mesures de chaque anomalie et rapport d'inspection.</p>
  <div class="tp-badges"><span>Méthode mathématique explicable</span><span>Aucun réglage manuel</span>
  <span>≤ 1 fausse alarme attendue par image</span></div>
</div>""", unsafe_allow_html=True)

images = st.file_uploader("Déposez vos images thermiques (JPG, PNG) — une ou plusieurs",
                          type=["jpg", "jpeg", "png"], accept_multiple_files=True) or []

if not images:
    st.markdown("#### Comment ça marche")
    etapes = [("Lire la chaleur", "La couleur de chaque pixel est replacée sur la palette de la caméra."),
              ("Mesurer les cellules", "La taille des cellules est mesurée sur l'image (autocorrélation, FFT)."),
              ("Délimiter les panneaux", "La recherche se limite aux modules, pas au sol."),
              ("Comparer au voisinage", "Chaque pixel est comparé à la chaleur normale autour de lui."),
              ("Décider", "Seuls les points que le hasard ne peut pas expliquer sont retenus.")]
    cols = st.columns(5)
    for i, (col, (t, d)) in enumerate(zip(cols, etapes), 1):
        col.markdown(f'<div class="tp-card"><div class="n">{i}</div><h4>{t}</h4><p>{d}</p></div>',
                     unsafe_allow_html=True)
    with st.expander("Comment lire les résultats"):
        st.markdown(
            "- **Score de détection** : −log₁₀ NFA. Plus il est grand, moins la détection peut être due au hasard "
            "(détection si ≥ 0).\n"
            "- **Contraste z** : écart de chaleur de la zone au module voisin, divisé par la variabilité normale de ce "
            "module. Mesure relative, sans unité : jamais des degrés.\n"
            "- **Sévérité relative** : faible si z < 5, modérée si 5 ≤ z < 10, élevée si z ≥ 10.\n"
            "- **Étendue** : surface de la zone chaude, en nombre de cellules.\n"
            "- **À confirmer** : contraste faible (z < 3) ou zone hors module (sol, reflet, structure).\n"
            "- **Aucune cause n'est avancée** : les mesures ne permettent pas d'établir un diagnostic.")
    st.markdown(f'<div class="tp-foot">ThermoPV · méthode mathématique sans modèle entraîné · '
                f'<a href="{DEPOT}">code source</a></div>', unsafe_allow_html=True)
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


def nom_court(n):
    """Nom d'image lisible : retire le suffixe ajoute par Roboflow (_jpg.rf.<hash>)."""
    return re.sub(r"_(jpg|jpeg|png)\.rf\.[0-9a-f]+", "", n)


def fiables(an):
    return [a for a in an if not (a["alerte_contraste_faible"] or a["alerte_hors_module"])]


def ligne_resume(r):
    """Une ligne du tableau de vue d'ensemble."""
    if "error" in r:
        return {"anomalies": None, "fiables": None, "à confirmer": None, "erreur": r["error"]}
    an = r["facts"]["anomalies"]
    return {"anomalies": len(an), "fiables": len(fiables(an)), "à confirmer": len(an) - len(fiables(an))}


def tableau_affiche(df):
    """Tableau des anomalies avec la severite en clair (l'export CSV garde les valeurs brutes)."""
    d = df.copy()
    if len(d):
        d["sévérité relative"] = [("⬜ à confirmer" if a != "aucune" else SEVERITE.get(s, s))
                                  for s, a in zip(d["sévérité relative"], d["alertes"])]
    return d


# ----------------------------------------------------------------------------- chiffres cles du lot
c0 = codes[0]
ok_res = [results[c0][f.name] for f in images if "error" not in results[c0][f.name]]
toutes = [a for r in ok_res for a in r["facts"]["anomalies"]]
if len(images) > 1:
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Images analysées", len(images))
    k2.metric("Anomalies détectées", len(toutes))
    k3.metric("Anomalies fiables", len(fiables(toutes)))
    k4.metric("Plus fort contraste z",
              f"{max((a['contraste_z'] for a in fiables(toutes)), default=0):.1f}".replace(".", ","))
    if comparer:
        st.caption(f"Chiffres du lot pour : {ok_res[0]['detecteur'] if ok_res else c0}")

if len(images) > 1 or comparer:
    with st.expander("Vue d'ensemble du lot", expanded=len(images) > 1):
        rows = []
        for f in images:
            for c in codes:
                r = results[c][f.name]
                rows.append({"image": f.name, "détecteur": r.get("detecteur", c), **ligne_resume(r)})
        st.dataframe(rows, use_container_width=True, hide_index=True)

st.divider()
name = st.selectbox("Image à examiner", [f.name for f in images]) if len(images) > 1 else images[0].name


def infos_image(r):
    """Chiffres cles et tableau des anomalies d'une image."""
    fa = r["facts"]
    an = fa["anomalies"]
    ok = fiables(an)
    m1, m2, m3 = st.columns(3)
    m1.metric("Anomalies", len(an))
    m2.metric("Fiables", len(ok))
    m3.metric("Contraste z max", f"{max((a['contraste_z'] for a in ok), default=0):.1f}".replace(".", ","))
    if not fa["palette_fiable"]:
        st.warning("Palette de couleurs mal reconnue : mesures à prendre avec prudence.")
    if len(an):
        st.dataframe(tableau_affiche(r["table"]), use_container_width=True, hide_index=True,
                     column_order=["n°", "sévérité relative", "contraste z", "étendue (cellules)", "position",
                                   "score de détection"])
    else:
        st.success("Aucune anomalie détectée sur cette image.")


def bloc_image(r, cote_a_cote=False):
    """Affiche l'image annotee et ses mesures (en colonnes, ou empilees pour la comparaison)."""
    if "error" in r:
        st.error(f"Analyse impossible : {r['error']}")
        return
    st.markdown(f"**{r['detecteur'].capitalize()}**")
    if cote_a_cote:
        st.image(r["png"], use_container_width=True)
        infos_image(r)
        return
    c1, c2 = st.columns([1.15, 1])
    with c1:
        st.image(r["png"], use_container_width=True)
    with c2:
        infos_image(r)


st.markdown(f"### {nom_court(name)}")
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

# ----------------------------------------------------------------------------- rapport
r = results[code_rapport][name]
if "error" not in r:
    st.divider()
    st.markdown("### Rapport d'inspection")
    st.caption("Rédigé par un système déterministe, à partir des seules mesures : mêmes mesures, même rapport.")
    key = f"rapport::{name}::{code_rapport}"
    stem = Path(name).stem
    if st.button("📝 Rédiger le rapport", type="primary") or key in st.session_state:
        if key not in st.session_state:
            st.session_state[key] = P.write_report(r["facts"])
        text = st.session_state[key]
        t1, t2, t3 = st.tabs(["Rapport", "Toutes les mesures", "Données (JSON)"])
        with t1:
            aff = re.sub(r"^# .*\n?", "", text.replace(name, nom_court(name)), flags=re.M)
            st.markdown(re.sub(r"^## ", "#### ", aff, flags=re.M))
        with t2:
            st.dataframe(tableau_affiche(r["table"]), use_container_width=True, hide_index=True)
        with t3:
            st.json(r["facts"], expanded=False)
        d1, d2, d3 = st.columns(3)
        d1.download_button("⬇️ Rapport (.md)", text.encode("utf-8"), f"{stem}_rapport.md", "text/markdown",
                           use_container_width=True)
        d2.download_button("⬇️ Anomalies (.csv)", r["table"].to_csv(index=False).encode("utf-8"),
                           f"{stem}_anomalies.csv", "text/csv", use_container_width=True)
        d3.download_button("⬇️ Image annotée (.png)", r["png"], f"{stem}_annotee.png", "image/png",
                           use_container_width=True)

st.markdown(f'<div class="tp-foot">ThermoPV · méthode mathématique sans modèle entraîné · '
            f'<a href="{DEPOT}">code source</a></div>', unsafe_allow_html=True)
