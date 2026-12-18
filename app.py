"""ThermoPV : application Streamlit d'inspection thermique de panneaux photovoltaiques.

    streamlit run app.py

On depose une ou plusieurs images thermiques : l'application entoure les points chauds, les classe par
importance et redige un rapport a partir des seules mesures, par un systeme deterministe.
"""
import io
import re
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image

import pipeline as P

st.set_page_config(page_title="ThermoPV", page_icon="☀️", layout="wide")

DEPOT = "https://github.com/Dave-kossi/github.com-Dave-kossi-pv-thermal-anomaly-detection"
ANALYSES = {"Recommandée": "luminance",
            "Selon les couleurs de la caméra": "t",
            "Prudente (moins de fausses alertes)": "local"}
NIVEAU = {"elevee": "🔴 Fort", "moderee": "🟠 Moyen", "faible": "🟡 Léger"}


# ----------------------------------------------------------------------------- analyse (mise en cache)
@st.cache_resource(show_spinner=False)
def detecteur(code):
    return P.MathDetector(code)


@st.cache_data(show_spinner=False, max_entries=128)
def run_analysis(data: bytes, name: str, code: str):
    """Analyse une image -> faits, tableau, image annotee (PNG)."""
    rgb = np.asarray(Image.open(io.BytesIO(data)).convert("RGB"))
    res = P.analyze(rgb, detecteur(code))
    buf, buf_surs = io.BytesIO(), io.BytesIO()
    P.draw(rgb, res).save(buf, format="PNG")
    surs = [a for a in res["anomalies"] if not (a["alerte_hors_module"] or a["alerte_contraste_faible"])]
    P.draw(rgb, {**res, "anomalies": surs}).save(buf_surs, format="PNG")
    return {"facts": P.facts(res, name), "table": P.table(res), "png": buf.getvalue(), "png_surs": buf_surs.getvalue(),
            "detecteur": res["detection"]["detecteur"]}


def nom_court(n):
    """Nom d'image lisible : retire le suffixe ajoute par Roboflow (_jpg.rf.<hash>)."""
    return re.sub(r"_(jpg|jpeg|png)\.rf\.[0-9a-f]+", "", n)


def a_verifier(a):
    return a["alerte_contraste_faible"] or a["alerte_hors_module"]


def tableau_simple(df, tout):
    """Tableau lisible par tous : numero, niveau, emplacement."""
    return [{"N°": n, "Niveau": ("⚪ À vérifier" if al != "aucune" else NIVEAU.get(s, s)), "Emplacement": pos}
            for n, s, al, pos in zip(df["n°"], df["sévérité relative"], df["alertes"], df["position"])
            if tout or al == "aucune"]


# ----------------------------------------------------------------------------- en-tete
st.title("☀️ ThermoPV")
st.markdown("Repérez les **points chauds** sur vos images thermiques de panneaux solaires, en trois étapes.")

c1, c2, c3 = st.columns(3)
c1.info("**1.** Déposez vos images")
c2.info("**2.** Regardez les zones entourées")
c3.info("**3.** Téléchargez le rapport")

images = st.file_uploader("Déposez ici une ou plusieurs images thermiques (JPG ou PNG)",
                          type=["jpg", "jpeg", "png"], accept_multiple_files=True) or []

with st.expander("⚙️ Options (facultatif)"):
    choix = st.radio("Type d'analyse", list(ANALYSES), horizontal=True,
                     help="« Recommandée » convient dans la plupart des cas.")
    code = ANALYSES[choix]

if not images:
    st.caption("Un point chaud est une zone d'un panneau plus chaude que ses voisines : souvent le signe d'une cellule "
               "abîmée, salie ou ombragée.")
    st.stop()

# ----------------------------------------------------------------------------- analyse
results = {}
with st.spinner("Analyse en cours…"):
    for f in images:
        try:
            results[f.name] = run_analysis(f.getvalue(), f.name, code)
        except Exception as e:  # une image illisible ne doit pas bloquer les autres
            results[f.name] = {"error": f"{type(e).__name__}: {e}"}

noms = [f.name for f in images]
if len(noms) > 1:
    name = st.selectbox("Image à afficher", noms, format_func=nom_court)
else:
    name = noms[0]
r = results[name]

st.divider()
if "error" in r:
    st.error("Cette image n'a pas pu être analysée. Vérifiez qu'il s'agit bien d'une image thermique.")
    st.stop()

an = r["facts"]["anomalies"]
surs = [a for a in an if not a_verifier(a)]
douteux = len(an) - len(surs)

tout = douteux > 0 and st.toggle(f"Afficher aussi les {douteux} zone(s) à vérifier", value=False)
gauche, droite = st.columns([1.2, 1])
with gauche:
    st.image(r["png"] if tout else r["png_surs"], caption=nom_court(name), use_container_width=True)
with droite:
    if surs:
        st.success(f"### {len(surs)} point(s) chaud(s) trouvé(s)")
    else:
        st.success("### Aucun point chaud net sur cette image")
    if douteux and not tout:
        st.caption(f"Et {douteux} zone(s) plus douteuse(s), masquée(s) : activez l'interrupteur pour les voir.")
    if not r["facts"]["palette_fiable"]:
        st.warning("Les couleurs de cette image sont inhabituelles : vérifiez les résultats à l'œil.")
    lignes = tableau_simple(r["table"], tout) if an else []
    if lignes:
        st.dataframe(lignes, use_container_width=True, hide_index=True)
        st.caption("🔴 Fort · 🟠 Moyen · 🟡 Léger : écart de chaleur avec le reste du panneau."
                   + ("  \n⚪ À vérifier : peut être un reflet, le sol ou un faux signal." if tout else ""))

# ----------------------------------------------------------------------------- rapport
st.divider()
st.subheader("📄 Rapport")
rapport = P.write_report(r["facts"])
stem = Path(nom_court(name)).stem
b1, b2, b3 = st.columns(3)
b1.download_button("Télécharger le rapport", rapport.encode("utf-8"), f"{stem}_rapport.md", "text/markdown",
                   type="primary", use_container_width=True)
b2.download_button("Télécharger l'image annotée", r["png"], f"{stem}_annotee.png", "image/png",
                   use_container_width=True)
b3.download_button("Télécharger le tableau (CSV)", r["table"].to_csv(index=False).encode("utf-8"),
                   f"{stem}_points_chauds.csv", "text/csv", use_container_width=True)
with st.expander("Lire le rapport"):
    st.markdown(re.sub(r"^## ", "#### ", re.sub(r"^# .*\n?", "", rapport.replace(name, nom_court(name)), flags=re.M),
                       flags=re.M))

with st.expander("Comment ça marche ?"):
    st.markdown(
        "L'application ne connaît pas la température : elle lit la chaleur relative dans les couleurs de l'image, "
        "repère les panneaux, puis compare chaque zone à ses voisines. Une zone n'est signalée que si son écart est "
        "trop grand pour être dû au hasard (au plus une fausse alerte attendue par image). Aucun modèle entraîné, "
        "aucun réglage manuel.  \n"
        f"Les résultats sont une aide : une vérification sur place reste recommandée. [Code source]({DEPOT})")
