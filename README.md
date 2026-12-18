# Détection des points chauds sur images thermiques de panneaux photovoltaïques

Projet du semestre 9, Master 2 Ingénierie Mathématique et Data Science (Université de Haute-Alsace).
Auteur : Kossi Noumagno. Encadrant : Zakaria Belhachmi.

📄 **Rapport complet : [docs/rapport_points_chauds_pv.pdf](docs/rapport_points_chauds_pv.pdf)**

![Exemple de détection](docs/exemple_detection.jpg)

*Cyan : points chauds annotés. Vert : détections de la méthode.*

## Le problème

Une cellule photovoltaïque abîmée (fissure, soudure défaillante, salissure) chauffe plus que ses voisines :
c'est un **point chaud**, qui fait baisser la production et peut endommager le module. Les inspections par
drone produisent des milliers d'images thermiques, qu'il faut analyser automatiquement.

Les images utilisées ici sont des JPEG en **fausses couleurs**, sans température, prises à des hauteurs
différentes, et **très peu sont annotées**. Ce projet propose une détection **mathématique et explicable,
sans modèle entraîné** : les annotations servent uniquement à évaluer les résultats.

## La méthode

1. **Indice thermique t** : chaque couleur est remplacée par sa position sur la palette de la caméra
   (inferno, magma, iron) : t = k* / 255, où k* est la couleur de la palette la plus proche.
2. **Taille de cellule p** : mesurée sur chaque image par l'autocorrélation des joints entre cellules,
   calculée par FFT (théorème de Wiener-Khinchin). Toutes les longueurs de la méthode sont exprimées en p.
3. **Domaine de recherche** : texture et grille des cellules (morphologie mathématique) délimitent les modules.
4. **Écart au voisinage** : z = (r − méd r) / (1,4826 · MAD), avec r = I − B et B la médiane sur 3 × 3 cellules.
5. **Décision a contrario** : un point est retenu si NFA = N · P(Z ≥ z) ≤ 1, c'est-à-dire au plus une fausse
   alarme attendue par image, sans seuil réglé à la main.

Variantes : la même chaîne sur le **niveau de gris**, un **détecteur local** fondé sur la forme des taches,
et leur **fusion**.

## Résultats

Moyenne sur les 5 sources annotées, chaque source comptant autant :

| | Indice t | Niveau de gris | Détecteur local | Fusion t + local |
|---|---|---|---|---|
| Rappel | 0,19 | 0,26 | 0,11 | **0,28** |
| Précision | 0,19 | 0,12 | **0,31** | 0,20 |
| Fausses alertes / image | 3,3 | 6,4 | **1,1** | 4,4 |

Le niveau de gris retrouve plus de points chauds que l'indice t (écart de rappel +0,07, intervalle de confiance
à 95 % [+0,03 ; +0,13], bootstrap stratifié par source). Les résultats restent **modestes** et varient
beaucoup d'une source à l'autre ; ils font l'objet d'une étude pour améliorer la méthode. Les annotations
étant incomplètes, la précision mesurée est une borne basse. Détails et limites dans le rapport.

## L'application ThermoPV

![ThermoPV](docs/thermopv_app.jpg)

On dépose une ou plusieurs images : l'application entoure les points chauds, les classe par niveau
(fort, moyen, léger, à vérifier) et rédige un rapport d'inspection par un système déterministe, à partir
des seules mesures (aucune température, aucun diagnostic de cause).

```bash
streamlit run app.py
```

## Données

Jeu d'images thermiques de drone exporté de Roboflow, issu de **7 sources** de vols différentes
(`1_guangfu`, `1_mix`, `2_guangfu`, `3_panel`, `4_mix`, `5_Beatrix`, `6_Beatrix`). Les images ne sont pas
incluses dans ce dépôt.

## Fichiers

| Fichier | Rôle |
|---|---|
| `thermique.py` | inversion de palette, taille des cellules, masque des modules, mesures de chaque anomalie |
| `methode_maths.py` | carte z, décision NFA, boîtes, détecteur local, fusion |
| `metrics.py` | appariement détections / annotations, précision, rappel, AP |
| `donnees.py` | inventaire des images par source, tirage du même nombre d'images par source |
| `diagnostic.py` | difficultés de chaque source, sans annotation |
| `evaluer.py` | évaluation de toutes les variantes, moyenne sur les sources, intervalles de confiance |
| `palettes.py` | figures des palettes et de leur inversion sur de vraies images |
| `pipeline.py`, `app.py` | application ThermoPV : détection, mesures, image annotée, rapport |
| `docs/` | rapport PDF et illustrations |

## Installation

```bash
pip install -r requirements.txt
```

Les images vont dans le dossier `images/` (sous-dossiers acceptés, par exemple `train/` et `test/` avec
`images/` et `labels/`). La source d'une image est le début de son nom (`1_guangfu`, `4_mix`, ...).

## Utilisation

```bash
python donnees.py        # inventaire des photos par source        -> donnees_report.md
python diagnostic.py     # difficultés de chaque source            -> diagnostic_out/
python evaluer.py        # résultats chiffrés (images annotées)    -> evaluation_out/
python palettes.py       # figures des palettes                    -> palettes_out/
streamlit run app.py     # application ThermoPV
```

Options utiles : `--n-par-source` (images par source, 0 pour toutes), `--seed` (autre tirage),
`--sources` (sources retenues), `--images` (autre dossier).

Une seule image : `python methode_maths.py image.jpg` (ajouter `--local` pour le détecteur local).

## Équité entre les sources

Chaque script prend **le même nombre d'images dans chaque source** (graine fixe 14571), et les mesures sont
moyennées sur les sources : une source avec beaucoup d'images ne pèse pas plus qu'une autre. Une seule image
est gardée par photo d'origine (les copies Roboflow ont le même nom avant `.rf.`).

## Licence

MIT, voir [LICENSE](LICENSE).
