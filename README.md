# Détection des points chauds sur images thermiques de panneaux photovoltaïques

Projet de Master 2 Ingénierie Mathématique et Data Science (Université de Haute-Alsace).
Auteur : Kossi Noumagno. Encadrant : Zakaria Belhachmi.

Les images sont des JPEG en fausses couleurs prises par drone, sans température. La détection est
**mathématique, sans apprentissage** : les annotations servent uniquement à évaluer les résultats.

## Principe

1. **Indice thermique t** : chaque couleur est remplacée par sa position sur la palette (inferno, magma, iron).
2. **Taille de cellule p** : mesurée par autocorrélation des joints entre cellules ; elle sert d'unité de longueur.
3. **Masque des modules** : la recherche est limitée aux panneaux.
4. **Carte z** : écart de chaque point à son fond local, normalisé par la médiane et le MAD.
5. **Décision a contrario** : un point est signalé si un écart aussi grand apparaîtrait moins d'une fois par hasard sur l'image (NFA ≤ 1).

Variantes : la même chaîne sur le **niveau de gris**, un **détecteur local** fondé sur la forme des taches,
et leur **fusion**.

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
| `pipeline.py`, `app.py` | application ThermoPV : détection, mesures, image annotée, rapport produit par un système déterministe |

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
est gardée par photo d'origine (les copies Roboflow ont le même nom avant `.rf.`).# github.com-Dave-kossi-pv-thermal-anomaly-detection
