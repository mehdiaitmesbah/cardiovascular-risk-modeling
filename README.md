# Facteurs associés à la présence d’une maladie cardiovasculaire

[Consulter la présentation PDF](presentation.pdf) · [Voir les courbes ROC](results/roc.png)

**Mehdi Aït-Mesbah et Amine Fellah** · Master 1 Économie appliquée · Université Paris Cité · 2024–2025

Comment l’âge, les mesures biologiques et les habitudes de vie sont-ils associés à la présence d’une maladie cardiovasculaire ? Cette étude de microéconométrie compare un modèle de probabilité linéaire et deux modèles binaires, Logit et Probit. La cible `cardio` indique une maladie observée (1) ou son absence (0). Aucun suivi temporel ne permet d’estimer le risque à cinq ou dix ans.

## Étude universitaire

Parmi les 70 000 observations, 34 979 indiquent une maladie (49,97 %). L’âge moyen est de 52,84 ans. Dans le modèle linéaire initial, une année supplémentaire est associée à une probabilité estimée plus élevée de 1,47 point de pourcentage, à caractéristiques constantes. Le R² ajusté atteint 0,1202.

La spécification initiale comprend le poids, la taille et l’IMC. Comme l’IMC est calculé à partir des deux autres mesures, interpréter une variation de taille à poids et IMC fixes pose problème. Les VIF du poids et de l’IMC atteignent respectivement 7,73 et 7,68. Les coefficients bruts ne permettent pas de classer les variables par importance.

## Contrôle des données et extension du projet

Les chiffres suivants proviennent d’une nouvelle analyse en Python. Le script R reprend le même protocole. Les deux scénarios conservent l’IMC seul pour la corpulence et traitent le glucose et le cholestérol comme des catégories. La colonne nommée `femme` correspond exactement à `genre == 2`. Son interprétation est laissée ouverte en l’absence de dictionnaire.

1. **Ordre des pressions**. La pression systolique doit dépasser la diastolique, elle-même strictement positive. Cette règle écarte 1 258 lignes. Des valeurs extrêmes persistent.
2. **Sensibilité**. Sur cette première sélection, on estime les 1er et 99e centiles de la taille, du poids et des deux pressions sur les lignes d’apprentissage. On applique ces bornes inclusives aux deux sous-ensembles. Cette restriction statistique peut exclure des cas réels.

La partition déterministe dépend de l’ordre du CSV et réserve environ 20 % des lignes au test. Aucun identifiant ne permet de garantir la séparation par patient.

| Sélection | Modèle | Apprentissage | Test | AUC ROC | Score de Brier |
|---|---|---:|---:|---:|---:|
| Ordre des pressions | Logit | 54 997 | 13 745 | 0,7863 | 0,1903 |
| Ordre des pressions | Probit | 54 997 | 13 745 | 0,7947 | 0,1864 |
| Sensibilité | Logit | 52 244 | 13 096 | 0,7946 | 0,1852 |
| Sensibilité | Probit | 52 244 | 13 096 | 0,7944 | 0,1859 |

Une AUC plus élevée indique une meilleure discrimination. Un score de Brier plus faible correspond à une erreur quadratique moyenne plus petite sur les probabilités. Comparer les modèles au sein de chaque sélection, car les populations diffèrent. Après restriction, les AUC sont proches. Un seul découpage ne suffit pas à établir la supériorité d’un modèle. Ces résultats sont exploratoires et ne constituent pas une validation clinique.

## Reproduire l’analyse

Le fichier individuel est exclu du dépôt. Placer la version de travail `cardio_train_modified.csv` dans `data/` en conservant son ordre. Les fichiers fournis ne précisent pas la licence de redistribution. Le fichier utilise le séparateur point-virgule et le point décimal. Colonnes nécessaires :

```text
cardio;age;genre;taille;poids;arterielle_systolique;arterielle_diastolique;cholesterol;glucose;fumeur;alcool;actif_physiquement;femme;age_annees
```

Depuis la racine du dépôt, avec R de base ou Python 3 :

```sh
Rscript scripts/analyse.R
python -m pip install -r requirements.txt
python scripts/verification.py
```

Les deux commandes d’analyse sont indépendantes. Le script R affiche les diagnostics historiques et produit les courbes ROC et les métriques de validation. Le script Python calcule les VIF linéaires, le R² ajusté et les métriques de validation dans [results/validation_python.csv](results/validation_python.csv). Seul le calcul Python a été exécuté pour cette version. Sur les données initiales, vérifier impérativement la convergence avant d’interpréter les critères du Logit.
