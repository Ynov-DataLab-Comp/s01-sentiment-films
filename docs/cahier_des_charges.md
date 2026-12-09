# Cahier des charges · S01 Sentiment d'avis de films en français

- **Groupe** :
- **Membres** :
- **Validé par le directeur de labo le** :

## Contexte
Un site de critiques veut classer automatiquement les avis de ses utilisateurs pour mettre en avant les tendances.

## Objectif
Fine-tuner un modèle français qui prédit positif ou négatif à partir du texte d'un avis.

## Périmètre
| Dans le périmètre | Hors périmètre |
|---|---|
| Classification binaire, avis en français, démo Gradio | Notes sur 5, détection d'ironie, autres langues |

## Données
Dataset `tblard/allocine` (Hub) : 160k train / 20k validation / 20k test, colonnes `review` et `label` (0 = négatif, 1 = positif). Travail sur un sous-échantillon.

## Solution technique
| | |
|---|---|
| Modèle de base | `almanach/camembert-base` |
| Techniques | Trainer |
| Métrique | Accuracy, F1 |
| Démo | Space Gradio |

## Critères de réussite
- [ ] Accuracy ≥ 90 % sur le jeu de test
- [ ] Au moins 10 erreurs analysées et classées par type
- [ ] Comparaison avec le modèle de base non fine-tuné

## Découpage
| Demi-journée | Contenu |
|---|---|
| 1 | Analyse du sujet et validation du cahier des charges, exploration du dataset, sous-échantillon si besoin, premier fine-tuning |
| 2 | Évaluation et analyse d'erreurs, model card, publication et Space, REX et mémoire technique |

## Points d'attention
- Le dataset est gros : travailler sur un sous-échantillon pour tenir dans le temps.
- Comparer avec le modèle de base non fine-tuné pour montrer le gain.

## Répartition des rôles
| Membre | Rôle principal | Notebook / fichier |
|---|---|---|
| | | |
| | | |
| | | |
