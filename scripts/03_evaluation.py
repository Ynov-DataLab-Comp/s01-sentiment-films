# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "accelerate",
#     "datasets",
#     "huggingface_hub",
#     "matplotlib",
#     "numpy",
#     "pandas",
#     "scikit-learn",
#     "torch",
#     "transformers",
#     "sentencepiece",
#     "protobuf",
# ]
# ///
#
# =====================================================================================
#  S01 · Sentiment d'avis de films · SCRIPT 03 : ÉVALUATION ET ANALYSE D'ERREURS
#  Niveau d'aide : MAXIMUM
# =====================================================================================
#
#  OBJECTIF : prouver que le modèle marche (chiffres), montrer qu'il fait mieux que
#  le modèle de base, et comprendre OÙ il se trompe (10 erreurs classées par type).
#
#  OÙ LE LANCER : sur GPU Hugging Face (le modèle doit avoir été publié par le script 02)
#     .\job.ps1 -Script scripts\03_evaluation.py -Flavor t4-small
#  Les figures et tableaux sont envoyés dans le dossier eval/ de la repo du modèle.
#  Pour les récupérer dans docs/figures : tâche VS Code "Récupérer les figures d'évaluation".
#
#  DOC UTILE :
#   - pipeline() : https://huggingface.co/docs/transformers/main_classes/pipelines
#   - classification_report / matrice de confusion (scikit-learn) :
#     https://scikit-learn.org/stable/modules/model_evaluation.html
# =====================================================================================

import os
import matplotlib
matplotlib.use("Agg")   # pas d'écran dans un job : les figures sont enregistrées en fichiers
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def verifier(condition, message_si_pas_bon, message_si_bon):
    if not condition:
        raise SystemExit(f"\n❌ PAS ENCORE BON : {message_si_pas_bon}\n")
    print(f"✅ {message_si_bon}")


def publier(fichier):
    """(DONNÉ) Envoie un fichier (figure, CSV) dans le dossier eval/ de la repo du modèle."""
    from huggingface_hub import upload_file
    upload_file(path_or_fileobj=fichier, path_in_repo=f"eval/{fichier}", repo_id=MODEL_ID)
    print(f"   → envoyé : https://huggingface.co/{MODEL_ID}/blob/main/eval/{fichier}")


# --- Config (déjà faite) ---
HF_ORG = os.environ.get("HF_ORG", "ynov")
GROUPE = os.environ.get("GROUPE", "groupeA")
MODEL_ID = f"{HF_ORG}/datalab-s01-sentiment-films-{GROUPE}"
DATASET_ID = "tblard/allocine"
CHECKPOINT = "almanach/camembert-base"
LABELS = ["negatif", "positif"]
MAXLEN = 256


# =====================================================================================
# BLOC 1 · Le jeu de test (DONNÉ : même sous-échantillon que dans le script 02)
# =====================================================================================
from datasets import load_dataset
test = load_dataset(DATASET_ID, split="test").rename_column("review", "text").shuffle(seed=42).select(range(2000))
vrais = np.array(test["label"])
print(f"{len(test)} avis de test")


# =====================================================================================
# BLOC 2 · Faire prédire le modèle fine-tuné
# =====================================================================================
# POURQUOI : pipeline() est la façon la plus simple d'utiliser un modèle du Hub :
#            il charge le modèle + le tokenizer et renvoie directement "positif" / "negatif".
#            device=0 = utiliser le GPU s'il y en a un (sinon -1 = CPU).
#
# INDICE :
#   import torch
#   from transformers import pipeline
#   clf = pipeline("text-classification", model=MODEL_ID,
#                  device=0 if torch.cuda.is_available() else -1, truncation=True, max_length=MAXLEN)
#   sorties = clf(test["text"], batch_size=64)        # liste de {"label": "positif", "score": 0.98}
#   predictions = np.array([LABELS.index(s["label"]) for s in sorties])

predictions = None  # TODO

verifier(predictions is not None and len(predictions) == len(test),
         "Bloc 2 : calcule le tableau predictions (0 ou 1 pour chaque avis du test).",
         "Bloc 2 : prédictions faites")


# =====================================================================================
# BLOC 3 · Les chiffres + la matrice de confusion
# =====================================================================================
# POURQUOI :
#   - classification_report : précision, rappel et f1 pour CHAQUE classe
#   - matrice de confusion  : tableau "vrai label" x "label prédit". La diagonale = bonnes
#     réponses, le reste = erreurs. On voit tout de suite si le modèle se trompe plus dans un sens.
#
# INDICE :
#   from sklearn.metrics import classification_report, ConfusionMatrixDisplay
#   print(classification_report(vrais, predictions, target_names=LABELS, digits=3))
#   ConfusionMatrixDisplay.from_predictions(vrais, predictions, display_labels=LABELS)
#   plt.savefig("matrice_confusion.png", dpi=120)
#   publier("matrice_confusion.png")

# TODO


verifier(os.path.exists("matrice_confusion.png"),
         'Bloc 3 : enregistre la matrice de confusion dans "matrice_confusion.png".',
         "Bloc 3 : matrice de confusion enregistrée")


# =====================================================================================
# BLOC 4 · Comparer avec le modèle de base NON fine-tuné
# =====================================================================================
# POURQUOI : pour prouver que le fine-tuning sert à quelque chose. CamemBERT "brut" avec
#            une tête de classification neuve répond au hasard : environ 50 %.
#            C'est le point de départ ; la différence avec ton modèle = le gain du fine-tuning.
#
# Ce bloc est DONNÉ : lis-le, puis compare les deux accuracy.
import torch
from transformers import pipeline, AutoModelForSequenceClassification, AutoTokenizer
from sklearn.metrics import accuracy_score
base = pipeline("text-classification",
                model=AutoModelForSequenceClassification.from_pretrained(CHECKPOINT, num_labels=2),
                tokenizer=AutoTokenizer.from_pretrained(CHECKPOINT),
                device=0 if torch.cuda.is_available() else -1, truncation=True, max_length=MAXLEN)
pred_base = np.array([int(s["label"].split("_")[-1]) for s in base(test["text"], batch_size=64)])
comparaison = pd.DataFrame({"accuracy": [accuracy_score(vrais, pred_base), accuracy_score(vrais, predictions)]},
                           index=["CamemBERT non fine-tuné", "notre modèle"]).round(3)
print(comparaison)
comparaison.to_csv("comparaison_base.csv")
publier("comparaison_base.csv")


# =====================================================================================
# BLOC 5 · Analyse d'erreurs (critère du sujet : au moins 10 erreurs classées par type)
# =====================================================================================
# POURQUOI : les chiffres disent COMBIEN le modèle se trompe, les erreurs disent POURQUOI.
#            Types fréquents : ironie, négation ("pas mauvais"), avis mitigé, hors sujet,
#            label faux dans le dataset...
#
# INDICE :
#   erreurs = pd.DataFrame({"texte": test["text"],
#                           "vrai": [LABELS[i] for i in vrais],
#                           "predit": [LABELS[i] for i in predictions]})
#   erreurs = erreurs[erreurs["vrai"] != erreurs["predit"]]   # on garde seulement les erreurs
#   erreurs["type"] = ""                                        # colonne à remplir à la main
#   erreurs.head(15).to_csv("erreurs.csv", index=False)
#   publier("erreurs.csv")

erreurs = None  # TODO

verifier(erreurs is not None and os.path.exists("erreurs.csv"),
         'Bloc 5 : crée le tableau des erreurs et enregistre-le dans "erreurs.csv".',
         f"Bloc 5 : {0 if erreurs is None else len(erreurs)} erreurs trouvées")
print(erreurs.head(15))

print("\n🎉 Évaluation terminée.")
print("   1. Récupère les fichiers : tâche VS Code 'Récupérer les figures d'évaluation'")
print("   2. Remplis la colonne 'type' de docs/figures/eval/erreurs.csv (10 erreurs minimum)")
print("   3. Mets les chiffres et la matrice dans le mémoire et la model card")
