# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "accelerate",
#     "datasets",
#     "huggingface_hub",
#     "matplotlib",
#     "numpy",
#     "pandas",
#     "protobuf",
#     "scikit-learn",
#     "sentencepiece",
#     "torch",
#     "transformers",
# ]
# ///

# S01 · Sentiment d'avis de films en français · Évaluation, figures, analyse d'erreurs
# Lancer sur GPU Hugging Face : tâche VS Code "HF Job : lancer un script"
#   ou  .\job.ps1 -Script scripts\03_evaluation.py -Flavor t4-small

import os
import matplotlib
matplotlib.use("Agg")   # pas d'écran : les figures sont enregistrées en fichiers
import pandas as pd
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 30); pd.set_option("display.max_colwidth", 80)

# 03 · Évaluation
# Métriques sur le jeu de test, matrice de confusion et analyse d'erreurs.

# Config du groupe : lue dans projet.env (passée par job.ps1 / local.ps1)
HF_ORG = os.environ.get("HF_ORG", "ynov")   # défini dans projet.env
GROUPE = os.environ.get("GROUPE", "groupeA")       # défini dans projet.env
MODEL_ID = f"{HF_ORG}/datalab-s01-sentiment-films-{GROUPE}"
DATASET_ID = "tblard/allocine"
CHECKPOINT = "almanach/camembert-base"
MAXLEN = 256

# Création des repos dans le resource group Ynov du labo (sinon le Hub refuse l'écriture)
from huggingface_hub import create_repo
RESOURCE_GROUP_ID = os.environ.get("RESOURCE_GROUP_ID") or None
def creer_repo(repo_id, repo_type="model"):
    create_repo(repo_id, repo_type=repo_type, exist_ok=True, resource_group_id=RESOURCE_GROUP_ID)
creer_repo(MODEL_ID)

from datasets import load_dataset, DatasetDict
raw = load_dataset(DATASET_ID).rename_column("review", "text")
# Sous-échantillon pour tenir dans le temps (à justifier dans l'analyse)
N_TRAIN, N_VAL, N_TEST = 10000, 2000, 2000
ds = DatasetDict({
    "train": raw["train"].shuffle(seed=42).select(range(N_TRAIN)),
    "validation": raw["validation"].shuffle(seed=42).select(range(N_VAL)),
    "test": raw["test"].shuffle(seed=42).select(range(N_TEST)),
})
LABELS = ['negatif', 'positif']
print(ds)

from huggingface_hub import upload_file
def publier_figure(path):
    """Envoie une figure / un CSV dans le repo du modèle (dossier eval/) pour la récupérer et la mettre dans docs/figures/."""
    upload_file(path_or_fileobj=path, path_in_repo=f"eval/{path}", repo_id=MODEL_ID)
    print("→", f"https://huggingface.co/{MODEL_ID}/blob/main/eval/{path}")

import torch, numpy as np, pandas as pd, matplotlib.pyplot as plt
from transformers import pipeline
from sklearn.metrics import classification_report, ConfusionMatrixDisplay
clf = pipeline("text-classification", model=MODEL_ID, device=0 if torch.cuda.is_available() else -1,
               truncation=True, max_length=MAXLEN, top_k=None)
test = ds["test"]
out = clf(test["text"], batch_size=64)
l2i = {l: i for i, l in enumerate(LABELS)}
proba = np.array([[next(o["score"] for o in res if o["label"] == l) for l in LABELS] for res in out])
y_pred, y_true = proba.argmax(1), np.array(test["label"])
print(classification_report(y_true, y_pred, target_names=LABELS, digits=3))
ConfusionMatrixDisplay.from_predictions(y_true, y_pred, display_labels=LABELS, xticks_rotation=30)
plt.tight_layout(); plt.savefig("confusion_matrix.png", dpi=120); publier_figure("confusion_matrix.png")

# Comparaison avec le modèle de base non fine-tuné
# Même architecture, tête de classification non entraînée : c'est le point de départ.

from transformers import AutoModelForSequenceClassification, AutoTokenizer
from sklearn.metrics import accuracy_score, f1_score
base = pipeline("text-classification", model=AutoModelForSequenceClassification.from_pretrained(CHECKPOINT, num_labels=2),
                tokenizer=AutoTokenizer.from_pretrained(CHECKPOINT), device=0 if torch.cuda.is_available() else -1,
                truncation=True, max_length=MAXLEN)
y_base = [int(o["label"].split("_")[-1]) for o in base(test["text"], batch_size=64)]
print(pd.DataFrame({"accuracy": [accuracy_score(y_true, y_base), accuracy_score(y_true, y_pred)],
              "f1": [f1_score(y_true, y_base), f1_score(y_true, y_pred)]},
             index=["base non fine-tuné", "fine-tuné"]).round(3))

# Analyse d'erreurs (10 minimum)
# Remplir la colonne `type` : ironie, négation, avis mitigé, hors sujet, label douteux...

err = pd.DataFrame({"texte": test["text"], "vrai": [LABELS[i] for i in y_true], "prédit": [LABELS[i] for i in y_pred],
                    "confiance": proba.max(1).round(3)})
err = err[err["vrai"] != err["prédit"]].sort_values("confiance", ascending=False)
err["type"] = ""
print(len(err), "erreurs")
err.head(15).to_csv("erreurs.csv", index=False); publier_figure("erreurs.csv")
print(err.head(15))
