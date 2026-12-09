# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "datasets",
#     "pandas",
#     "protobuf",
#     "sentencepiece",
#     "transformers",
# ]
# ///

# S01 · Sentiment d'avis de films en français · Exploration des données
# Lancer en LOCAL (lit les fichiers du repo) : tâche VS Code "Local : lancer un script"
#   ou  .\local.ps1 -Script scripts\01_exploration.py

import os
import pandas as pd
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 30); pd.set_option("display.max_colwidth", 80)

# 01 · Exploration
# Comprendre les données avant d'entraîner : répartition des classes, longueur des textes, exemples.

# Config du groupe : lue dans projet.env (passée par job.ps1 / local.ps1)
HF_ORG = os.environ.get("HF_ORG", "datalab-comp-ynov")   # défini dans projet.env
GROUPE = os.environ.get("GROUPE", "groupeA")       # défini dans projet.env
MODEL_ID = f"{HF_ORG}/s01-sentiment-films-{GROUPE}"
DATASET_ID = "tblard/allocine"
CHECKPOINT = "almanach/camembert-base"
MAXLEN = 256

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

# Répartition des classes

import pandas as pd
rep = pd.DataFrame({k: pd.Series(ds[k]["label"]).map(dict(enumerate(LABELS))).value_counts() for k in ds})
print(rep)

# Longueur des textes (en tokens)
# À comparer avec `MAXLEN` : au-delà, le texte est tronqué.

from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(CHECKPOINT)
n = [len(tok(x)["input_ids"]) for x in ds["train"].select(range(min(2000, len(ds["train"]))))["text"]]
s = pd.Series(n)
print(s.describe())
print(f"{(s > MAXLEN).mean():.1%} des textes dépassent MAXLEN={MAXLEN}")

# Exemples par classe

for c, name in enumerate(LABELS):
    print(f"===== {name}")
    for x in ds["train"].filter(lambda e: e["label"] == c).select(range(3))["text"]:
        print("-", x[:300].replace("\n", " "))

# Observations (→ `docs/analyse.md`)
# - Équilibre des classes :
# - Longueur des textes / troncature :
# - Cas difficiles repérés :
