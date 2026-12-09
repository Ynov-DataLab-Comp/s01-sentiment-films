# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "datasets",
#     "pandas",
#     "transformers",
#     "sentencepiece",
#     "protobuf",
# ]
# ///
#
# =====================================================================================
#  S01 · Sentiment d'avis de films · SCRIPT 01 : EXPLORATION DES DONNÉES
#  Niveau d'aide : MAXIMUM (chaque bloc explique quoi faire, pourquoi, et donne un indice)
# =====================================================================================
#
#  OBJECTIF : comprendre les données AVANT d'entraîner quoi que ce soit.
#  Un modèle n'est jamais meilleur que ses données : on regarde ce qu'il y a dedans.
#
#  OÙ LE LANCER : en LOCAL (pas besoin de GPU pour regarder des données)
#     .\local.ps1 -Script scripts\01_exploration.py
#     ou VS Code : Ctrl+Shift+P > Tasks: Run Task > "Local : lancer un script"
#
#  COMMENT TRAVAILLER :
#   - Le script est découpé en BLOCS numérotés. Fais-les DANS L'ORDRE.
#   - Chaque bloc contient des lignes "# TODO". Remplace le "None" par ton code.
#   - À la fin de chaque bloc, une VÉRIFICATION dit si le bloc est bon.
#     Si un bloc n'est pas fini, le script s'arrête là avec un message qui explique quoi faire.
#   - Relance le script après chaque bloc : c'est normal qu'il s'arrête au bloc suivant.
#
#  DOC UTILE :
#   - Cours Hugging Face (gratuit, en français) : https://huggingface.co/learn/llm-course/fr/chapter1/1
#   - Bibliothèque datasets : https://huggingface.co/docs/datasets/quickstart
#   - Le dataset Allociné : https://huggingface.co/datasets/tblard/allocine
# =====================================================================================

import os


def verifier(condition, message_si_pas_bon, message_si_bon):
    """Petite fonction maison : arrête le script avec une explication si un bloc n'est pas fini."""
    if not condition:
        raise SystemExit(f"\n❌ PAS ENCORE BON : {message_si_pas_bon}\n")
    print(f"✅ {message_si_bon}")


# --- Config (déjà faite, rien à changer ici : les valeurs viennent de projet.env) ---
HF_ORG = os.environ.get("HF_ORG", "ynov")
GROUPE = os.environ.get("GROUPE", "groupeA")
DATASET_ID = "tblard/allocine"        # le dataset sur le Hub : https://huggingface.co/datasets/tblard/allocine
CHECKPOINT = "almanach/camembert-base"  # le modèle qu'on fine-tunera dans le script 02
LABELS = ["negatif", "positif"]        # dans ce dataset : label 0 = négatif, label 1 = positif


# =====================================================================================
# BLOC 1 · Charger le dataset
# =====================================================================================
# POURQUOI : load_dataset() télécharge le dataset depuis le Hub et le met en cache sur ton PC.
#            Il renvoie un DatasetDict : un dictionnaire de "splits" (train, validation, test).
#            - train      : ce que le modèle apprend
#            - validation : pour régler l'entraînement (choisir le meilleur epoch)
#            - test       : la note finale, qu'on ne regarde qu'à la fin
#
# INDICE (tu peux décommenter) :
#   from datasets import load_dataset
#   ds = load_dataset(DATASET_ID)
#
# Ensuite, la colonne du texte s'appelle "review". On la renomme en "text" pour que
# le reste du code soit le même quel que soit le dataset :
#   ds = ds.rename_column("review", "text")

ds = None  # TODO : charge le dataset puis renomme la colonne "review" en "text"

verifier(ds is not None and "train" in ds,
         "Bloc 1 : charge le dataset dans la variable ds (voir l'INDICE juste au-dessus).",
         "Bloc 1 : dataset chargé")
verifier("text" in ds["train"].column_names,
         'Bloc 1 : pense à renommer la colonne "review" en "text".',
         "Bloc 1 : colonne text OK")
print(ds)   # regarde combien il y a de lignes dans chaque split


# =====================================================================================
# BLOC 2 · Prendre un sous-échantillon
# =====================================================================================
# POURQUOI : 160 000 avis, c'est trop long à entraîner en une séance.
#            On prend un échantillon ALÉATOIRE (shuffle) mais REPRODUCTIBLE (seed=42 :
#            on obtiendra les mêmes lignes à chaque fois, et les autres membres du groupe aussi).
#            Ces tailles sont à justifier dans l'analyse du sujet (docs/analyse.md).
#
# INDICE :
#   ds["train"] = ds["train"].shuffle(seed=42).select(range(N_TRAIN))
#   (et pareil pour "validation" avec N_VAL et "test" avec N_TEST)

N_TRAIN, N_VAL, N_TEST = 10000, 2000, 2000

# TODO : réduis les 3 splits (3 lignes, une par split)


verifier(len(ds["train"]) == N_TRAIN and len(ds["validation"]) == N_VAL and len(ds["test"]) == N_TEST,
         "Bloc 2 : réduis train, validation et test aux tailles N_TRAIN, N_VAL, N_TEST.",
         f"Bloc 2 : sous-échantillon OK ({N_TRAIN} / {N_VAL} / {N_TEST})")


# =====================================================================================
# BLOC 3 · Répartition des classes
# =====================================================================================
# POURQUOI : si 90 % des avis sont positifs, un modèle qui répond toujours "positif"
#            a 90 % d'accuracy sans rien comprendre. Il faut savoir si les classes sont équilibrées.
#
# INDICE : pandas sait compter les valeurs d'une colonne.
#   import pandas as pd
#   repartition = pd.Series(ds["train"]["label"]).value_counts()

repartition = None  # TODO

verifier(repartition is not None,
         "Bloc 3 : calcule la répartition des labels du train dans la variable repartition.",
         "Bloc 3 : répartition calculée")
print(repartition)
# 👉 À noter dans docs/analyse.md : les classes sont-elles équilibrées ?


# =====================================================================================
# BLOC 4 · Longueur des avis (en tokens)
# =====================================================================================
# POURQUOI : un modèle ne lit pas des mots mais des TOKENS (morceaux de mots).
#            CamemBERT ne peut pas lire plus de 512 tokens. Dans le script 02 on coupera
#            (on "tronque") les avis à MAXLEN tokens. Ici on vérifie combien d'avis seront coupés.
#
# INDICE :
#   from transformers import AutoTokenizer
#   tok = AutoTokenizer.from_pretrained(CHECKPOINT)
#   longueurs = [len(tok(t)["input_ids"]) for t in ds["train"]["text"][:2000]]
#   (on mesure seulement 2000 avis pour aller vite)

MAXLEN = 256
longueurs = None  # TODO

verifier(longueurs is not None and len(longueurs) > 0,
         "Bloc 4 : calcule la liste des longueurs en tokens dans la variable longueurs.",
         "Bloc 4 : longueurs calculées")
coupes = sum(1 for n in longueurs if n > MAXLEN) / len(longueurs)
print(f"Longueur moyenne : {sum(longueurs) / len(longueurs):.0f} tokens, max : {max(longueurs)}")
print(f"{coupes:.1%} des avis dépassent MAXLEN={MAXLEN} et seront coupés")
# 👉 Si beaucoup d'avis sont coupés, on peut augmenter MAXLEN dans le script 02 (mais c'est plus lent).


# =====================================================================================
# BLOC 5 · Lire quelques exemples
# =====================================================================================
# POURQUOI : rien ne remplace la lecture de vrais exemples. On repère l'ironie, les avis
#            mitigés, les fautes, les avis très courts... C'est ce qui fera les erreurs du modèle.
#
# INDICE : ds["train"].filter(lambda e: e["label"] == 0) garde seulement les avis négatifs.
#          .select(range(3)) en garde 3.

for numero, nom in enumerate(LABELS):
    print(f"\n===== Exemples {nom}")
    exemples = None  # TODO : 3 exemples du train dont le label vaut "numero"
    verifier(exemples is not None, "Bloc 5 : remplis la variable exemples dans la boucle.", f"Bloc 5 : exemples {nom}")
    for texte in exemples["text"]:
        print("-", texte[:300].replace("\n", " "))

print("\n🎉 Exploration terminée. Reporte tes observations dans docs/analyse.md, puis passe au script 02.")
