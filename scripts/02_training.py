# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "accelerate",
#     "datasets",
#     "huggingface_hub",
#     "numpy",
#     "scikit-learn",
#     "torch",
#     "transformers",
#     "sentencepiece",
#     "protobuf",
# ]
# ///
#
# =====================================================================================
#  S01 · Sentiment d'avis de films · SCRIPT 02 : FINE-TUNING
#  Niveau d'aide : MAXIMUM
# =====================================================================================
#
#  OBJECTIF : apprendre à CamemBERT (un modèle qui "connaît" déjà le français) à dire
#  si un avis est positif ou négatif. C'est du FINE-TUNING : on part d'un modèle déjà
#  pré-entraîné et on le spécialise sur notre tâche avec peu de données.
#
#  OÙ LE LANCER :
#   1. D'abord en TEST RAPIDE sur ton PC (64 exemples, 1 epoch, rien n'est publié) :
#        .\local.ps1 -Script scripts\02_training.py -Rapide
#      Tant que ça plante, tu corriges ici : c'est gratuit et rapide.
#   2. Quand le test rapide passe : git push, puis lancement sur GPU Hugging Face :
#        .\job.ps1 -Script scripts\02_training.py -Flavor t4-small
#      (environ 10 à 15 min sur un T4, payé à la seconde sur les crédits Ynov)
#
#  DOC UTILE :
#   - Chapitre "Fine-tuning" du cours HF (fr) : https://huggingface.co/learn/llm-course/fr/chapter3/1
#   - Le Trainer : https://huggingface.co/docs/transformers/main_classes/trainer
#   - Le modèle de base : https://huggingface.co/almanach/camembert-base
# =====================================================================================

import os


def verifier(condition, message_si_pas_bon, message_si_bon):
    """Arrête le script avec une explication si un bloc n'est pas fini."""
    if not condition:
        raise SystemExit(f"\n❌ PAS ENCORE BON : {message_si_pas_bon}\n")
    print(f"✅ {message_si_bon}")


# --- Config (déjà faite) ---
HF_ORG = os.environ.get("HF_ORG", "ynov")
GROUPE = os.environ.get("GROUPE", "groupeA")
RESOURCE_GROUP_ID = os.environ.get("RESOURCE_GROUP_ID") or None
MODEL_ID = f"{HF_ORG}/datalab-s01-sentiment-films-{GROUPE}"   # là où ton modèle sera publié
DATASET_ID = "tblard/allocine"
CHECKPOINT = "almanach/camembert-base"
LABELS = ["negatif", "positif"]
MAXLEN = 256                                    # longueur max d'un avis, en tokens (voir script 01)
TEST_RAPIDE = os.environ.get("TEST_RAPIDE") == "1"   # mis à 1 par "local.ps1 -Rapide"
if TEST_RAPIDE:
    print("⚡ MODE TEST RAPIDE : petit échantillon, 1 epoch, rien n'est publié")


# =====================================================================================
# BLOC 1 · Charger et réduire le dataset (même code que le script 01)
# =====================================================================================
# INDICE : reprends tes blocs 1 et 2 du script 01 :
#   from datasets import load_dataset
#   ds = load_dataset(DATASET_ID).rename_column("review", "text")
#   ds["train"] = ds["train"].shuffle(seed=42).select(range(N_TRAIN))   (idem validation / test)

N_TRAIN, N_VAL, N_TEST = (64, 32, 32) if TEST_RAPIDE else (10000, 2000, 2000)
ds = None  # TODO

verifier(ds is not None and len(ds["train"]) == N_TRAIN,
         "Bloc 1 : charge le dataset, renomme review en text, et réduis les 3 splits.",
         "Bloc 1 : dataset prêt")


# =====================================================================================
# BLOC 2 · Tokeniser
# =====================================================================================
# POURQUOI : le modèle ne lit que des nombres. Le TOKENIZER transforme le texte en
#            liste d'identifiants de tokens ("input_ids"). Il faut utiliser LE tokenizer
#            du modèle (chaque modèle a son propre vocabulaire).
#            - truncation=True + max_length=MAXLEN : on coupe les avis trop longs
#            - ds.map(..., batched=True) applique la fonction à tout le dataset, par paquets (rapide)
#
# INDICE :
#   from transformers import AutoTokenizer
#   tok = AutoTokenizer.from_pretrained(CHECKPOINT)
#   def tokeniser(batch):
#       return tok(batch["text"], truncation=True, max_length=MAXLEN)
#   ds_tok = ds.map(tokeniser, batched=True)

tok = None     # TODO
ds_tok = None  # TODO

verifier(ds_tok is not None and "input_ids" in ds_tok["train"].column_names,
         'Bloc 2 : crée le tokenizer (tok) et le dataset tokenisé (ds_tok) qui doit avoir une colonne "input_ids".',
         "Bloc 2 : textes tokenisés")
print("Exemple de tokens :", tok.convert_ids_to_tokens(ds_tok["train"][0]["input_ids"][:15]))


# =====================================================================================
# BLOC 3 · Charger le modèle
# =====================================================================================
# POURQUOI : AutoModelForSequenceClassification = CamemBERT + une petite "tête" de
#            classification (une couche qui sort 2 scores : négatif / positif).
#            La tête est neuve (non entraînée) : c'est elle surtout qu'on va entraîner.
#            id2label / label2id servent à afficher "positif" au lieu de "LABEL_1".
#            Le message "Some weights ... newly initialized" est NORMAL : c'est la tête.
#
# INDICE :
#   from transformers import AutoModelForSequenceClassification
#   model = AutoModelForSequenceClassification.from_pretrained(
#       CHECKPOINT, num_labels=2,
#       id2label={0: "negatif", 1: "positif"}, label2id={"negatif": 0, "positif": 1})

model = None  # TODO

verifier(model is not None and model.config.num_labels == 2,
         "Bloc 3 : charge le modèle avec num_labels=2.",
         "Bloc 3 : modèle chargé")


# =====================================================================================
# BLOC 4 · Les métriques
# =====================================================================================
# POURQUOI : pendant l'entraînement, le Trainer évalue le modèle sur la validation à
#            chaque epoch. Il nous donne les prédictions brutes ("logits" : 2 scores par avis)
#            et les vrais labels. On choisit la classe avec le plus grand score (argmax),
#            puis on calcule :
#            - accuracy : % de bonnes réponses
#            - f1       : équilibre entre précision et rappel (utile si les classes sont déséquilibrées)
#
# Cette fonction est DONNÉE. Lis-la et comprends-la : c'est la même pour presque tous les projets.
import numpy as np
from sklearn.metrics import accuracy_score, f1_score


def calculer_metriques(p):
    predictions = np.argmax(p.predictions, axis=1)   # classe avec le plus grand score
    vrais = p.label_ids
    return {"accuracy": accuracy_score(vrais, predictions), "f1": f1_score(vrais, predictions)}


# =====================================================================================
# BLOC 5 · Les réglages de l'entraînement (TrainingArguments)
# =====================================================================================
# POURQUOI chaque réglage :
#   output_dir="outputs"              : où le Trainer sauvegarde ses checkpoints
#   num_train_epochs=3                : nombre de passages complets sur le train (3 suffit souvent)
#   learning_rate=2e-5                : petit, car le modèle sait déjà beaucoup ; trop grand = il "oublie"
#   per_device_train_batch_size=16    : nb d'avis traités ensemble (plus = plus rapide mais plus de mémoire GPU)
#   eval_strategy="epoch"             : évaluer sur la validation à la fin de chaque epoch
#   save_strategy="epoch"             : sauvegarder à chaque epoch (doit être pareil que eval_strategy)
#   load_best_model_at_end=True       : à la fin, garder le MEILLEUR epoch, pas forcément le dernier
#   metric_for_best_model="f1"        : "meilleur" = meilleur f1 sur la validation
#   fp16=torch.cuda.is_available()    : calculs en demi-précision sur GPU (2x plus rapide), pas sur CPU
#   push_to_hub=not TEST_RAPIDE       : publier sur le Hub (sauf en test rapide)
#   hub_model_id=MODEL_ID             : nom du repo du modèle sur le Hub
#   report_to="none"                  : pas d'outil de suivi externe (wandb...)
#
# INDICE : tout est là au-dessus, il suffit de l'écrire :
#   import torch
#   from transformers import TrainingArguments
#   args = TrainingArguments(output_dir="outputs", num_train_epochs=..., ...)

EPOCHS = 1 if TEST_RAPIDE else 3
args = None  # TODO (utilise EPOCHS pour num_train_epochs)

verifier(args is not None and args.load_best_model_at_end,
         "Bloc 5 : crée args = TrainingArguments(...) avec load_best_model_at_end=True.",
         "Bloc 5 : réglages prêts")


# =====================================================================================
# BLOC 6 · Créer la repo du modèle (DONNÉ)
# =====================================================================================
# Chez Ynov, on n'a le droit d'écrire que dans notre "resource group".
# On crée donc la repo du modèle dedans AVANT l'entraînement, sinon la publication échoue (403).
if not TEST_RAPIDE:
    from huggingface_hub import create_repo
    create_repo(MODEL_ID, exist_ok=True, resource_group_id=RESOURCE_GROUP_ID)


# =====================================================================================
# BLOC 7 · Entraîner
# =====================================================================================
# POURQUOI : le Trainer fait toute la boucle d'entraînement à notre place
#            (batchs, calcul de l'erreur, mise à jour des poids, évaluation, sauvegarde).
#            - DataCollatorWithPadding : les avis n'ont pas tous la même longueur ;
#              il complète ("padde") chaque batch à la même taille.
#            - processing_class=tok : le tokenizer sera publié avec le modèle.
#
# INDICE :
#   from transformers import Trainer, DataCollatorWithPadding
#   trainer = Trainer(model=model, args=args,
#                     train_dataset=ds_tok["train"], eval_dataset=ds_tok["validation"],
#                     processing_class=tok, data_collator=DataCollatorWithPadding(tok),
#                     compute_metrics=calculer_metriques)
#   trainer.train()

trainer = None  # TODO (puis lance trainer.train())

verifier(trainer is not None and trainer.state.global_step > 0,
         "Bloc 7 : crée le Trainer ET lance trainer.train().",
         "Bloc 7 : entraînement terminé")


# =====================================================================================
# BLOC 8 · Note finale sur le test + publication
# =====================================================================================
# POURQUOI : le test n'a JAMAIS été vu pendant l'entraînement : c'est la vraie note.
#            Objectif du sujet : accuracy ≥ 90 %.
#
# INDICE :
#   resultats = trainer.evaluate(ds_tok["test"], metric_key_prefix="test")
#   puis, si on n'est pas en test rapide :
#   trainer.push_to_hub(finetuned_from=CHECKPOINT, tasks="text-classification", language="fr")

resultats = None  # TODO

verifier(resultats is not None and "test_accuracy" in resultats,
         'Bloc 8 : évalue sur ds_tok["test"] avec metric_key_prefix="test".',
         "Bloc 8 : évaluation faite")
print(f"Accuracy test : {resultats['test_accuracy']:.1%} | F1 test : {resultats['test_f1']:.3f}")

# TODO : publie le modèle (seulement si pas TEST_RAPIDE)


if not TEST_RAPIDE:
    print(f"🎉 Modèle en ligne : https://huggingface.co/{MODEL_ID}")
    print("   Pense à compléter la model card sur le Hub (usage, données, résultats, limites).")
# 👉 Note ton essai dans le journal (docs/memoire_technique.md) : epochs, learning rate, accuracy val/test.
