import gradio as gr
from transformers import pipeline

MODEL_ID = "datalab-comp-ynov/s01-sentiment-films-groupeA"  # à adapter
clf = pipeline("text-classification", model=MODEL_ID, top_k=None, truncation=True)

def scores(texte):
    res = clf(texte)
    return res[0] if isinstance(res[0], list) else res

def predict(texte):
    return {r["label"]: r["score"] for r in scores(texte)}

gr.Interface(
    fn=predict,
    inputs=gr.Textbox(lines=5, label="Texte"),
    outputs=gr.Label(label="Prédiction"),
    title="Sentiment d'avis de films en français",
    description="Prédire si un avis est positif ou négatif. Le projet idéal pour démarrer et prendre en main le Trainer.",
    examples=["Un chef-d'œuvre, les acteurs sont bluffants et la fin m'a mis une claque.", "Deux heures d'ennui, scénario prévisible, je me suis endormi."],
).launch()
