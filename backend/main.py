from fastapi import FastAPI
from pydantic import BaseModel
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch

app=FastAPI()

model_name = "j-hartmann/emotion-english-distilroberta-base"
tokenizer  = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSequenceClassification.from_pretrained(model_name)

class InputText(BaseModel):
    text: str

@app.post("/predict")
def predict_emotion(data: InputText):
    inputs = tokenizer(data.text,return_tensors="pt")
    output =  model(**inputs)
    logits = output.logits
    probs = torch.softmax(logits, dim=1)
    emotion_id = torch.argmax(probs).item()

    labels = ["anger","disgust","fear","joy","neutral","sadness","surprise"]
    predicted_emotion = labels[emotion_id]

    return {"emotion": predicted_emotion}