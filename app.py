import gradio as gr
import pandas as pd
import pickle
import numpy as np

with open("medical_insurance_model.pkl", "rb") as f:
    model = pickle.load(f)

def predict_charges(age, sex, bmi, children, smoker, region):

    input_df = pd.DataFrame([[
        age, sex, bmi, children, smoker, region
    ]], 
    columns=[
        "age", "sex", "bmi", "children", "smoker", "region"
    ])

    prediction = model.predict(input_df)[0]

    return f"Predicted Insurance Charges: ${prediction:,.2f}"

#Gradio Interface Inputs
inputs = [
    gr.Number(label="Age", value=30),
    gr.Radio(["male", "female"], label="Sex"),
    gr.Number(label="BMI", value=25.0),
    gr.Slider(0, 8, step=1, label="Number of Children"),
    gr.Radio(["yes", "no"], label="Smoker"),
    gr.Dropdown(
        ["northeast", "northwest", "southeast", "southwest"],
        label="Region"
    )
]

app = gr.Interface(
    fn=predict_charges,
    inputs=inputs,
    outputs="text",
    title="Medical Insurance Charges Predictor",
    description="Predict medical insurance charges using demographic and lifestyle information"
)

app.launch(share=True)
