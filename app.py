import streamlit as st
from predictor import Tox21Predictor

st.title("Tox21 Toxicity Prediction")
st.write("Enter a SMILES string to predict molecular toxicity for 12 tasks.")

smiles_input = st.text_input("SMILES:")

predictor = Tox21Predictor("tox21_gin_model.pth")

if st.button("Predict"):
    if smiles_input.strip()=="":
        st.warning("Please enter a SMILES string")
    else:
        results = predictor.predict(smiles_input)
        if "error" in results:
            st.error(results["error"])
        else:
            st.table(results)
