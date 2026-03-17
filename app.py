import streamlit as st
import joblib

model = joblib.load("model.pkl")

st.title("🍫 Brownie Texture Predictor")

flour = st.slider("Flour", 50, 200)
sugar = st.slider("Sugar", 50, 200)
butter = st.slider("Butter", 50, 200)
eggs = st.slider("Eggs", 1, 4)
cocoa = st.selectbox("Cocoa (1 = yes, 0 = no)", [0,1])
bake_time = st.slider("Bake Time", 20, 40)

if st.button("Predict"):
    result = model.predict([[flour, sugar, butter, eggs, cocoa, bake_time]])
    st.success(f"Texture: {result[0]}")
