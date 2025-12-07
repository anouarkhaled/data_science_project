# app.py
import streamlit as st
import pandas as pd
import joblib
import shap
import matplotlib.pyplot as plt
import numpy as np
from data import preprocess_test_data
# -------------------------------
# Load models and preprocessor
# -------------------------------
xgb_model = joblib.load("saved_models/xgboost_model.joblib")
preprocessor = joblib.load("saved_models/preprocessor.joblib")  # Preprocessor used in training
classes = ["low", "optimal", "high"]

# -------------------------------
# Streamlit App
# -------------------------------
st.title("IVF Patient Response Prediction")
st.markdown("""
Predict ovarian response for a patient using a trained XGBoost model.
Enter the patient's details below.
""")

# -------------------------------
# User inputs
# -------------------------------
cycle_number = st.number_input("Cycle number", min_value=1, max_value=20, value=1)
age = st.number_input("Age", min_value=18, max_value=50, value=30)
amh = st.number_input("AMH (ng/mL)", min_value=0.0, max_value=20.0, value=2.0, step=0.1)
n_follicles = st.number_input("Number of follicles", min_value=0, max_value=50, value=10)
e2_day5 = st.number_input("E2 day5 (pg/mL)", min_value=0, max_value=5000, value=200)
afc = st.number_input("AFC", min_value=0, max_value=50, value=12)
protocol = st.selectbox("Protocol", ["flexible antagonist", "fixed antagonist", "agonist"])

# Prepare dataframe
sample = pd.DataFrame([{
    "cycle_number": cycle_number,
    "Age": age,
    "AMH": amh,
    "n_Follicles": n_follicles,
    "E2_day5": e2_day5,
    "AFC": afc,
    "Protocol": protocol
}])

# -------------------------------
# Run prediction
# -------------------------------
if st.button("Predict"):
    X_proc = preprocess_test_data(sample,preprocessor)
    y_pred = xgb_model.predict(X_proc)
    y_proba = xgb_model.predict_proba(X_proc)[0]
    classes = ["low", "optimal", "high"]
    pred_class = classes[np.argmax(y_proba)]
    
    st.subheader("Prediction Results")
    st.write(f"Predicted class: **{pred_class.upper()}**")
    
    st.subheader("Probabilities")
    prob_df = pd.DataFrame({
        "Class": classes,
        "Probability": [f"{p*100:.1f}%" for p in y_proba]
    })
    st.table(prob_df)
    
    # -------------------------------
    st.subheader("Feature Importance (SHAP)")

    # Explainer XGBoost
    explainer = shap.TreeExplainer(xgb_model)
    X_proc_df = pd.DataFrame(X_proc, columns=preprocessor.get_feature_names_out())
    shap_values = explainer(X_proc_df)  # SHAP values multi-output

    # shap_values.values shape: (n_samples, n_features, n_classes)
    # On prend le premier (ou unique) échantillon pour afficher
    shap_values_array = shap_values.values[0]  # (n_features, n_classes)

    # Bar plot pour chaque classe
    colors = ["skyblue", "salmon", "lightgreen"]

    for i, cls in enumerate(classes):
        fig, ax = plt.subplots(figsize=(8,6))
        
        # Tri par valeur absolue pour plus de lisibilité
        sorted_idx = np.argsort(np.abs(shap_values_array[:, i]))
        
        ax.barh(
            [X_proc_df.columns[j] for j in sorted_idx],
            shap_values_array[sorted_idx, i],
            color=colors[i]
        )
        ax.set_xlabel("SHAP value")
        ax.set_title(f"Feature impact for class '{cls}'")
        st.pyplot(fig)