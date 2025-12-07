import pandas as pd
import joblib
from data import preprocess_test_data
import shap
import matplotlib.pyplot as plt
# Load models & preprocessor
logreg_model = joblib.load(r"src\model\saved_models\logistic_multinomial.joblib")
xgb_model = joblib.load(r"src\model\saved_models\xgboost_model.joblib")
preprocessor = joblib.load(r"src\model\saved_models\preprocessor.joblib")

def predict_logistic(df_new: pd.DataFrame):
    """
    Predict patient response using Logistic Regression.
    Input: raw DataFrame with same structure as training data.
    """
     # Apply preprocessing pipeline
    X_proc=preprocess_test_data(df_new, preprocessor)
    # Predictions
    y_pred = logreg_model.predict(X_proc)
    y_proba = logreg_model.predict_proba(X_proc)
    classes = ["low", "optimal", "high"]
    print("logsitic regression prediction", classes[y_pred[0]])
    print("Logistic Regression Probabilities:")
    for cls, p in zip(classes, y_proba[0]):
      print(f"{p*100:.1f}% chance this patient is {cls} responsive")

    return y_pred, y_proba
def predict_xgboost(df_new: pd.DataFrame):
    """
    Predict patient response using XGBoost.
    Input: raw DataFrame with same features as training data.
    """
     # Apply preprocessing pipeline
    X_proc=preprocess_test_data(df_new, preprocessor)
    # Predictions
    y_pred = xgb_model.predict(X_proc)
    y_proba = xgb_model.predict_proba(X_proc)
    classes = ["low", "optimal", "high"]
    print("xgboost_prediction",  classes[y_pred[0]])  
    print("xgboost  Probabilities:")   
    for cls, p in zip(classes, y_proba[0]):
      print(f"{p*100:.1f}% chance this patient is {cls} responsive")
    return y_pred, y_proba
def plot_shap_explanation(example, preprocessor):
        """
        Plot SHAP explanations for a given example using the XGBoost model."""
        X_proc = preprocess_test_data(example,preprocessor)  # exemple doit être dict ou DataFrame 1 ligne
        X_proc_df = pd.DataFrame(X_proc, columns=preprocessor.get_feature_names_out())  # colonnes après preprocessing

        explainer = shap.TreeExplainer(xgb_model)
        shap_values = explainer(X_proc_df)  # retourne un objet shap.Explanation

        # Affichage bar plot SHAP pour chaque classe
        classes = ["low", "optimal", "high"]
        for i, cls in enumerate(classes):
            print(f"\n🔹 SHAP values pour la classe '{cls}'")
            shap_values_class_i = shap_values.values[0][:, i]  # SHAP values pour cette instance et classe i
            
            # Création d'un DataFrame pour trier et afficher
            df_shap = pd.DataFrame({
                "Feature": X_proc_df.columns,
                "SHAP_value": shap_values_class_i
            }).sort_values(by="SHAP_value", key=abs, ascending=False)
            
            plt.figure(figsize=(8,5))
            plt.barh(df_shap["Feature"], df_shap["SHAP_value"], color="skyblue")
            plt.xlabel("SHAP value")
            plt.title(f"Impact des features pour la classe '{cls}'")
            plt.gca().invert_yaxis()  # afficher la feature la plus importante en haut
            plt.show()
if __name__ == "__main__":
    example = pd.DataFrame([{
        "cycle_number": 1.24,
        "Age": 42,
        "AMH": 4.36,
        "n_Follicles":24,
        "E2_day5": 3971.0,
        "AFC":9.0,
        "Protocol": "fixed anta"
    }])
    predict_xgboost(example)
    predict_logistic(example)
    plot_shap_explanation(example, preprocessor)


