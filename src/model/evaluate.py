import joblib
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    log_loss,
    balanced_accuracy_score,
    classification_report
)

from data import load_preprocessed_data_for_testing
def evaluate_logistic_regression():
    """
    Evaluate the Logistic Regression model on the test set."""
    print(" Loading preprocessed test data...")
    X_test, y_test = load_preprocessed_data_for_testing()

    print(" Loading Logistic Regression model...")
    model = joblib.load("src/model/saved_models/logistic_multinomial.joblib")

    print(" Predicting...")
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)
    print("\n LOGISTIC REGRESSION EVALUATION")
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print("Balanced Accuracy:", balanced_accuracy_score(y_test, y_pred))
    print("F1 Macro:", f1_score(y_test, y_pred, average="macro"))
    print("Log Loss:", log_loss(y_test, y_proba))
    print("\nClassification Report:\n", classification_report(y_test, y_pred))

def evaluate_xgboost():
    """
    Evaluate the XGBoost model on the test set."""

    print(" Loading preprocessed test data...")
    X_test, y_test = load_preprocessed_data_for_testing()

    print(" Loading XGBoost model...")
    model = joblib.load("src/model/saved_models/xgboost_model.joblib")

    print("Predicting...")
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)

    print("\n XGBOOST EVALUATION")
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print("Balanced Accuracy:", balanced_accuracy_score(y_test, y_pred))
    print("F1 Macro:", f1_score(y_test, y_pred, average="macro"))
    print("Log Loss:", log_loss(y_test, y_proba))
    print("\nClassification Report:\n", classification_report(y_test, y_pred))
if __name__ == "__main__":
    evaluate_logistic_regression()
    evaluate_xgboost()
   
