# src/model/train.py

import joblib
import pandas as pd
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from data import load_preprocessed_data_for_training
def train_logistic_regression():
    """
    Train a Logistic Regression model with hyperparameter tuning."""
   
    print("Loading preprocessed training data...")
    X_train, y_train = load_preprocessed_data_for_training()
    print(" Training Logistic Regression (multinomial)...")
    # Define model and hyperparameter grid
    logreg = LogisticRegression(
        multi_class="multinomial",
        solver="saga",
        max_iter=5000,
        class_weight="balanced"
    )
    param_grid = {"C": [0.01, 0.1, 1, 10]}
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    # Set up Grid Search
    grid = GridSearchCV(
        estimator=logreg,
        param_grid=param_grid,
        cv=cv,
        scoring="neg_log_loss",
        n_jobs=-1
    )
    # Fit Grid Search
    grid.fit(X_train, y_train)
    # Get best model
    best_model = grid.best_estimator_
    # Save the model
    joblib.dump(best_model, "src/model/saved_models/logistic_multinomial.joblib")
def train_xgboost_model():
    """
    Train an XGBoost model with hyperparameter tuning."""

    print("Loading preprocessed training data...")
    X_train, y_train = load_preprocessed_data_for_training()
    # Define model
    xgb = XGBClassifier(
        objective="multi:softprob",  # classification multiclasse
        eval_metric="mlogloss",      # log loss pour multi-classes
        max_depth=4,
        n_estimators=200,
        learning_rate=0.1,
        random_state=42
    )
    # Hyperparameter grid
    param_grid = {
        "n_estimators": [100, 200, 500],
        "max_depth": [3, 5, 7],
        "learning_rate": [0.01, 0.05, 0.1],
        "subsample": [0.7, 0.9, 1.0],
        "colsample_bytree": [0.7, 1.0]
    }
    # Set up Grid Search
    grid = GridSearchCV(
        estimator=xgb,
        param_grid=param_grid,
        scoring="neg_log_loss",
        cv=5,
        n_jobs=-1,
        verbose=1
    )
    # Fit Grid Search
    grid.fit(X_train, y_train)
    # Get best model
    best_xgb = grid.best_estimator_
    joblib.dump(best_xgb, "src/model/saved_models/xgboost_model.joblib")
if __name__ == "__main__":
    train_logistic_regression()
    train_xgboost_model()

