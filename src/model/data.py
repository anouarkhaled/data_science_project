import pandas as pd
def load_preprocessed_data_for_training():
  """
  Load preprocessed training data from CSV files."""
  X_train=pd.read_csv("data/processed/X_train_preprocessed.csv")
  y_train=pd.read_csv("data/processed/y_train.csv")
  return X_train,y_train
def load_preprocessed_data_for_testing():
    """
    Load preprocessed testing data from CSV files."""
    X_test=pd.read_csv("data/processed/X_test_preprocessed.csv")
    y_test=pd.read_csv("data/processed/y_test.csv")
    return X_test,y_test
import pandas as pd
def clean_protocol(x):
    """clean the Protocol column values"""
    x = str(x).lower().strip()
    if "agon" in x:
        return "agonist"
    if "flex" in x:
        return "flexible antagonist"
    if "fix" in x or "fixed" in x:
        return "fixed antagonist"
    return x
def preprocess_test_data(df_test, preprocessor):
    """Preprocess test data using the provided preprocessor."""

    df_test["Protocol"] = df_test["Protocol"].apply(clean_protocol)
    numeric_features = ["cycle_number", "Age", "AMH", "n_Follicles", "E2_day5", "AFC"]
    categorical_features = ["Protocol"]
    # Transforme
    X_test_processed = preprocessor.transform(df_test)
    # column names
    cat_cols = preprocessor.named_transformers_["cat"].named_steps["onehot"].get_feature_names_out(categorical_features)
    all_cols = list(numeric_features) + list(cat_cols)
    # Convert to DataFrame
    X_test_df = pd.DataFrame(X_test_processed, columns=all_cols)
    return X_test_df

if __name__ == "__main__":
     import os
     print(os.getcwd())
