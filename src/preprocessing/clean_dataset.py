import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import joblib
def clean_protocol(x):
    x = str(x).lower().strip()

    if "agon" in x:
        return "agonist"
    if "flex" in x:
        return "flexible antagonist"
    if "fix" in x or "fixed" in x:
        return "fixed antagonist"
    return x

def remove_duplicates(df):
    before = len(df)
    df = df.drop_duplicates()
    after = len(df)
    print(f"🧹 Removed {before - after} duplicates")
    return df
def explore_data(df):

    print("\n🔍 INFO")
    print(df.info())

    print("\n📊 Missing values:")
    print(df.isna().sum())

    # Heatmap missing
    plt.figure(figsize=(10,6))
    sns.heatmap(df.isna(), cbar=False)
    plt.title("Missing values heatmap")
    plt.show()

    # Distribution numérique
    df.hist(bins=30, figsize=(12,8))
    plt.suptitle("Numeric distributions")
    plt.show()

    # Correlation matrix
    plt.figure(figsize=(10,7))
    sns.heatmap(df.corr(numeric_only=True), annot=True, cmap="coolwarm")
    plt.title("Correlation matrix")
    plt.show()
def preprocess_data(df):

    # Clean categorical
    df["Protocol"] = df["Protocol"].apply(clean_protocol)
    df["Patient Response"] = df["Patient Response"].str.lower().str.strip()

    # Map target
    target_map = {"low": 0, "optimal": 1, "high": 2}
    df["Patient Response"] = df["Patient Response"].map(target_map)

    # Features
    numeric_features = ["cycle_number", "Age", "AMH", "n_Follicles", "E2_day5", "AFC"]
    categorical_features = ["Protocol"]

    X = df.drop(columns=["Patient Response"])
    y = df["Patient Response"]

    from sklearn.preprocessing import StandardScaler, OneHotEncoder
    from sklearn.impute import SimpleImputer
    from sklearn.compose import ColumnTransformer
    from sklearn.pipeline import Pipeline
    from sklearn.model_selection import train_test_split

    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(sparse_output=False))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features)
        ]
    )

    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    # Fit/Transform
    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)

    # Column names
    num_cols = numeric_features
    cat_cols = preprocessor.named_transformers_["cat"].named_steps["onehot"].get_feature_names_out(categorical_features)
    all_cols = list(num_cols) + list(cat_cols)

    # Convert DataFrame
    X_train_df = pd.DataFrame(X_train_processed, columns=all_cols)
    X_test_df = pd.DataFrame(X_test_processed, columns=all_cols)

    print("✅ Preprocessing completed.")
    return X_train_df, X_test_df, y_train, y_test,preprocessor
def run_preprocessing():
    X_train, X_test, y_train, y_test,preprocessor = preprocess_data(df)
    X_train.to_csv(r"C:\Users\lanouar\Desktop\assinement_data_science\data\processed\X_train_preprocessed.csv", index=False)
    X_test.to_csv(r"C:\Users\lanouar\Desktop\assinement_data_science\data\processed\X_test_preprocessed.csv", index=False)
    y_train.to_csv(r"C:\Users\lanouar\Desktop\assinement_data_science\data\processed\y_train.csv", index=False)
    y_test.to_csv(r"C:\Users\lanouar\Desktop\assinement_data_science\data\processed\y_test.csv", index=False)
    joblib.dump(preprocessor, "saved_models/preprocessor.joblib")

if __name__ == "__main__":
    df = pd.read_csv(r"C:\Users\lanouar\Desktop\assinement_data_science\data\raw\patients.csv")

    # Cleaning step
    df = remove_duplicates(df)

    # EDA BEFORE normalization
    explore_data(df)
    #run_preprocessing()

    # Preprocessing

    print("\n✅ Préprocessing terminé avec succès !")
    print("📁 Fichiers exportés dans votre répertoire.")
