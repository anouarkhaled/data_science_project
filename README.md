# IVF Patient Response Prediction System

A machine learning project to predict patient ovarian response in IVF treatment.

## 🚀 Quick Start

### 1. Setup
```bash
# Activate virtual environment
.\venv\Scripts\Activate.ps1

# Install dependencies
pip install -r requirements.txt
```

### 2. Run Web Application
```bash
cd src/model
streamlit run app.py
```
Opens at `http://localhost:8501`

### 3. Data Processing
```bash
python -m src.preprocessing.clean_dataset
```

## 📁 Project Structure
```
├── data/
│   ├── raw/          # Raw patient data
│   └── processed/    # Cleaned & processed data
├── src/
│   ├── preprocessing/  # Data cleaning & feature engineering
│   └── model/         # Training, evaluation & predictions
├── EDA_notebook.ipynb # Exploratory Data Analysis
└── README.md
```

## 📊 Features
- **Data Cleaning**: Handle missing values, standardize formats
- **Feature Engineering**: Create medical & interaction features
- **Models**: Logistic Regression & XGBoost classifiers
- **Web App**: Interactive Streamlit interface for predictions
- **EDA**: Comprehensive exploratory analysis notebook

## 🔧 Technologies
- Python 3.8+
- pandas, numpy, scikit-learn
- XGBoost for gradient boosting
- Streamlit for web interface
- joblib for model serialization