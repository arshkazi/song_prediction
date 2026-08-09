# Song Popularity & Success Prediction Pipeline

An end-to-end Machine Learning pipeline and API service designed to predict song popularity and hit likelihood based on acoustic audio features, structural metadata, and algorithmic audio characteristics.

---

## Executive Summary & System Overview

In the modern music streaming ecosystem, predicting track performance and hit potential before deployment is a high-value challenge. This repository implements a supervised Machine Learning framework that ingests track metadata and audio metrics—such as acousticness, danceability, energy, valence, loudness, and tempo—to perform predictive modeling on track popularity and success classification.

The codebase covers the entire machine learning lifecycle: from exploratory data analysis and feature engineering to hyperparameter optimization, model benchmarking, and REST API deployment for real-time inference.

---

## Architecture & Pipeline Flow

The system operates across four primary pipeline stages:

1. **Ingestion & Preprocessing:** Data extraction, missing value imputation, outlier detection, and scaling of acoustic feature vectors.
2. **Feature Engineering & Selection:** Correlation matrix analysis, dimensionality reduction, feature interaction generation, and multi-collinearity filtering (VIF analysis).
3. **Model Training & Evaluation:** Benchmarking multiple algorithms (Random Forest, XGBoost, LightGBM, Logistic Regression) using k-fold cross-validation and hyperparameter tuning.
4. **Inference & Serving:** Exposing the optimized pipeline via a lightweight RESTful API endpoint for real-time scoring.

---

## Technical Stack & Dependencies

* **Language:** Python 3.10+
* **Data Processing & Analytics:** Pandas, NumPy, SciPy
* **Machine Learning & Modeling:** Scikit-Learn, XGBoost, LightGBM
* **Model Evaluation & Visualization:** Matplotlib, Seaborn, SHAP (Explainable AI)
* **Model Persistence & Serving:** Joblib, FastAPI, Uvicorn

---

## Directory Structure

```text
song_prediction/
├── data/
│   ├── raw/                  # Raw dataset files
│   └── processed/            # Cleaned, engineered feature datasets
├── models/                   # Serialized model artifacts (.pkl / .joblib)
├── notebooks/                # Exploratory Data Analysis & experiments
│   ├── 01_eda.ipynb
│   ├── 02_feature_engineering.ipynb
│   └── 03_model_benchmarking.ipynb
├── src/
│   ├── data_loader.py        # Data loading and validation routines
│   ├── preprocessing.py     # Scaling, encoding, and transformation pipelines
│   ├── train.py              # Model training, cross-validation, and tuning
│   └── predict.py            # Batch and single-sample inference logic
├── app.py                    # REST API entry point for live inference
├── requirements.txt          # Frozen dependency specifications
└── README.md                 # Technical repository documentation
Engineering Highlights & Key Decisions
Leakage Prevention: All scalers and transformers are fit strictly on the training splits within cross-validation folds to prevent data leakage during feature generation.

Class Imbalance Handling: Implemented SMOTE (Synthetic Minority Over-sampling Technique) and class-weight balancing strategies to address hit vs. non-hit dataset skew.

Explainable AI (XAI): Integrated SHAP value extraction to quantify feature importance, providing actionable insight into why specific audio profiles correlate with higher listener engagement.

Modular Pipeline Architecture: Isolated preprocessing, training, and evaluation code into re-usable, object-oriented Python modules rather than relying solely on interactive notebooks.

Performance & Evaluation Metrics
Models are evaluated using standard quantitative regression and classification metrics to ensure balanced generalization:

Classification Target (Hit vs. Non-Hit): Evaluated on ROC-AUC, F1-Score, Precision, and Recall.

Regression Target (Popularity Score 0–100): Evaluated on Root Mean Squared Error (RMSE) and Mean Absolute Error (MAE).

Cross-Validation: 5-Fold Stratified K-Fold to prevent variance skew across genres and metadata distributions.

Getting Started & Local Execution
Follow these steps to set up the environment and run the training pipeline locally.

1. Environment Setup
Clone the repository and set up a clean Python virtual environment:

Bash
git clone [https://github.com/arshkazi/song_prediction.git](https://github.com/arshkazi/song_prediction.git)
cd song_prediction
python3 -m venv venv
source venv/bin/activate  # On Windows use: venv\Scripts\activate
2. Install Dependencies
Install all required production and modeling libraries:

Bash
pip install --upgrade pip
pip install -r requirements.txt
3. Run Training & Evaluation Pipeline
Execute the automated training workflow to preprocess data, train models, and export serialized artifacts:

Bash
python src/train.py
4. Serve live Inference Endpoint
Launch the local REST API server to accept HTTP request payloads for real-time track scoring:

Bash
python app.py
Access the interactive API documentation at:

Plaintext
http://localhost:8000/docs
API Reference Example
Inference Endpoint: POST /predict
Request Payload:

JSON
{
  "danceability": 0.735,
  "energy": 0.812,
  "loudness": -4.21,
  "speechiness": 0.045,
  "acousticness": 0.12,
  "instrumentalness": 0.00,
  "liveness": 0.11,
  "valence": 0.68,
  "tempo": 120.04,
  "duration_ms": 210000
}
Response Payload:

JSON
{
  "predicted_popularity_score": 84.5,
  "hit_classification": "High Hit Potential",
  "confidence_score": 0.892
}
License & Maintenance
Maintained by Kazi Mohammed Arsh. Code is structured for continuous integration and scalability. For bugs or feature enhancements, submit a pull request or open an issue in the repository.

Contact & Professional Links
Live Interactive Application: https://arshkazi.github.io/arsh-core-v1/

GitHub Organization Profile: https://github.com/arshkazi

LinkedIn Professional Network: https://www.linkedin.com/in/kazi-mohammed-arsh-132a63213/

Direct Email: arsh.lakers@gmail.com
