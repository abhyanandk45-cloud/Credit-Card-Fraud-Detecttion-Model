# Credit-Card-Fraud-Detecttion-Model
End-to-end ML pipeline for credit card fraud detection under class imbalance, featuring leakage-safe preprocessing, PR-AUC evaluation, and threshold tuning. 

# 💳 Credit Card Fraud Detection

🚀 **Live Demo (Streamlit App):** https://credit-card-fraud-detection-abhyanand.streamlit.app/

An end-to-end machine learning project that detects fraudulent credit card transactions under **extreme class imbalance**. This repository benchmarks multiple classifiers, compares balancing strategies (`class_weight='balanced'` vs. `SMOTE`), selects the optimal model using imbalance-aware metrics rather than misleading accuracy scores, and deploys it via an interactive **Streamlit** web application.

## 🎯 Business Problem & Why Accuracy Fails

Credit card fraud datasets are heavily skewed—fraud typically accounts for a tiny fraction of total transactions. A naive model predicting "legitimate" for every transaction can achieve **>99% accuracy** while catching **0% of fraud**.

To align with real-world financial risk, this project evaluates models using:

* **Average Precision (PR-AUC):** Measures ranking quality and precision-recall trade-offs on the minority (fraud) class.
* **ROC-AUC:** Measures overall separability between fraudulent and legitimate transactions across thresholds.
* **Recall (Sensitivity):** Measures how much actual fraud is caught (minimizing missed-fraud losses).
* **F1-Score:** Balances precision (avoiding false alarms for customers) and recall.

## 📊 Model Comparison Results

| Model | Average Precision (PR-AUC) | ROC-AUC | F1-Score | Recall |
| :--- | :---: | :---: | :---: | :---: |
| **Logistic Regression (Balanced)** | 67 | **97.0** | 11.0 | **87.0** |
| **Random Forest Classifier (Balanced)** | 80 | 94.0 | **82.0** | 73.0 |
| **XGBoost Classifier (Normal Weight)** | 67 | 86.0 | 72.0 | 69.0 |
| **XGBoost Classifier (SMOTE)** | **81** | **97.0** | 78.0 | 80.0 |


## 🏆 Selected Model & Key Takeaways

### Winner: `XGBoost Classifier (SMOTE)`
* **Best overall ranking power:** Achieves the highest **Average Precision (81)** and ties for the highest **ROC-AUC (97.0)**.
* **Strong fraud capture with manageable false positives:** Catches **80.0%** of fraudulent transactions (Recall) while maintaining a solid **78.0** F1-Score.

### Runner-Up: `Random Forest Classifier (Balanced)`
* Delivers the highest **F1-Score (82.0)** with slightly lower Average Precision (**80**) and Recall (**73.0**). A strong alternative if operational review capacity requires minimizing false alerts over catching marginal fraud cases.

### Notable Diagnostic Insight: `Logistic Regression (Balanced)`
* Despite a **97.0 ROC-AUC** and the highest **Recall (87.0)**, its **F1-Score drops to 11.0**. This classic signature indicates severe precision collapse caused by class weighting pushing predicted probabilities above the default `0.5` decision threshold.

## 🛠️ Tech Stack

* **Language:** Python 3.x
* **Web App / Deployment:** Streamlit
* **Data Manipulation:** Pandas, NumPy
* **Machine Learning:** Scikit-learn, XGBoost, Imbalanced-learn (`SMOTE`), Joblib
* **Visualization:** Matplotlib, Seaborn

## 📂 Project Structure

```text
credit-card-fraud-detection/
├── app.py                     # Streamlit web application for real-time fraud prediction
├── CC_fraud_detection.ipynb   # EDA, preprocessing, SMOTE resampling, and model benchmarking
├── model.joblib               # Saved best-performing model artifact (replace with exact filename)
├── sample_data/               # Sample CSV data for quick testing in the app
├── data/                      # Full dataset directory (gitignored for  large)
├── requirements.txt           # Python dependencies
└── README.md                  # Project documentation
```

## 🚀 Getting Started

1. **Clone the repository**
   ```bash
   git clone https://github.com/<abhyanandk45-cloud>/<Credit-Card-Fraud-Detecttion-Model>.git
   cd <Credit-Card-Fraud-Detecttion-Model>
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the Streamlit app locally**
   ```bash
   streamlit run app.py
   ```

4. **Explore the notebook**
   ```bash
   jupyter notebook CC_fraud_detection.ipynb
   ```

## 🔍 Methodological Rigor & Engineering Notes

* **Preventing Data Leakage:** Resampling (`SMOTE`) is strictly applied to the training fold only—never prior to `train_test_split`—to ensure realistic test-set evaluation.
* **Cost-Sensitive Thinking:** Because missed fraud and false-positive customer declines carry different dollar costs, the default `0.5` threshold should not be treated as final in production.

## 🔮 Future Improvements

* **Decision Threshold Optimization:** Tune classification thresholds on a validation set using Precision-Recall curves and an expected financial loss matrix.
* **Probability Calibration:** Compare `SMOTE` against native XGBoost `scale_pos_weight` with Platt Scaling / Isotonic Regression to improve probability reliability.
* **Explainability:** Integrate `SHAP` values to explain individual transaction flags for fraud analysts and regulatory compliance.
* **Containerization:** Dockerize the Streamlit app or wrap the model in a FastAPI endpoint for scalable real-time transaction scoring.

## 👤 Author
**Abhyanand Kumar**
