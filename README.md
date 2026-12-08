# Fraud Detection for Financial Risk Management

End-to-end machine learning project focused on detecting fraudulent financial transactions in a highly imbalanced dataset.

This project uses the PaySim-based Online Payments Fraud Detection dataset and covers the complete workflow from exploratory data analysis and feature engineering to class imbalance handling, model development, validation, robustness testing, and SHAP-based model explainability.

## Project Overview

Fraud detection is challenging because fraudulent transactions are extremely rare compared with legitimate activity.

The dataset used in this project contains:

- 6,362,620 total transactions
- 8,213 fraudulent transactions
- 6,354,407 legitimate transactions
- 0.129% fraud rate
- Approximately 1 fraud transaction for every 775 transactions

Because of the severe class imbalance, accuracy alone is not a meaningful measure of model performance. The main evaluation metrics used in this project were precision, recall, F1-score, AUPRC, false positives, false negatives, and confusion matrices.

## Dataset

**Dataset:** Online Payments Fraud Detection Dataset  
**Source:** Kaggle  
https://www.kaggle.com/datasets/rupakroy/online-payments-fraud-detection-dataset

The dataset is based on **PaySim**, a synthetic mobile-money transaction simulator developed for fraud-detection research.

Each transaction contains information such as:

- Transaction type
- Transaction amount
- Sender balance before and after the transaction
- Receiver balance before and after the transaction
- Transaction time step
- Fraud indicator

The target variable is:

`isFraud`

where:

- `0` = Legitimate transaction
- `1` = Fraudulent transaction

## Exploratory Data Analysis

Exploratory analysis revealed several important fraud patterns.

- Fraud occurred only in `CASH_OUT` and `TRANSFER` transactions.
- Fraudulent transactions generally involved larger transaction amounts.
- `TRANSFER` transactions had the highest fraud rate.
- Original numerical variables showed relatively weak direct linear relationships with fraud.
- Sender-balance behavior showed the strongest fraud-related pattern.

One of the most important findings was that approximately **99.45% of fraudulent transactions had near-zero sender balance error**, compared with only about **20.27% of legitimate transactions**.

This finding led directly to the creation of new behavioral features.

## Feature Engineering

The final model used 14 predictor features.

Important engineered features included:

- `sender_balance_error`
- `sender_balance_consistency`
- `hour_of_day`

The transaction type variable was also one-hot encoded into:

- `type_CASH_IN`
- `type_CASH_OUT`
- `type_DEBIT`
- `type_PAYMENT`
- `type_TRANSFER`

Raw account identifiers such as `nameOrig` and `nameDest` were excluded because of their extremely high cardinality and the risk of learning account-specific patterns instead of reusable fraud behavior.

## Train, Validation, and Test Design

The dataset was divided into:

- 70% training
- 15% validation
- 15% untouched final test set

The training set was used for model development.

The validation set was used to compare class-imbalance strategies and choose the final modeling approach.

After the imbalance strategy was selected, the original training and validation sets were combined into an 85% final training set.

Oversampling was applied only to the training data.

The final 15% test set remained untouched until final model evaluation.

## Class Imbalance Handling

Three imbalance-handling strategies were compared using logistic regression as a baseline:

1. Class weighting
2. Random undersampling
3. Random oversampling

### Class Weighting

Class weighting achieved very high recall but produced a large number of false positives.

- Recall: 98.54%
- Precision: 2.84%
- False positives: 55,443

### Random Undersampling

Random undersampling also achieved very high recall but continued to generate too many false alerts.

- Recall: 98.90%
- Precision: 2.82%
- False positives: 56,091

### Random Oversampling

Moderate random oversampling provided a better balance between detecting fraud and controlling false positives.

A minority-to-majority ratio of `0.10` was used.

Results:

- Precision: 11.58%
- Recall: 88.68%
- F1-score: 20.49%
- AUPRC: 68.97%
- False positives: 11,122

Random oversampling was therefore selected for the final ensemble models.

## Models

Two tree-based ensemble models were evaluated:

### Random Forest

Final settings:

- 50 trees
- Maximum depth: 15
- `random_state = 42`
- Parallel processing enabled

### XGBoost

Final settings:

- 100 trees
- Maximum depth: 6
- Learning rate: 0.1
- `eval_metric = logloss`
- `random_state = 42`

Both models were trained on the same oversampled final training dataset.

## Final Model Results

Performance was evaluated on the untouched final test set containing:

- 954,393 transactions
- 953,161 legitimate transactions
- 1,232 fraudulent transactions

| Metric | Random Forest | XGBoost |
|---|---:|---:|
| Precision | 100.00% | 98.79% |
| Recall | 99.59% | 99.59% |
| F1-score | 99.80% | 99.19% |
| AUPRC | 99.77% | 99.76% |
| Fraud detected | 1,227 / 1,232 | 1,227 / 1,232 |
| False positives | 0 | 15 |
| False negatives | 5 | 5 |

Random Forest was selected as the final model because it achieved the same fraud-detection rate as XGBoost while producing fewer false positives.

## Chronological Validation

A chronological validation experiment was also performed to test whether the model remained effective when trained on earlier transactions and evaluated on later transactions.

Training period:

`steps 1–354`

Testing period:

`steps 355–743`

Random Forest results:

- Precision: 100.00%
- Recall: 99.95%
- F1-score: 99.98%
- AUPRC: approximately 100%
- False positives: 0
- False negatives: 2

The model remained strong even when evaluated on a later transaction period.

## Ablation Study

An ablation study was performed to measure the impact of the engineered sender-balance features.

The following features were removed:

- `sender_balance_error`
- `sender_balance_consistency`

Performance decreased substantially:

| Metric | Full Feature Set | Without Sender Features |
|---|---:|---:|
| Precision | 100.00% | 85.81% |
| Recall | 99.95% | 87.65% |
| F1-score | 99.98% | 86.72% |
| AUPRC | ~100.00% | 93.63% |
| False positives | 0 | 617 |
| False negatives | 2 | 526 |

This experiment showed that the engineered sender-balance features were major contributors to model performance.

## Model Explainability

SHAP was used to explain the predictions made by the final Random Forest model.

Important features included:

- `newbalanceOrig`
- `sender_balance_consistency`
- `sender_balance_error`
- `amount`
- `type_TRANSFER`
- `step`
- `hour_of_day`

SHAP was used for both:

- Global feature importance
- Individual transaction explanations

Local explanations were also examined for correctly detected fraud transactions and false-negative cases.

## Limitations

The PaySim dataset is synthetic, so some relationships may be more structured than those found in real financial transaction systems.

Fraud in this dataset occurs only in `CASH_OUT` and `TRANSFER` transactions, making transaction type unusually informative.

The engineered sender-balance features are also extremely strong predictors in this dataset.

The final results should therefore be interpreted as strong performance on the PaySim dataset rather than guaranteed performance on real financial data.

## Future Work

Possible extensions include:

- Testing the framework on real financial transaction data
- Creating richer customer and account behavioral features
- Probability calibration
- Business-cost-based threshold optimization
- Model monitoring
- Fraud-pattern drift detection
- Real-time fraud scoring
- Additional ensemble and anomaly-detection models

## Repository Structure

```text
Fraud-detection-Financial-Risk-Management/
│
├── FD.ipynb
├── F837G868_FINALREPORT.pdf
├── F837G868-RAJA PERUGU.pptx
├── F837G868_PROJECT_PROPOSAL.pdf
└── README.md
```

### Files

- `FD.ipynb` — Complete project implementation
- `F837G868_FINALREPORT.pdf` — Final capstone project report
- `F837G868-RAJA PERUGU.pptx` — Project presentation
- `F837G868_PROJECT_PROPOSAL.pdf` — Original project proposal
- `README.md` — Project documentation

## How to Run the Project

### 1. Clone the Repository

```bash
git clone https://github.com/raja-perugu07/Fraud-detection-Financial-Risk-Management.git
cd Fraud-detection-Financial-Risk-Management
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate the environment.

**Windows**

```bash
venv\Scripts\activate
```

**macOS/Linux**

```bash
source venv/bin/activate
```

### 3. Install Required Libraries

```bash
pip install pandas numpy matplotlib seaborn scikit-learn xgboost shap imbalanced-learn jupyter
```

### 4. Download the Dataset

Download the Online Payments Fraud Detection dataset from Kaggle:

https://www.kaggle.com/datasets/rupakroy/online-payments-fraud-detection-dataset

Download the CSV file and place it in the same directory as `FD.ipynb`.

If the dataset is stored in another location, update the file path in the notebook before running it.

### 5. Start Jupyter Notebook

```bash
jupyter notebook
```

Open:

```text
FD.ipynb
```

### 6. Run the Notebook

Run the notebook cells from top to bottom.

The notebook covers:

- Data loading
- Data-quality checks
- Exploratory data analysis
- Feature engineering
- Class-imbalance experiments
- Random Forest training
- XGBoost training
- Model evaluation
- Chronological validation
- Ablation testing
- SHAP explainability
- Error analysis

## Tools and Technologies

- Python
- Jupyter Notebook
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- imbalanced-learn
- XGBoost
- SHAP

## References

The project methodology was supported by published work on imbalanced learning, ensemble models, PaySim fraud detection, precision-recall evaluation, and SHAP explainability.

Key references include:

- Breiman, L. (2001). Random Forests.
- Chen, T., & Guestrin, C. (2016). XGBoost: A Scalable Tree Boosting System.
- He, H., & Garcia, E. A. (2009). Learning from Imbalanced Data.
- Dal Pozzolo, A., et al. (2015). Calibrating Probability with Undersampling for Unbalanced Classification.
- Lopez-Rojas, E. A., Elmir, A., & Axelsson, S. (2016). PaySim: A Financial Mobile Money Simulator for Fraud Detection.
- Lundberg, S. M., & Lee, S. I. (2017). A Unified Approach to Interpreting Model Predictions.
- Saito, T., & Rehmsmeier, M. (2015). The Precision-Recall Plot Is More Informative than the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets.
- Stojanović, B., et al. (2021). Follow the Trail: Machine Learning for Fraud Detection in Fintech Applications.

Full references are available in the final project report.

## Project Information

**Course:** CS 896 - Capstone Project in Data Science  
**University:** Wichita State University  
**Instructor:** Dr. Lokesh Das  

**Developed by:** Raja Perugu
