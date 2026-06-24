# Loan Approval Prediction System

A comprehensive machine learning solution for predicting loan approval status using advanced data preprocessing techniques and ensemble learning methods.

## Project Overview

This project implements an end-to-end machine learning pipeline to predict whether a loan application will be approved or rejected. The system processes financial and personal data, handles imbalanced datasets, and employs multiple classification algorithms to achieve high prediction accuracy.

## Repository Structure

```
loan-approval-prediction/
│
├── ML_LaonApproval.ipynb    # Main Jupyter notebook with complete implementation
├── loan_data.csv            # Dataset containing loan application information
└── README.md               # Project documentation
```

## Dataset Information

The dataset contains information about loan applicants with the following features:

### Features
| Feature | Description | Type |
|---------|-------------|------|
| person_age | Applicant's age | Numerical |
| person_gender | Gender of applicant | Categorical |
| person_education | Education level | Categorical |
| person_income | Annual income | Numerical |
| person_emp_exp | Years of employment experience | Numerical |
| person_home_ownership | Home ownership status | Categorical |
| loan_amnt | Loan amount requested | Numerical |
| loan_intent | Purpose of loan | Categorical |
| loan_int_rate | Interest rate on loan | Numerical |
| loan_percent_income | Loan amount as percentage of income | Numerical |
| cb_person_cred_hist_length | Length of credit history | Numerical |
| credit_score | Applicant's credit score | Numerical |
| previous_loan_defaults_on_file | Previous default history | Categorical |

### Target Variable
- `loan_status`: 0 (Not Approved) / 1 (Approved)

## Installation & Setup

### Prerequisites
```bash
Python 3.8+
pip (Python package manager)
```

### Dependencies
```bash
pip install -r requirements.txt
```

Required Libraries:
- **Data Processing**: pandas, numpy
- **Machine Learning**: scikit-learn, xgboost
- **Imbalanced Learning**: imbalanced-learn
- **Visualization**: matplotlib, seaborn
- **Deep Learning**: torch (for specific operations)

### Quick Start
```bash
# Clone the repository
git clone https://github.com/yourusername/loan-approval-prediction.git

# Navigate to the project directory
cd loan-approval-prediction

# Install dependencies
pip install -r requirements.txt

# Run the Jupyter notebook
jupyter notebook ML_LaonApproval.ipynb
```

## Methodology

### 1. Data Preprocessing

#### Numerical Features
- **Quantile Transformation**: Applied to achieve normal distribution, improving model performance
- **Standardization**: Features scaled to have zero mean and unit variance where necessary

#### Categorical Features
- **Ordinal Features**: Label Encoding for ordered categories
- **Nominal Features**: One-Hot Encoding for unordered categories

#### Outlier Detection
- **Per-Class IQR Method**: Applied separately for each target class to prevent data leakage
- **Robust Thresholding**: Used 1.5 * IQR to identify and remove outliers

#### Feature Selection
- **Correlation Analysis**: Removed highly correlated and less relevant features
- **Dimensionality Reduction**: Simplified model complexity while maintaining predictive power

### 2. Class Imbalance Handling

The dataset exhibited significant class imbalance:
- Class 0 (Not Approved): 33,681 samples
- Class 1 (Approved): 7,406 samples

**SMOTEENN Approach:**
- **SMOTE**: Synthetic Minority Over-sampling Technique to generate synthetic samples for minority class
- **ENN**: Edited Nearest Neighbors for cleaning overlapping samples
- **Result**: Balanced dataset with improved model generalization

### 3. Model Training & Selection

Four classification models were evaluated:

| Model | CV Accuracy | Key Parameters |
|-------|-------------|----------------|
| **XGBoost** | **85.20%** | n_estimators=100, max_depth=6, learning_rate=0.1 |
| Random Forest | 85.20% | n_estimators=100, max_depth=10 |
| SVM (Linear) | 84.80% | kernel='linear', C=1.0 |
| Logistic Regression | 84.60% | C=1.0, max_iter=1000 |

### 4. Hyperparameter Tuning

**Optimization Technique**: RandomizedSearchCV with 10 iterations

**XGBoost Parameter Space:**
```python
{
    'n_estimators': [50, 100, 200],
    'max_depth': [3, 6, 9],
    'learning_rate': [0.01, 0.1, 0.2],
    'subsample': [0.8, 1.0],
    'colsample_bytree': [0.8, 1.0]
}
```

### 5. Evaluation Metrics

| Metric | Description | Importance |
|--------|-------------|------------|
| Accuracy | Overall prediction correctness | Baseline performance |
| Precision | Positive Predictive Value | Minimizes false positives |
| Recall | Sensitivity / True Positive Rate | Minimizes false negatives |
| F1-Score | Harmonic mean of precision & recall | Balanced performance measure |
| Confusion Matrix | Visual performance breakdown | Comprehensive error analysis |

## Results & Performance

### Final Model Performance (XGBoost)

| Metric | Score |
|--------|-------|
| **Test Accuracy** | **82.50%** |
| Precision | 0.83 |
| Recall | 0.83 |
| F1-Score | 0.83 |

### Confusion Matrix
```
              Predicted
              Not Approved  Approved
Actual
Not Approved     25596        4070
Approved          3944        4798
```

### Feature Importance Analysis

Top predictive features:
1. `loan_percent_income` - Loan-to-income ratio
2. `loan_int_rate` - Interest rate
3. `person_income` - Annual income
4. `person_home_ownership_RENT` - Rental status
5. `previous_loan_defaults_on_file` - Default history

### Key Insights

1. **Feature Impact**: The loan-to-income ratio and interest rate were the strongest predictors of loan approval
2. **Model Selection**: XGBoost and Random Forest showed comparable performance, with XGBoost providing better prediction consistency
3. **Data Quality**: Proper outlier handling and imbalance correction improved model accuracy by approximately 5%
4. **Risk Factors**: Previous loan defaults and high loan-to-income ratios significantly decreased approval probability

## Usage Examples

### Running Complete Pipeline
```python
# The notebook automatically executes all steps when run sequentially
# Step 1: Data Loading & EDA
# Step 2: Preprocessing & Feature Engineering
# Step 3: Outlier Removal & Imbalance Handling
# Step 4: Model Training & Hyperparameter Tuning
# Step 5: Model Evaluation & Selection
```

### Making Predictions
```python
# Load the trained model
import joblib
model = joblib.load('xgboost_best_model.pkl')

# Preprocess new data (apply same transformations)
# new_data = preprocess(new_customer_data)

# Make predictions
predictions = model.predict(new_data_processed)
probabilities = model.predict_proba(new_data_processed)
```

### Cross-Validation Strategy
```python
# Stratified K-Fold ensures class distribution consistency
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_scores = cross_val_score(model, X_train, y_train, cv=skf, scoring='accuracy')
print(f"CV Accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")
```

## Dependencies

Create a `requirements.txt` file with:

```
pandas>=1.3.0
numpy>=1.21.0
scikit-learn>=1.0.0
xgboost>=1.5.0
imbalanced-learn>=0.9.0
matplotlib>=3.4.0
seaborn>=0.11.0
torch>=1.10.0
```


## Contact

- **Author**: Choub Botumraksa
- **Email**: botum.raksa@gmail.com
- **Project Link**: https://github.com/Botumraksa/Laon_Approval_ML

## Acknowledgments

- **Libraries**: scikit-learn, XGBoost, imbalanced-learn
- **Community**: Open-source community for ML tools and libraries
