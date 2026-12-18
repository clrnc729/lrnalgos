[Regression Modeling & Feature Engineering Comparison]

A Python machine learning project exploring iterative model improvement—progressing from baseline regularized linear regression to advanced feature engineering and gradient boosting to maximize \(R^{2}\) performance.

Project Structure

├── util/
│   └── lib_utils.py                                              # Helper functions for data loading and evaluation
├── test.ipynb                                                    # Baseline Ridge Regression with alpha tuning
├── test_with_pipelines_col_transform.ipynb                       # Advanced preprocessing pipeline + Ridge Regression
├── test_with_xgboost.ipynb                                       # Gradient Boosting with XGBoost
└── README.md


Notebook Breakdown


1. test.ipynb — Baseline Ridge Regression

• Focus: Establishes a performance benchmark using regularized linear regression (Ridge).
• Methodology: Applies minimal feature engineering and evaluates model sensitivity across varying regularization strengths (alpha).
• Output: Reports baseline \(R^{2}\) scores to serve as a comparison point for subsequent iterations.

2. test_with_pipelines_col_transform.ipynb — Feature Engineering & Preprocessing Pipeline

• Focus: Enhances linear model performance through structured data transformations using Scikit-Learn's ColumnTransformer.
• Methodology:
	• Skewness Correction: Applies np.log1p to skewed numerical features to normalize distributions.
	• Feature Scaling: Standardizes appropriate numerical columns via StandardScaler.
	• Non-Linearity: Generates interaction and higher-order terms on applicable columns using PolynomialFeatures.
• Output: Demonstrates improved \(R^{2}\) performance over a.ipynb while still utilizing a Ridge linear model.

3. test_with_xgboost.ipynb — Gradient Boosting with XGBoost

• Focus: Transitions from linear models to tree-based ensemble learning to capture complex, non-linear relationships.
• Methodology: Trains an XGBoost regressor on the dataset.
• Output: Showcases substantial \(R^{2}\) score improvements compared to both linear baselines (a.ipynb and b.ipynb).

Getting Started


Prerequisites

Dataset

This project uses the California Housing Prices dataset from Kaggle. To keep the repository lightweight, the raw CSV file is not included here.
To run the notebooks locally:
1. Download the dataset from Kaggle: California Housing Prices
2. Extract housing.csv and place it in your project's root directory.

Ensure you have Python 3.8+ installed along with the following core libraries:
• numpy
• pandas
• scikit-learn
• xgboost
• jupyter

Installation & Usage

1. Clone the repository:bash
git clone [your-repository-url]
cd [your-project-folder]
Use code with caution.
2. Install dependencies:bash
pip install numpy pandas scikit-learn xgboost jupyter
Use code with caution.
3. Open the notebooks in VS Code or launch Jupyter Notebook (jupyter notebook) and run test.ipynb through test_with_xgboost.ipynb sequentially.

Key Results Summary


Notebook	Model	Key Feature Engineering	\(R^{2}\) Score
test.ipynb
	Ridge Regression	Minimal / Baseline	[65.9%]
test_with_pipelines_col_transform.ipynb
	Ridge Regression	log1p, StandardScaler, PolynomialFeatures	[70.7%]
test_with_xgboost.ipynb
	XGBoost Regressor	Tree-based / Gradient Boosting	[82.5%]
