# Predictive Modeling Using Machine Learning

## Project Overview

This project focuses on predicting student academic performance using supervised machine learning techniques. It uses student study hours, attendance, and previous marks to predict whether a student is likely to Pass or Fail.

## Objectives

- Build a predictive machine learning model.
- Understand supervised learning.
- Train and test a machine learning algorithm.
- Evaluate model performance.
- Visualize prediction results.

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib

## Dataset Description

The dataset contains the following features:

| Feature | Description |
|---|---|
| study_hours | Hours spent studying |
| attendance | Student attendance percentage |
| previous_marks | Previous examination marks |
| result | Pass or Fail |

## Machine Learning Algorithm

**Random Forest Classifier**

Random Forest is a supervised machine learning algorithm that combines multiple decision trees to make predictions.

## Project Workflow

1. Dataset collection
2. Data loading
3. Data preprocessing
4. Missing value handling
5. Duplicate removal
6. Training and testing data splitting
7. Random Forest model training
8. Student performance prediction
9. Model evaluation
10. Data visualization

## Model Evaluation

The model is evaluated using:

- Accuracy Score
- Precision
- Recall
- F1 Score
- Confusion Matrix
- ROC Curve
- AUC Score

## Project Structure

```text
Predictive_Modeling_Project/
│
├── dataset/
│   └── student_data.csv
│
├── results/
│   ├── confusion_matrix.png
│   ├── roc_curve.png
│   ├── feature_importance.png
│   ├── prediction_result.csv
│   └── student_model.pkl
│
├── model.py
├── requirements.txt
└── README.md
```

## Installation

Install the required libraries:

```bash
pip install -r requirements.txt
```

## How to Run

1. Clone the repository:

```bash
git clone https://github.com/Vaishnavichennaboina/Predictive_Modeling_Project.git
```

2. Open the project folder.

3. Run the Python program:

```bash
python model.py
```

4. View the generated results inside the results folder.

## Expected Outcome

A trained machine learning model that predicts student academic performance as Pass or Fail based on the provided input features.

## Learning Outcomes

- Understanding supervised machine learning.
- Learning Random Forest classification.
- Performing data preprocessing.
- Evaluating machine learning models.
- Creating performance visualizations.

## Author

**Vaishnavi**

## Disclaimer

This project uses a small sample dataset for educational and demonstration purposes. Predictions are not intended for actual academic decisions.