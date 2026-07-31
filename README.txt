[6:48 PM, 7/31/2026] Nandhana!.: # Diabetes Prediction using Logistic Regression

This project evaluates the performance of a Logistic Regression model on the Pima Indians Diabetes Dataset. It demonstrates the impact of feature scaling on machine learning model metrics by comparing performance with and without StandardScaler.

## Project Overview

The workflow covers:
1. *Automated Data Fetching*: Automatically downloads diabetes.csv from a remote repository if it is not present locally.
2. *Data Preparation*: Splits the data into training (80%) and testing (20%) sets.
3. *Model Evaluation (Unscaled)*: Trains a standard Logistic Regression model on raw feature values.
4. *Model Evaluation (Scaled)*: Standardizes features using StandardScaler prior to training.
5. *Visualization*: Generates a comparat…
[6:50 PM, 7/31/2026] Nandhana!.: # Diabetes Prediction using Logistic Regression

An academic machine learning project evaluating the impact of Feature Scaling (StandardScaler) on Logistic Regression using the Pima Indians Diabetes Dataset.

---

## 📁 Project Structure

54_Nandhana_Exp06/
├── exp6.py          # Main Python script for training, evaluation & plotting
├── diabetes.csv     # Pima Indians Diabetes dataset
├── exp 6 op 1.png   # Output plot / performance graph 1
└── exp 6 op 2.png   # Output plot / performance graph 2

---

## ⚙️ Requirements & Dependencies

Ensure you have Python 3.8+ installed. The required packages are:
- pandas
- numpy
- scikit-learn
- matplotlib
- seaborn

To install all dependencies via pip:
pip install pandas numpy scikit-learn matplotlib seaborn

---

## 🚀 How to Run

1. Open your terminal in the project directory.
2. Execute the script:

Using Standard Python:
python exp6.py

Using uv:
uv run --with numpy --with pandas --with scikit-learn --with matplotlib --with seaborn exp6.py

---

## 📊 Results Overview

The experiment outputs performance comparison metrics across two setups:

- Accuracy: Without Scaling ~74.67% | With Scaling ~75.32%
- Precision: Without Scaling ~63.79% | With Scaling ~64.91%
- Recall: Without Scaling 67.27% | With Scaling 67.27%
- F1 Score: Without Scaling ~0.6548 | With Scaling ~0.6607

Feature scaling consistently yields slight improvements across key metrics like Accuracy, Precision, and F1 Score.