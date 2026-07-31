import matplotlib.pyplot as plt
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# 1. Load Data
cols = [
    "Pregnancies",
    "Glucose",
    "BP",
    "Skin",
    "Insulin",
    "BMI",
    "DPF",
    "Age",
    "Outcome",
]
df = pd.read_csv("diabetes.csv", names=cols, header=0 if "Outcome" in pd.read_csv("diabetes.csv", nrows=1).columns else None)
X, y = df.drop("Outcome", axis=1), df["Outcome"]

X_tr, X_te, y_tr, y_te = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 2. Without Scaling
m1 = LogisticRegression(max_iter=1000).fit(X_tr, y_tr)
p1 = m1.predict(X_te)
acc1, f1_1 = accuracy_score(y_te, p1), f1_score(y_te, p1)

# 3. With Scaling
scaler = StandardScaler()
X_tr_s = scaler.fit_transform(X_tr)
X_te_s = scaler.transform(X_te)

m2 = LogisticRegression(max_iter=1000).fit(X_tr_s, y_tr)
p2 = m2.predict(X_te_s)
acc2, f1_2 = accuracy_score(y_te, p2), f1_score(y_te, p2)

# 4. Print Results
print("Unscaled -> Acc:", acc1, "F1:", f1_1)
print("Scaled   -> Acc:", acc2, "F1:", f1_2)

# 5. Graph
plt.bar(
    ["Unscaled Acc", "Scaled Acc", "Unscaled F1", "Scaled F1"],
    [acc1, acc2, f1_1, f1_2],
    color=["blue", "green", "blue", "green"],
)
plt.ylabel("Score")
plt.title("Model Comparison")
plt.show()