import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.preprocessing import StandardScaler  

# Load and initialize data
X, y = load_iris(return_X_y=True)
y = (y == 1).astype(int)

# 1. Divide the dataset into training (80%) and test (20%)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# 2. Build k-Nearest Neighbour (k=3)
knn = KNeighborsClassifier(n_neighbors=3)
knn.fit(X_train, y_train)
y_pred_knn = knn.predict(X_test)

# 3. Build Logistic Regression
lr = LogisticRegression(max_iter=1000)  # 加 max_iter
lr.fit(X_train, y_train)
y_pred_lr = lr.predict(X_test)

# 4. Evaluation function
def evaluate_model(name, y_true, y_pred):
    print(f"--- {name} Performance ---")
    print(f"Accuracy:  {accuracy_score(y_true, y_pred):.4f}")
    print(f"Precision: {precision_score(y_true, y_pred):.4f}")
    print(f"Recall:    {recall_score(y_true, y_pred):.4f}")
    print(f"F1 Score:  {f1_score(y_true, y_pred):.4f}\n")

evaluate_model("KNN (k=3)", y_test, y_pred_knn)
evaluate_model("Logistic Regression", y_test, y_pred_lr)

# 5. (Optional) Cross-validation for best k
k_values = range(1, 21)
k_scores = []

for k in k_values:
    knn_cv = KNeighborsClassifier(n_neighbors=k)
    scores = cross_val_score(knn_cv, X_train, y_train, cv=5, scoring='accuracy')
    k_scores.append(scores.mean())

best_k = k_values[np.argmax(k_scores)]
print(f"Best value for k using cross-validation: {best_k}")
