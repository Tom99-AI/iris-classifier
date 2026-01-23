# =====================================================
# Iris Classifier Project (Decision Tree + basic comparison)
# =====================================================
#
# This script runs an end-to-end ML workflow on the Iris dataset:
# 1) Load data
# 2) Split into train/test
# 3) Train a Decision Tree model
# 4) Evaluate it (accuracy + confusion matrix + report)
# 5) Save the trained model and plots into outputs/
#
# I added plenty of comments so I can explain each part clearly.

# -------------------------
# Imports (grouped neatly)
# -------------------------

from pathlib import Path

import joblib
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    classification_report,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier, plot_tree

# =====================================================
# STEP 0: SET UP OUTPUT FOLDER (so files save correctly)
# =====================================================
#
# When I run Python, it saves files relative to the "working directory".
# To make saving reliable, I set the outputs folder based on the location
# of THIS file (train.py), then go up to the project root.
#
# __file__ is the path to src/train.py
# .parent is src/
# .parent.parent is the project folder (iris-classifier)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
outputs_dir = PROJECT_ROOT / "outputs"

# This creates outputs/ if it doesn't exist (and does nothing if it already exists).
outputs_dir.mkdir(exist_ok=True)

# =====================================================
# STEP 1: LOADING AND UNDERSTANDING THE IRIS DATASET
# =====================================================
#
# scikit-learn includes the Iris dataset already.
# load_iris() returns a "Bunch" object (basically a dictionary-like object)
# containing:
# - data: feature measurements (X)
# - target: labels (y)
# - feature_names: names of the columns
# - target_names: class names (setosa/versicolor/virginica)

iris = load_iris()

# X = input features (measurements)
# shape (150, 4) means: 150 flowers, 4 measurements each
X = iris.data

# y = output labels (0, 1, 2)
# shape (150,) means: one label per flower
y = iris.target

# Quick inspection prints
print("Feature names (columns in X):")
print(iris.feature_names)

print("\nTarget names (what 0 / 1 / 2 mean):")
print(iris.target_names)

print("\nFirst 5 rows of X (flower measurements):")
print(X[:5])

print("\nFirst 5 values of y (species labels):")
print(y[:5])

# =====================================================
# STEP 2: SPLITTING DATA INTO TRAINING AND TEST SETS
# =====================================================
#
# I split the data so I can train on one part and test on unseen data.
# test_size=0.2 means 20% goes to the test set, 80% to training.
# random_state=42 makes the split reproducible (same split each run).

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nShapes after splitting the data:")
print("X_train shape:", X_train.shape)  # expected (120, 4)
print("X_test shape:", X_test.shape)    # expected (30, 4)
print("y_train shape:", y_train.shape)  # expected (120,)
print("y_test shape:", y_test.shape)    # expected (30,)

# =====================================================
# STEP 3: CHOOSING AND TRAINING A MODEL (Decision Tree)
# =====================================================
#
# A Decision Tree learns simple "if/then" rules, like:
# "If petal length < something, then class is setosa"
#
# random_state=42 makes the tree reproducible.

model = DecisionTreeClassifier(random_state=42)

# fit() is where training happens:
# the model looks at X_train and y_train and learns patterns.
model.fit(X_train, y_train)

# Save the trained model to disk
# This file can be loaded later without retraining.
joblib.dump(model, outputs_dir / "model.joblib")

print("\nSaved trained model to:", outputs_dir / "model.joblib")

# =====================================================
# STEP 4: MAKING PREDICTIONS
# =====================================================
#
# predict() uses the trained model to guess the class for new/unseen data (X_test).

y_pred = model.predict(X_test)

print("\nModel predictions (first 5):")
print(y_pred[:5])

print("True labels (first 5):")
print(y_test[:5])

# =====================================================
# STEP 5: EVALUATING THE MODEL
# =====================================================
#
# Accuracy = (number correct) / (total predictions)
# Confusion matrix = shows which classes are being confused with which.

accuracy = accuracy_score(y_test, y_pred)
print("\nAccuracy:", accuracy)

cm = confusion_matrix(y_test, y_pred)
print("\nConfusion Matrix:")
print(cm)

report = classification_report(y_test, y_pred, target_names=iris.target_names)
print("\nClassification Report:")
print(report)

# =====================================================
# STEP 6: SAVE CONFUSION MATRIX AS A PNG
# =====================================================
#
# I save the confusion matrix as an image so the results are visible in GitHub.

ConfusionMatrixDisplay.from_predictions(
    y_test,
    y_pred,
    display_labels=iris.target_names
)
plt.title("Confusion Matrix - Iris Classifier")
plt.savefig(outputs_dir / "confusion_matrix.png")
plt.close()

print("\nSaved confusion matrix to:", outputs_dir / "confusion_matrix.png")

# =====================================================
# STEP 7: INTERPRETING + SAVING THE DECISION TREE PLOT
# =====================================================
#
# feature_importances_ shows which measurements the tree used most.
# This is one way to interpret a Decision Tree.

print("\nFeature importances (same order as feature_names):")
print(model.feature_importances_)

# Plotting the actual tree makes the model visually interpretable.
plt.figure(figsize=(16, 10))
plot_tree(
    model,
    feature_names=iris.feature_names,
    class_names=iris.target_names,
    filled=True
)

plt.title("Decision Tree - Iris Classifier")
plt.savefig(outputs_dir / "decision_tree.png")
plt.close()

print("\nSaved decision tree plot to:", outputs_dir / "decision_tree.png")

# =====================================================
# STEP 8 (OPTIONAL): TRYING A DIFFERENT MODEL (k-NN)
# =====================================================
#
# k-NN predicts a class based on the nearest training examples.
# n_neighbors=5 means it looks at the 5 closest points.

knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train, y_train)

knn_pred = knn.predict(X_test)
knn_accuracy = accuracy_score(y_test, knn_pred)

print("\nk-NN accuracy:", knn_accuracy)

