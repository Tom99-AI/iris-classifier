# Iris Classifier (Decision Tree)

## Overview
This project is an end-to-end machine learning example built as part of the AI Fundamentals / Digital Marketing Mastery module.  
It trains and evaluates a Decision Tree classifier on the classic Iris dataset using scikit-learn.

The project demonstrates:
- Loading and exploring a dataset
- Splitting data into training and test sets
- Training a machine learning model
- Evaluating model performance
- Saving trained models and visual outputs for reproducibility

## Project Structure
iris-classifier/
├── notebooks/
│ └── iris_model.ipynb
├── src/
│ └── train.py
├── outputs/
│ ├── model.joblib
│ ├── confusion_matrix.png
│ └── decision_tree.png
├── tests/
├── requirements.txt
└── README.md

bash
Copy code

## Quick Start
```bash
git clone https://github.com/<YOUR_USERNAME>/iris-classifier.git
cd iris-classifier
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
python src/train.py --test-size 0.2 --random-state 42
Results Summary
The Decision Tree classifier achieves high accuracy on the Iris dataset.
The confusion matrix and decision tree visualization show that the model cleanly separates the three iris species, with most predictions lying on the diagonal of the confusion matrix.

The trained model and visual outputs are saved to the outputs/ directory.