"""
Random Forest Model for Heart Attack Risk Prediction
=====================================================
This script builds a Random Forest classification model to predict the risk
of heart attack based on various medical and physiological features.
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                             f1_score, confusion_matrix, classification_report,
                             roc_curve, auc)
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

# Set style
sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (12, 6)

print("="*80)
print("RANDOM FOREST MODEL FOR HEART ATTACK RISK PREDICTION")
print("="*80)

# 1. Load and explore the dataset
print("\n1. Loading Dataset...")
dataset = pd.read_csv('ProjectHeartattackdata.csv')

print(f"Dataset shape: {dataset.shape}")
print(f"\nColumns: {list(dataset.columns)}")
print(f"\nFirst 5 rows:")
print(dataset.head())

print(f"\nDataset Info:")
dataset.info()

print(f"\nBasic Statistics:")
print(dataset.describe())

print(f"\nMissing values:")
print(dataset.isnull().sum())

# Check target distribution
print(f"\nTarget Variable Distribution:")
print(dataset['target'].value_counts())
print(f"\nTarget Balance:")
print(dataset['target'].value_counts(normalize=True))

# 2. Feature Understanding
print("\n2. Feature Descriptions:")
print("="*80)
feature_descriptions = {
    'age': 'Age of the patient (years)',
    'sex': 'Sex (1 = male; 0 = female)',
    'cp': 'Chest Pain type (0-3: 0=asymptomatic, 1=typical angina, 2=atypical angina, 3=non-anginal)',
    'trtbps': 'Resting blood pressure (mm Hg)',
    'chol': 'Cholesterol (mg/dl)',
    'fbs': 'Fasting blood sugar > 120 mg/dl (1 = true; 0 = false)',
    'restecg': 'Resting ECG results (0-2)',
    'thalachh': 'Maximum heart rate achieved',
    'exng': 'Exercise induced angina (1 = yes; 0 = no)',
    'ca': 'Number of major vessels (0-3)',
    'target': 'Heart attack risk (0 = less chance; 1 = more chance)'
}

for feature, description in feature_descriptions.items():
    if feature in dataset.columns:
        print(f"  • {feature}: {description}")

# 3. Data Preprocessing
print("\n3. Data Preprocessing...")

# Check for missing values
if dataset.isnull().sum().sum() > 0:
    print("Handling missing values...")
    dataset = dataset.dropna()
    print(f"Dataset shape after dropping missing values: {dataset.shape}")

# Identify categorical features that need encoding
categorical_features = ['sex', 'cp', 'fbs', 'restecg', 'exng', 'ca']
print(f"\nCategorical features identified: {categorical_features}")

# For Random Forest, we don't need to encode categorical variables
# as the algorithm can handle them naturally
# However, we'll keep them as is since they're already numeric

# Separate features and target
X = dataset.drop('target', axis=1)
y = dataset['target']

print(f"\nFeatures shape: {X.shape}")
print(f"Target shape: {y.shape}")
print(f"\nFeatures: {list(X.columns)}")

# 4. Split the data
print("\n4. Splitting Data...")
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, 
                                                      random_state=42, stratify=y)

print(f"Training set size: {X_train.shape[0]} samples")
print(f"Test set size: {X_test.shape[0]} samples")
print(f"\nTraining set target distribution:")
print(y_train.value_counts())
print(f"\nTest set target distribution:")
print(y_test.value_counts())

# 5. Build and train Random Forest model
print("\n5. Building and Training Random Forest Model...")
print("Model parameters:")
print("  - n_estimators: 100 (number of trees)")
print("  - random_state: 42 (for reproducibility)")
print("  - max_depth: None (trees grow until all leaves are pure)")
print("  - class_weight: balanced (to handle class imbalance if present)")

rf_model = RandomForestClassifier(n_estimators=100, random_state=42, 
                                  class_weight='balanced', n_jobs=-1)
rf_model.fit(X_train, y_train)

print("✅ Model training completed!")

# 6. Make predictions
print("\n6. Making Predictions...")
y_pred_train = rf_model.predict(X_train)
y_pred_test = rf_model.predict(X_test)
y_pred_proba_test = rf_model.predict_proba(X_test)[:, 1]

# 7. Evaluate the model
print("\n7. Model Evaluation")
print("="*80)

# Training metrics
train_accuracy = accuracy_score(y_train, y_pred_train)
train_precision = precision_score(y_train, y_pred_train)
train_recall = recall_score(y_train, y_pred_train)
train_f1 = f1_score(y_train, y_pred_train)

print("\nTraining Set Performance:")
print(f"  Accuracy:  {train_accuracy:.4f}")
print(f"  Precision: {train_precision:.4f}")
print(f"  Recall:    {train_recall:.4f}")
print(f"  F1 Score:  {train_f1:.4f}")

# Test metrics
test_accuracy = accuracy_score(y_test, y_pred_test)
test_precision = precision_score(y_test, y_pred_test)
test_recall = recall_score(y_test, y_pred_test)
test_f1 = f1_score(y_test, y_pred_test)

print("\nTest Set Performance:")
print(f"  Accuracy:  {test_accuracy:.4f}")
print(f"  Precision: {test_precision:.4f}")
print(f"  Recall:    {test_recall:.4f}")
print(f"  F1 Score:  {test_f1:.4f}")

print("\n" + "="*80)

# Detailed classification report
print("\nDetailed Classification Report (Test Set):")
print(classification_report(y_test, y_pred_test, 
                          target_names=['Low Risk (0)', 'High Risk (1)']))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred_test)
print("\nConfusion Matrix (Test Set):")
print(cm)
print(f"\nTrue Negatives:  {cm[0,0]} (Correctly predicted low risk)")
print(f"False Positives: {cm[0,1]} (Incorrectly predicted high risk)")
print(f"False Negatives: {cm[1,0]} (Incorrectly predicted low risk) ⚠️ CRITICAL")
print(f"True Positives:  {cm[1,1]} (Correctly predicted high risk)")

# 8. Medical Context - Which Metric is Most Important?
print("\n8. Medical Context Analysis")
print("="*80)
print("\n🏥 WHICH METRIC IS MOST IMPORTANT IN MEDICAL CONTEXT?")
print("\n📊 Metric Comparison:")
print(f"  • Accuracy:  {test_accuracy:.4f} - Overall correctness")
print(f"  • Precision: {test_precision:.4f} - Of predicted high-risk, how many are actually high-risk")
print(f"  • Recall:    {test_recall:.4f} - Of actual high-risk patients, how many we identified")
print(f"  • F1 Score:  {test_f1:.4f} - Balance between Precision and Recall")

print("\n🎯 ANSWER: RECALL is the most important metric in this medical context!")
print("\n📝 Explanation:")
print("  1. False Negatives are CRITICAL:")
print("     - Missing a high-risk patient (False Negative) could be fatal")
print("     - The patient won't receive necessary treatment/monitoring")
print("     - Cost: Potential loss of life")
print("\n  2. False Positives are Less Critical:")
print("     - Predicting high-risk when patient is low-risk (False Positive)")
print("     - Patient gets extra tests/monitoring (inconvenient but safe)")
print("     - Cost: Extra medical tests, patient anxiety")
print("\n  3. Medical Principle: 'Better Safe Than Sorry'")
print("     - In life-threatening conditions, we prefer to err on the side of caution")
print("     - High Recall ensures we catch most/all high-risk patients")
print("     - Even if it means some false alarms (lower Precision)")
print("\n  4. Current Model Performance:")
print(f"     - Recall of {test_recall:.4f} means we identify {test_recall*100:.1f}% of high-risk patients")
print(f"     - We miss {(1-test_recall)*100:.1f}% of high-risk patients (False Negatives: {cm[1,0]})")
print(f"     - This is {'ACCEPTABLE' if test_recall >= 0.85 else 'CONCERNING'} for medical screening")

print("\n" + "="*80)

# 9. Feature Importance Analysis
print("\n9. Feature Importance Analysis...")
feature_importance = pd.DataFrame({
    'feature': X.columns,
    'importance': rf_model.feature_importances_
}).sort_values('importance', ascending=False)

print("\nFeature Importance Ranking:")
for idx, row in feature_importance.iterrows():
    print(f"  {row['feature']:12s}: {row['importance']:.4f} - {feature_descriptions.get(row['feature'], '')}")

# Plot feature importance
plt.figure(figsize=(12, 6))
plt.barh(feature_importance['feature'], feature_importance['importance'], 
         color='steelblue', alpha=0.7, edgecolor='black')
plt.xlabel('Importance', fontsize=12)
plt.ylabel('Feature', fontsize=12)
plt.title('Feature Importances - Random Forest Model for Heart Attack Prediction', 
          fontsize=14, fontweight='bold')
plt.gca().invert_yaxis()
plt.tight_layout()
plt.savefig('heart_attack_feature_importance.png', dpi=300, bbox_inches='tight')
print("\n✅ Feature importance plot saved")

# 10. Visualizations
print("\n10. Creating Visualizations...")

fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# Plot 1: Confusion Matrix Heatmap
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0, 0],
            xticklabels=['Low Risk', 'High Risk'],
            yticklabels=['Low Risk', 'High Risk'])
axes[0, 0].set_xlabel('Predicted', fontsize=11)
axes[0, 0].set_ylabel('Actual', fontsize=11)
axes[0, 0].set_title('Confusion Matrix', fontsize=12, fontweight='bold')

# Plot 2: Metrics Comparison
metrics_names = ['Accuracy', 'Precision', 'Recall', 'F1 Score']
train_metrics = [train_accuracy, train_precision, train_recall, train_f1]
test_metrics = [test_accuracy, test_precision, test_recall, test_f1]

x_pos = np.arange(len(metrics_names))
width = 0.35

axes[0, 1].bar(x_pos - width/2, train_metrics, width, label='Training', alpha=0.7)
axes[0, 1].bar(x_pos + width/2, test_metrics, width, label='Test', alpha=0.7)
axes[0, 1].set_xlabel('Metrics', fontsize=11)
axes[0, 1].set_ylabel('Score', fontsize=11)
axes[0, 1].set_title('Model Performance Metrics', fontsize=12, fontweight='bold')
axes[0, 1].set_xticks(x_pos)
axes[0, 1].set_xticklabels(metrics_names, fontsize=9)
axes[0, 1].set_ylim([0, 1.1])
axes[0, 1].legend()
axes[0, 1].grid(True, alpha=0.3, axis='y')

# Highlight Recall as most important
axes[0, 1].axhline(y=test_recall, color='red', linestyle='--', linewidth=2, 
                   alpha=0.5, label=f'Recall: {test_recall:.3f}')

# Plot 3: ROC Curve
fpr, tpr, thresholds = roc_curve(y_test, y_pred_proba_test)
roc_auc = auc(fpr, tpr)

axes[1, 0].plot(fpr, tpr, color='darkorange', lw=2, 
                label=f'ROC curve (AUC = {roc_auc:.3f})')
axes[1, 0].plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random Classifier')
axes[1, 0].set_xlim([0.0, 1.0])
axes[1, 0].set_ylim([0.0, 1.05])
axes[1, 0].set_xlabel('False Positive Rate', fontsize=11)
axes[1, 0].set_ylabel('True Positive Rate (Recall)', fontsize=11)
axes[1, 0].set_title('ROC Curve', fontsize=12, fontweight='bold')
axes[1, 0].legend(loc="lower right")
axes[1, 0].grid(True, alpha=0.3)

# Plot 4: Prediction Probability Distribution
axes[1, 1].hist(y_pred_proba_test[y_test == 0], bins=30, alpha=0.5, 
                label='Low Risk (Actual)', color='blue', edgecolor='black')
axes[1, 1].hist(y_pred_proba_test[y_test == 1], bins=30, alpha=0.5, 
                label='High Risk (Actual)', color='red', edgecolor='black')
axes[1, 1].axvline(x=0.5, color='green', linestyle='--', linewidth=2, 
                   label='Decision Threshold (0.5)')
axes[1, 1].set_xlabel('Predicted Probability of High Risk', fontsize=11)
axes[1, 1].set_ylabel('Frequency', fontsize=11)
axes[1, 1].set_title('Prediction Probability Distribution', fontsize=12, fontweight='bold')
axes[1, 1].legend()
axes[1, 1].grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig('heart_attack_model_evaluation.png', dpi=300, bbox_inches='tight')
print("✅ Model evaluation plots saved")

# 11. Make prediction for a new patient
print("\n11. Prediction for a New Patient")
print("="*80)

# Create a realistic patient example
new_patient = pd.DataFrame({
    'age': [55],
    'sex': [1],  # Male
    'cp': [2],  # Atypical angina
    'trtbps': [140],  # Elevated blood pressure
    'chol': [240],  # High cholesterol
    'fbs': [1],  # Fasting blood sugar > 120
    'restecg': [1],  # ST-T wave abnormality
    'thalachh': [150],  # Maximum heart rate
    'exng': [1],  # Exercise induced angina
    'ca': [2]  # 2 major vessels
})

print("\n👤 New Patient Profile:")
print(f"  • Age: {new_patient['age'].values[0]} years")
print(f"  • Sex: {'Male' if new_patient['sex'].values[0] == 1 else 'Female'}")
print(f"  • Chest Pain Type: {new_patient['cp'].values[0]} (Atypical angina)")
print(f"  • Resting Blood Pressure: {new_patient['trtbps'].values[0]} mm Hg")
print(f"  • Cholesterol: {new_patient['chol'].values[0]} mg/dl")
print(f"  • Fasting Blood Sugar > 120: {'Yes' if new_patient['fbs'].values[0] == 1 else 'No'}")
print(f"  • Resting ECG: {new_patient['restecg'].values[0]} (ST-T wave abnormality)")
print(f"  • Max Heart Rate: {new_patient['thalachh'].values[0]} bpm")
print(f"  • Exercise Induced Angina: {'Yes' if new_patient['exng'].values[0] == 1 else 'No'}")
print(f"  • Number of Major Vessels: {new_patient['ca'].values[0]}")

predicted_class = rf_model.predict(new_patient)[0]
predicted_proba = rf_model.predict_proba(new_patient)[0]

print(f"\n🏥 PREDICTION RESULTS:")
print(f"  • Predicted Class: {predicted_class} ({'HIGH RISK' if predicted_class == 1 else 'LOW RISK'})")
print(f"  • Probability of Low Risk:  {predicted_proba[0]:.2%}")
print(f"  • Probability of High Risk: {predicted_proba[1]:.2%}")

print(f"\n📋 CLINICAL INTERPRETATION:")
if predicted_class == 1:
    print(f"  ⚠️  HIGH RISK OF HEART ATTACK")
    print(f"  • Risk probability: {predicted_proba[1]:.1%}")
    print(f"  • Recommendation: IMMEDIATE medical attention required")
    print(f"  • Actions:")
    print(f"    - Schedule comprehensive cardiac evaluation")
    print(f"    - Consider stress test and cardiac catheterization")
    print(f"    - Initiate preventive medication (statins, blood pressure control)")
    print(f"    - Lifestyle modifications (diet, exercise, stress management)")
    print(f"    - Close monitoring and follow-up")
else:
    print(f"  ✅ LOW RISK OF HEART ATTACK")
    print(f"  • Risk probability: {predicted_proba[1]:.1%}")
    print(f"  • Recommendation: Continue regular check-ups")
    print(f"  • Actions:")
    print(f"    - Maintain healthy lifestyle")
    print(f"    - Annual cardiac screening")
    print(f"    - Monitor risk factors")

print(f"\n⚕️  IMPORTANT NOTE:")
print(f"  This prediction is a screening tool and should NOT replace")
print(f"  professional medical diagnosis. Always consult with a cardiologist")
print(f"  for comprehensive evaluation and treatment decisions.")

# 12. Summary
print("\n" + "="*80)
print("SUMMARY")
print("="*80)
print(f"\n✅ Random Forest model successfully trained with {rf_model.n_estimators} trees")
print(f"✅ Model Performance on Test Set:")
print(f"   • Accuracy:  {test_accuracy:.4f}")
print(f"   • Precision: {test_precision:.4f}")
print(f"   • Recall:    {test_recall:.4f} ⭐ (Most Important for Medical Screening)")
print(f"   • F1 Score:  {test_f1:.4f}")
print(f"   • ROC AUC:   {roc_auc:.4f}")
print(f"\n✅ Most important features: {', '.join(feature_importance['feature'].head(3).tolist())}")
print(f"\n✅ Medical Insight:")
print(f"   RECALL is the most critical metric because missing a high-risk patient")
print(f"   (False Negative) could be fatal. In medical screening, we prioritize")
print(f"   sensitivity over specificity - better to have false alarms than miss")
print(f"   a patient who needs urgent care.")
print("\n" + "="*80)
