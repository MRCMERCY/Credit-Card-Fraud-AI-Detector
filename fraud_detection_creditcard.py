# fraud_detection_creditcard.py
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix, RocCurveDisplay
from imblearn.over_sampling import SMOTE

# 1. Load dataset
df = pd.read_csv("creditcard.csv")
print("Data loaded:", df.shape)
print(df.head())

# 2. Basic info
print("\nMissing values per column:\n", df.isnull().sum())
print("\nFraudulent transactions (%):", round(df['Class'].mean()*100, 4))

# 3. Features and target
X = df.drop(columns=['Class'])
y = df['Class']

# 4. Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 5. Split data
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, stratify=y, random_state=42
)

print(f"Train size: {len(X_train)}, Test size: {len(X_test)}")

# 6. Handle imbalance using SMOTE
smote = SMOTE(random_state=42)
X_train_res, y_train_res = smote.fit_resample(X_train, y_train)
print("After SMOTE:", np.bincount(y_train_res))

# 7. Train model
model = RandomForestClassifier(
    n_estimators=150,
    max_depth=10,
    random_state=42,
    n_jobs=-1
)
model.fit(X_train_res, y_train_res)

# 8. Predict
y_pred = model.predict(X_test)
y_pred_proba = model.predict_proba(X_test)[:, 1]

# 9. Evaluate
roc_auc = roc_auc_score(y_test, y_pred_proba)
print("\nROC-AUC Score:", round(roc_auc, 4))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# 10. Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

# 11. ROC Curve
RocCurveDisplay.from_predictions(y_test, y_pred_proba)
plt.title(f"ROC Curve (AUC = {roc_auc:.4f})")
plt.show()

# 12. Ethical AI discussion
print("""
=== Ethical AI Considerations ===
1. Privacy: No personal data is used — dataset is anonymized.
2. Fairness: The model is balanced using SMOTE to prevent bias toward 'non-fraud' class.
3. Explainability: Feature importance can help auditors understand why a transaction is flagged.
4. Accountability: Human oversight should confirm fraud predictions before action.
""")

# 13. Optional feature importance
feat_importance = pd.Series(model.feature_importances_, index=df.drop(columns=['Class']).columns)
feat_importance.nlargest(10).plot(kind='barh')
plt.title("Top 10 Important Features")
plt.show()
