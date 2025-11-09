import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

# Generate synthetic data
np.random.seed(42)
n_samples = 100

data = {
    'PlayerID': range(1, n_samples + 1),
    'PPG': np.random.uniform(5, 25, n_samples),  # Points Per Game
    'RPG': np.random.uniform(2, 12, n_samples),  # Rebounds Per Game
    'APG': np.random.uniform(0, 8, n_samples),   # Assists Per Game
    'SPG': np.random.uniform(0, 3, n_samples),   # Steals Per Game
    'BPG': np.random.uniform(0, 5, n_samples),   # Blocks Per Game
    'UsageRate': np.random.uniform(15, 35, n_samples), # Usage Rate (%)
    'TrueShooting': np.random.uniform(45, 65, n_samples), # True Shooting (%)
    'DraftSuccess': np.random.choice([0, 1], n_samples, p=[0.6, 0.4]) # 0: Not Successful, 1: Successful
}

df = pd.DataFrame(data)

# Add some missing values
for col in ['PPG', 'RPG', 'APG']:
    missing_indices = np.random.choice(df.index, size=int(0.1 * len(df)), replace=False)
    df.loc[missing_indices, col] = np.nan

# Data preprocessing
X = df[['PPG', 'RPG', 'APG', 'SPG', 'BPG', 'UsageRate', 'TrueShooting']]
y = df['DraftSuccess']

# Handle missing values using imputation
imputer = SimpleImputer(strategy='mean')
X = imputer.fit_transform(X)

# Scale the features
scaler = StandardScaler()
X = scaler.fit_transform(X)

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Train a logistic regression model
model = LogisticRegression(random_state=42)
model.fit(X_train, y_train)

# Make predictions
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

# Evaluate the model
print(classification_report(y_test, y_pred))
print(f"AUC: {roc_auc_score(y_test, y_prob)}")

# Feature Importance (Logistic Regression)
feature_importance = pd.DataFrame({'Feature': ['PPG', 'RPG', 'APG', 'SPG', 'BPG', 'UsageRate', 'TrueShooting'], 'Importance': model.coef_[0]})
feature_importance = feature_importance.sort_values('Importance', ascending=False)

print("\nFeature Importance:")
print(feature_importance)

# Visualization (Example: Scatter plot of PPG vs RPG, colored by DraftSuccess)
plt.figure(figsize=(8, 6))
sns.scatterplot(x=df['PPG'], y=df['RPG'], hue=df['DraftSuccess'], palette='viridis')
plt.title('PPG vs RPG Colored by Draft Success')
plt.xlabel('Points Per Game (PPG)')
plt.ylabel('Rebounds Per Game (RPG)')
plt.show()