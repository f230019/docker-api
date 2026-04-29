import pandas as pd
import os

input_path = "data/processed/clean.csv"
X_path = "features/X.csv"
y_path = "features/y.csv"
os.makedirs(os.path.dirname(X_path), exist_ok=True)

df = pd.read_csv(input_path)

df['FamilySize'] = df['SibSp'] + df['Parch'] + 1
df['IsAlone'] = (df['FamilySize'] == 1).astype(int)

df['Title'] = df['Name'].str.extract(' ([A-Za-z]+)\.', expand=False)
# Simplify titles
df['Title'] = df['Title'].replace(['Mlle','Ms'], 'Miss')
df['Title'] = df['Title'].replace(['Mme'], 'Mrs')
df['Title'] = df['Title'].replace(['Lady','Countess','Capt','Col','Don','Dr','Major','Rev','Sir','Jonkheer','Dona'], 'Rare')

# Encode Title as numeric
df['Title'] = df['Title'].map({'Mr':0, 'Miss':1, 'Mrs':2, 'Master':3, 'Rare':4})

# Drop unnecessary columns
df = df.drop(columns=['PassengerId','Name','Ticket'])
# Separate features and target
X = df.drop(columns=['Survived'])
y = df['Survived']
# Save to CSV
X.to_csv(X_path, index=False)
y.to_csv(y_path, index=False)

print(f"Feature engineering complete. Features saved to {X_path} and target saved to {y_path}")
