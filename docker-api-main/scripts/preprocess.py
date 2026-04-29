import pandas as pd
import os

input_path = "data/raw/titanic.csv"
output_path = "data/processed/clean.csv"

# Ensure output directory exists
os.makedirs(os.path.dirname(output_path), exist_ok=True)

df = pd.read_csv(input_path)

df = df.drop(columns=['Cabin'])
df['Age'].fillna(df['Age'].median(), inplace=True)
df['Embarked'].fillna(df['Embarked'].mode()[0], inplace=True)
df['Sex'] = df['Sex'].map({'male': 0, 'female': 1})
df['Embarked'] = df['Embarked'].map({'S': 0, 'C': 1, 'Q': 2})
df.to_csv(output_path, index=False)

print(f"Preprocessing complete. Cleaned data saved to {output_path}")
