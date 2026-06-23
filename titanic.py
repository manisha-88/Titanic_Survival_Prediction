# TITANIC SURVIVAL PREDICTION

# Import libraries
import pandas as pd
import numpy as np

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report


# Load dataset
df = pd.read_csv("train.csv")

print("First 5 rows:")
print(df.head())

print("\nDataset Information:")
print(df.info())


# Check missing values
print("\nMissing Values:")
print(df.isnull().sum())


# Data Cleaning

# Remove unwanted columns
df = df.drop(['PassengerId', 'Name', 'Ticket', 'Cabin'], axis=1)

# Fill missing Age values
df['Age'] = df['Age'].fillna(df['Age'].mean())

# Fill missing Embarked values
df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])


# Convert categorical data into numbers
encoder = LabelEncoder()

df['Sex'] = encoder.fit_transform(df['Sex'])
df['Embarked'] = encoder.fit_transform(df['Embarked'])


# Split input and output
X = df.drop('Survived', axis=1)
y = df['Survived']


# Train and Test data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


# Create model
model = RandomForestClassifier(random_state=42)

# Train model
model.fit(X_train, y_train)


# Prediction
prediction = model.predict(X_test)


# Accuracy
accuracy = accuracy_score(y_test, prediction)

print("\nMODEL ACCURACY:")
print(accuracy)

print("\nClassification Report:")
print(classification_report(y_test, prediction))


# Visualization 1
sns.countplot(x='Survived', data=df)
plt.title("Titanic Survival Count")
plt.show()


# Visualization 2
sns.countplot(
    x='Sex',
    hue='Survived',
    data=df
)

plt.title("Gender vs Survival")
plt.show()