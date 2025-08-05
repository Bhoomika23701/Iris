import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
import pickle

# Load the dataset
df = pd.read_csv('Iris.csv')
df.drop('Id', axis=1, inplace=True)  # Drop the ID column

# Encode species labels into numbers
le = LabelEncoder()
df['Species'] = le.fit_transform(df['Species'])

# Features and target
X = df.drop('Species', axis=1)
y = df['Species']

# Train-test split (optional since we're just saving the model)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
print("Training label distribution:")
print(y_train.value_counts())

# Train a Decision Tree Classifier
model = DecisionTreeClassifier(random_state=42)
model.fit(X_train, y_train)

# Save both the model and label encoder to a file using pickle
with open('model.pkl', 'wb') as f:
    pickle.dump((model, le), f)

print("✅ Model trained and saved as model.pkl")
