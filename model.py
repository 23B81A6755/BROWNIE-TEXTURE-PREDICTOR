import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
import joblib

data = pd.read_csv("data/brownie_dataset.csv")

X = data.drop("texture", axis=1)
y = data["texture"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

model = DecisionTreeClassifier()
model.fit(X_train, y_train)

joblib.dump(model, "model.pkl")
print("Model trained and saved as model.pkl")
