from sklearn.linear_model import LinearRegression
import numpy as np

# Features
X = np.array([[1],[2],[3],[4],[5]])

# Labeled
y = np.array([40,70,100,130,160])

# initilize the model
model = LinearRegression()

# Training
model.fit(X,y)

m = model.coef_[0]
print(f"Slope : {m}")

c = model.intercept_
print(f"Constant: {c}")

x = 6
prediction = model.predict([[x]])
print(f"Predicted Result : {prediction[0]}")