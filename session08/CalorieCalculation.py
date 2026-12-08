import matplotlib.pyplot as plt
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error

data = {
    "duration": [
        10, 15, 20, 25, 30, 35, 40, 45, 50, 55,
        60, 65, 70, 75, 80, 85, 90, 95, 100, 105,
        110, 115, 120, 125, 130, 135, 140, 145, 150, 155
    ],

    "calories": [
        48, 78, 96, 125, 145, 175, 195, 225, 245, 278,
        295, 328, 345, 378, 395, 428, 445, 478, 495, 528,
        545, 578, 595, 628, 645, 678, 695, 728, 745, 778
    ]
}

df = pd.DataFrame(data)


X = df[["duration"]]


y = df["calories"]


X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


model = LinearRegression()
model.fit(X_train, y_train)


y_pred = model.predict(X_test)


r2 = r2_score(y_test, y_pred)
print("R2 Score:", r2 * 100)

mae = mean_absolute_error(y_test, y_pred)
print("Mean Absolute Error:", mae)


new_x = pd.DataFrame({"duration": [78]})
predicted_calories = model.predict(new_x)

print("Predicted Calories:", predicted_calories[0])


plt.figure(figsize=(10, 6))

plt.scatter(X, y, label="Actual data")
plt.plot(X, model.predict(X), color="red", label="Regression line")

plt.xlabel("Exercise Duration (Minutes)")
plt.ylabel("Calories Burned (Kcal)")
plt.title("Calories Burned Prediction")
plt.legend()
plt.grid(True)

plt.show()
