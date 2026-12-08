
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn import tree
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score,confusion_matrix, ConfusionMatrixDisplay, classification_report

data = {
    "total_orders": [
        39, 29, 15, 8, 21, 39, 19, 23, 11, 11,
        24, 36, 40, 24, 3, 22, 2, 24, 30, 38,
        2, 21, 33, 12, 22, 25, 27, 28, 16, 15,
        3, 37, 7, 21, 9, 39, 18, 4, 25, 14,
        9, 26, 2, 20, 28, 7, 8, 35, 14, 17,
        36, 40, 4, 2, 6, 4, 29, 18, 26, 34,
        10, 36, 14, 31, 15, 8, 14, 23, 40, 21,
        16, 18, 24, 26, 25, 29, 15, 1, 25, 7,
        9, 24, 1, 8, 24, 11, 17, 8, 35, 35,
        33, 5, 39, 28, 7, 9, 8, 12, 34, 33
    ],

    "total_spending": [
        48, 23, 24, 37, 35, 44, 40, 22, 27, 35,
        1, 35, 37, 47, 14, 3, 1, 5, 26, 14,
        39, 27, 9, 15, 15, 26, 42, 13, 32, 39,
        49, 32, 4, 30, 37, 23, 39, 45, 15, 43,
        29, 36, 13, 32, 7, 22, 28, 2, 42, 45,
        6, 28, 28, 44, 44, 20, 30, 11, 28, 25,
        39, 33, 1, 27, 13, 41, 3, 39, 6, 8,
        27, 9, 37, 33, 42, 44, 24, 15, 32, 32,
        24, 41, 49, 49, 12, 39, 2, 3, 49, 37,
        49, 17, 49, 2, 2, 28, 23, 37, 32, 33
    ],

    "days_since_last_order": [
        129, 147, 126, 130, 53, 172, 160, 160, 68, 123,
        145, 38, 24, 69, 116, 98, 139, 144, 97, 124,
        70, 93, 3, 148, 164, 147, 90, 147, 148, 96,
        52, 161, 168, 128, 39, 82, 104, 129, 11, 178,
        151, 159, 42, 99, 7, 144, 90, 112, 60, 113,
        2, 129, 48, 140, 37, 160, 9, 99, 147, 48,
        131, 148, 152, 54, 120, 161, 152, 116, 75, 113,
        164, 166, 104, 84, 112, 99, 153, 93, 146, 128,
        110, 82, 54, 163, 169, 161, 68, 33, 142, 21,
        48, 148, 128, 136, 135, 145, 128, 33, 176, 115
    ],

    "membership_months": [
        22, 22, 46, 30, 38, 38, 45, 8, 27, 27,
        34, 21, 30, 33, 28, 47, 33, 5, 48, 19,
        4, 35, 17, 44, 28, 30, 29, 46, 6, 35,
        41, 37, 24, 29, 46, 31, 35, 33, 21, 32,
        23, 33, 3, 18, 25, 42, 31, 3, 40, 46,
        24, 32, 47, 22, 23, 2, 27, 42, 2, 26,
        17, 40, 33, 9, 43, 48, 39, 29, 42, 26,
        35, 25, 24, 13, 7, 36, 45, 20, 1, 8,
        46, 16, 14, 12, 23, 15, 28, 34, 2, 32,
        23, 22, 25, 22, 22, 42, 6, 15, 43, 37
    ],

    "discount": [
        1, 0, 0, 1, 1, 1, 1, 0, 1, 1,
        1, 1, 1, 1, 0, 1, 0, 0, 1, 0,
        0, 1, 1, 0, 1, 1, 1, 1, 0, 1,
        1, 1, 0, 1, 1, 1, 1, 1, 1, 1,
        0, 1, 0, 1, 1, 0, 1, 0, 1, 1,
        1, 1, 1, 0, 0, 0, 1, 0, 1, 1,
        0, 1, 0, 1, 0, 1, 0, 1, 1, 1,
        1, 0, 1, 1, 1, 1, 0, 0, 1, 0,
        0, 1, 0, 0, 0, 0, 0, 0, 1, 1,
        1, 0, 1, 0, 0, 1, 0, 0, 1, 1
    ]
}

df = pd.DataFrame(data)

X = df.drop("discount", axis=1)
y = df["discount"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

model = tree.DecisionTreeClassifier(max_depth=5)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test,y_pred)

print("Accuracy", accuracy * 100)

cm = confusion_matrix(y_test, y_pred)

print("Confusion Matrix:")
print(cm)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["No Discount", "Discount"]
)

disp.plot(cmap="Blues")

plt.title("Confusion Matrix")
plt.show()

# Plot Decision Tree
plt.figure(figsize=(20, 10))

tree.plot_tree(
    model,
    feature_names=X.columns,
    class_names=["No Discount", "Discount"],
    filled=True,
    rounded=True,
    fontsize=9
)

plt.title("Decision Tree Visualization")
plt.show()
