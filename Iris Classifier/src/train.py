import os
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

# --------------------------
# Create outputs folder
# --------------------------
output_dir = Path("outputs")
output_dir.mkdir(parents=True, exist_ok=True)

# --------------------------
# Load dataset
# --------------------------
iris = load_iris()
X = iris.data      # shape (150, 4)
y = iris.target    # shape (150,)

print("Features:", iris.feature_names)
print("Classes:", iris.target_names)

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# --------------------------
# Decision Tree
# --------------------------
dt = DecisionTreeClassifier(random_state=42)
dt.fit(X_train, y_train)
y_pred = dt.predict(X_test)

dt_acc = accuracy_score(y_test, y_pred)

print("Predictions:", y_pred[:5])
print("True labels:", y_test[:5])
print("Decision Tree accuracy:", dt_acc)

# --------------------------
# Confusion Matrix Plot
# --------------------------
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=iris.target_names,
            yticklabels=iris.target_names)
plt.xlabel("Predicted")
plt.ylabel("True")
plt.title("Decision Tree Confusion Matrix")

conf_matrix_file = output_dir / "decision_tree_confusion_matrix.png"
plt.savefig(conf_matrix_file, dpi=300, bbox_inches="tight")
plt.close()

print(f"✅ Confusion matrix saved to {conf_matrix_file.resolve()}")

# --------------------------
# k-NN
# --------------------------
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train, y_train)
knn_acc = accuracy_score(y_test, knn.predict(X_test))

print("k-NN accuracy:", knn_acc)

# --------------------------
# Optional: shallower tree
# --------------------------
dt3 = DecisionTreeClassifier(max_depth=3, random_state=42)
dt3.fit(X_train, y_train)
dt3_acc = accuracy_score(y_test, dt3.predict(X_test))

print("Decision Tree (max_depth=3) accuracy:", dt3_acc)

# --------------------------
# Save results into outputs/
# --------------------------
results_file = output_dir / "results.txt"
with open(results_file, "w") as f:
    f.write("Iris Dataset Classification Results\n")
    f.write("=" * 40 + "\n\n")
    f.write(f"Features: {iris.feature_names}\n")
    f.write(f"Classes: {iris.target_names.tolist()}\n\n")
    f.write("Decision Tree accuracy: {:.4f}\n".format(dt_acc))
    f.write("k-NN accuracy: {:.4f}\n".format(knn_acc))
    f.write("Decision Tree (max_depth=3) accuracy: {:.4f}\n".format(dt3_acc))
    f.write(f"\nConfusion matrix plot saved to: {conf_matrix_file.name}\n")

print(f"\n✅ Results saved to {results_file.resolve()}")

bank_balance = 1000
phone_price = 500
if bank_balance >= phone_price:
    print("You can buy the phone!")
else:
    print("Sorry, you don't have enough money.")

    
