import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    balanced_accuracy_score,
    f1_score,
    recall_score,
    precision_score,
    confusion_matrix,
    accuracy_score,
)
import logging
import joblib
import argparse

parser = argparse.ArgumentParser()


def validate_test_size(x):
    x = float(x)
    if not (isinstance(x, float) and x >= 0.0 and x <= 1.0):
        raise argparse.ArgumentTypeError(
            "Make sure test_size is a float between 0.0 and 1.0"
        )
    return x


parser.add_argument("--test_size", type=validate_test_size)
parser.add_argument("--random_state", type=int)
args = parser.parse_args()

TEST_SIZE = args.test_size if args.test_size else 0.2
RANDOM_SIZE = args.random_state if args.random_state else 42


plt.figure(figsize=(6, 5))


# writing results into file
logging.basicConfig(
    filemode="w",
    filename="../outputs/results.log",
    level=logging.INFO,
)


iris = load_iris()
X = iris.data
y = iris.target


# Split into training and testing sets (both features and labels)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, random_state=RANDOM_SIZE
)

# Decision Tree
dt = DecisionTreeClassifier(random_state=RANDOM_SIZE)
dt.fit(X_train, y_train)
y_pred = dt.predict(X_test)
joblib.dump(dt, "../outputs/decision_tree.joblib")


accuracy = accuracy_score(y_test, y_pred)
balanced = balanced_accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, average="micro")
recall = recall_score(y_test, y_pred, average="micro")
f1 = f1_score(y_test, y_pred, average="micro")

logging.info("\nDecision Tree Performance Metrics")
logging.info("-------------------------------------------")
logging.info("Accuracy: %s", str(accuracy))
logging.info("Balanced accuracy: %s", str(balanced))
logging.info("Precision: %s", str(precision))
logging.info("Recall: %s", str(recall))
logging.info("F1-score: %s", str(f1))


# Confusion Matrix Plot
sns.heatmap(
    data=confusion_matrix(y_test, y_pred),
    annot=True,
    fmt="d",
    cmap="Greens",
    xticklabels=iris.target_names,
    yticklabels=iris.target_names,
)
plt.xlabel("Predicted")
plt.ylabel("True")
plt.title("Decision Tree Confusion Matrix")
conf_matrix_file = "../outputs/tree_confusion_matrix.png"
plt.savefig(conf_matrix_file, dpi=300, bbox_inches="tight")
plt.close()


knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train, y_train)
knn_preds = knn.predict(X_test)
joblib.dump(knn, "../outputs/knn.joblib")

accuracy = accuracy_score(y_test, knn_preds)
balanced = balanced_accuracy_score(y_test, knn_preds)
precision = precision_score(y_test, knn_preds, average="micro")
recall = recall_score(y_test, knn_preds, average="micro")
f1 = f1_score(y_test, knn_preds, average="micro")

logging.info("\n\nKNeighboursClassifier Performance Metrics")
logging.info("-------------------------------------------------")
logging.info("Accuracy: %s", str(accuracy))
logging.info("Balanced accuracy: %s", str(balanced))
logging.info("Precision: %s", str(precision))
logging.info("Recall: %s", str(recall))
logging.info("F1-score: %s", str(f1))


sns.heatmap(
    data=confusion_matrix(y_test, knn_preds),
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=iris.target_names,
    yticklabels=iris.target_names,
)
plt.xlabel("Predicted")
plt.ylabel("True")
plt.title("KNN Confusion Matrix")
conf_matrix_file = "../outputs/knn_confusion_matrix.png"
plt.savefig(conf_matrix_file, dpi=300, bbox_inches="tight")
plt.close()
