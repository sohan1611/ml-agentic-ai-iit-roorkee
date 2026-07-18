import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix


LABEL_NAMES = {0: "Weak Match", 1: "Medium Match", 2: "Strong Match"}


def save_confusion_matrix(y_true, y_pred, output_path):
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=[LABEL_NAMES[i] for i in range(3)],
        yticklabels=[LABEL_NAMES[i] for i in range(3)],
    )
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Resume-JD Match Confusion Matrix")
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    return cm


def build_classification_report(y_true, y_pred):
    return classification_report(
        y_true,
        y_pred,
        target_names=[LABEL_NAMES[i] for i in range(3)],
        digits=4,
    )
