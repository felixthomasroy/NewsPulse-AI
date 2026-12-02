
import os
import json
import numpy as np
import pandas as pd
import tensorflow as tf

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    balanced_accuracy_score
)

from tensorflow.keras.models import Sequential, load_model

from tensorflow.keras.layers import (
    Input,
    Embedding,
    LSTM,
    Bidirectional,
    Dense,
    Dropout
)

from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

from tensorflow.keras.callbacks import (
    EarlyStopping,
    ReduceLROnPlateau,
    ModelCheckpoint,
    CSVLogger
)

from preprocess import clean_text


# ==========================================
# CONFIGURATION
# ==========================================

SAMPLES = None
MAX_WORDS = 40000
MAX_LEN = 25
EPOCHS = 20
BATCH_SIZE = 128
LEARNING_RATE = 0.001
CLASS_WEIGHT_POWER = 0.5

LABELS = ["Negative", "Neutral", "Positive"]

tf.keras.utils.set_random_seed(42)

os.makedirs("models", exist_ok=True)
os.makedirs("results", exist_ok=True)


# ==========================================
# LOAD DATASET
# ==========================================

print("\nLoading dataset...")

df = pd.read_csv("data/news_dataset.csv")

print("Original records:", len(df))

df = df.dropna(
    subset=["headline", "sentiment_label"]
).copy()

df["text"] = df["headline"].apply(clean_text)

df["sentiment_label"] = (
    df["sentiment_label"]
    .astype(str)
    .str.lower()
    .str.strip()
)

label_map = {
    "negative": 0,
    "neutral": 1,
    "positive": 2
}

df["label"] = df["sentiment_label"].map(label_map)

df = df.dropna(subset=["label"]).copy()

df["label"] = df["label"].astype(int)

df = df[df["text"] != ""].copy()


# ==========================================
# REMOVE CONFLICTING LABELS AND DUPLICATES
# ==========================================

conflicts = df.groupby("text")["label"].transform(
    "nunique"
)

print(
    "Conflicting records:",
    int((conflicts > 1).sum())
)

df = df[conflicts == 1]

df = df.drop_duplicates(
    subset=["text"]
).reset_index(drop=True)

print("Cleaned records:", len(df))


# ==========================================
# SELECT DATASET SIZE
# ==========================================

if SAMPLES is not None and len(df) > SAMPLES:

    df, _ = train_test_split(
        df,
        train_size=SAMPLES,
        stratify=df["label"],
        random_state=42
    )

print("\nSelected records:", len(df))

print("\nSentiment distribution:")
print(df["sentiment_label"].value_counts())


# ==========================================
# SPLIT DATASET
# ==========================================

X = df["text"].to_numpy()
y = df["label"].to_numpy()

X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    random_state=42,
    stratify=y_temp
)

print("\nTraining samples:", len(X_train))
print("Validation samples:", len(X_val))
print("Testing samples:", len(X_test))


# ==========================================
# TOKENIZATION
# ==========================================

print("\nCreating tokenizer...")

tokenizer = Tokenizer(
    num_words=MAX_WORDS,
    oov_token="<OOV>"
)

tokenizer.fit_on_texts(X_train)


def encode(texts):

    sequences = tokenizer.texts_to_sequences(
        texts
    )

    return pad_sequences(
        sequences,
        maxlen=MAX_LEN,
        padding="post",
        truncating="post"
    )


X_train_pad = encode(X_train)
X_val_pad = encode(X_val)
X_test_pad = encode(X_test)

print("\nTraining shape:", X_train_pad.shape)
print("Validation shape:", X_val_pad.shape)
print("Testing shape:", X_test_pad.shape)

print(
    "Total discovered vocabulary:",
    len(tokenizer.word_index)
)


# ==========================================
# HANDLE CLASS IMBALANCE
# ==========================================

classes = np.unique(y_train)

weights = compute_class_weight(
    class_weight="balanced",
    classes=classes,
    y=y_train
)

class_weights = {
    int(c): float(w ** CLASS_WEIGHT_POWER)
    for c, w in zip(classes, weights)
}

print("\nModerated class weights:")

for index, weight in class_weights.items():
    print(LABELS[index], ":", round(weight, 3))


# ==========================================
# BUILD IMPROVED LSTM MODEL
# ==========================================

model = Sequential([

    Input(shape=(MAX_LEN,)),

    Embedding(
        input_dim=MAX_WORDS,
        output_dim=128,
        mask_zero=True
    ),

    Bidirectional(
        LSTM(
            64,
            return_sequences=True
        )
    ),

    Dropout(0.3),

    Bidirectional(
        LSTM(32)
    ),

    Dense(
        64,
        activation="relu"
    ),

    Dropout(0.4),

    Dense(
        32,
        activation="relu"
    ),

    Dense(
        3,
        activation="softmax"
    )
])

model.compile(

    optimizer=tf.keras.optimizers.Adam(
        learning_rate=LEARNING_RATE
    ),

    loss="sparse_categorical_crossentropy",

    metrics=["accuracy"]
)

model.summary()


# ==========================================
# VALIDATION MACRO F1 CALLBACK
# ==========================================

class ValidationMacroF1(tf.keras.callbacks.Callback):

    def on_epoch_end(self, epoch, logs=None):

        logs = logs if logs is not None else {}

        probabilities = self.model.predict(
            X_val_pad,
            batch_size=256,
            verbose=0
        )

        predictions = np.argmax(
            probabilities,
            axis=1
        )

        score = f1_score(
            y_val,
            predictions,
            labels=[0, 1, 2],
            average="macro",
            zero_division=0
        )

        logs["val_macro_f1"] = float(score)

        print(
            f"\nValidation Macro F1: {score:.4f}"
        )


# ==========================================
# TRAINING CALLBACKS
# ==========================================

macro_f1_callback = ValidationMacroF1()

early_stop = EarlyStopping(
    monitor="val_macro_f1",
    mode="max",
    patience=4,
    restore_best_weights=True
)

reduce_lr = ReduceLROnPlateau(
    monitor="val_macro_f1",
    mode="max",
    factor=0.5,
    patience=2,
    min_lr=0.00001,
    verbose=1
)

checkpoint = ModelCheckpoint(
    "models/best_model.keras",
    monitor="val_macro_f1",
    mode="max",
    save_best_only=True,
    verbose=1
)

csv_logger = CSVLogger(
    "results/training_log.csv"
)


# ==========================================
# TRAIN MODEL
# ==========================================

print("\nStarting improved LSTM training...")

history = model.fit(

    X_train_pad,
    y_train,

    validation_data=(
        X_val_pad,
        y_val
    ),

    epochs=EPOCHS,

    batch_size=BATCH_SIZE,

    class_weight=class_weights,

    callbacks=[
        macro_f1_callback,
        early_stop,
        reduce_lr,
        checkpoint,
        csv_logger
    ],

    verbose=1
)


# ==========================================
# LOAD BEST MODEL
# ==========================================

print("\nLoading best trained model...")

model = load_model(
    "models/best_model.keras"
)


# ==========================================
# EVALUATE MODEL
# ==========================================

loss, accuracy = model.evaluate(
    X_test_pad,
    y_test,
    verbose=1
)

probabilities = model.predict(
    X_test_pad,
    batch_size=256,
    verbose=0
)

y_pred = np.argmax(
    probabilities,
    axis=1
)

macro_f1 = f1_score(
    y_test,
    y_pred,
    labels=[0, 1, 2],
    average="macro",
    zero_division=0
)

weighted_f1 = f1_score(
    y_test,
    y_pred,
    average="weighted",
    zero_division=0
)

balanced_acc = balanced_accuracy_score(
    y_test,
    y_pred
)

majority_class = int(
    np.bincount(y_train).argmax()
)

baseline_accuracy = np.mean(
    y_test == majority_class
)

print("\n================================")
print("FINAL MODEL PERFORMANCE")
print("================================")

print(f"Test Accuracy: {accuracy * 100:.2f}%")

print(
    f"Balanced Accuracy: "
    f"{balanced_acc * 100:.2f}%"
)

print(f"Macro F1 Score: {macro_f1:.4f}")

print(f"Weighted F1 Score: {weighted_f1:.4f}")

print(
    f"Majority Baseline: "
    f"{baseline_accuracy * 100:.2f}%"
)


# ==========================================
# CLASSIFICATION REPORT
# ==========================================

report = classification_report(
    y_test,
    y_pred,
    labels=[0, 1, 2],
    target_names=LABELS,
    zero_division=0
)

print("\nClassification Report:")
print(report)

with open(
    "results/report.txt",
    "w",
    encoding="utf-8"
) as f:

    f.write(
        f"Accuracy: {accuracy * 100:.2f}%\n"
    )

    f.write(
        f"Balanced Accuracy: "
        f"{balanced_acc * 100:.2f}%\n"
    )

    f.write(
        f"Macro F1: {macro_f1:.4f}\n"
    )

    f.write(
        f"Weighted F1: {weighted_f1:.4f}\n"
    )

    f.write(
        f"Majority Baseline: "
        f"{baseline_accuracy * 100:.2f}%\n\n"
    )

    f.write(report)


# ==========================================
# CONFUSION MATRIX
# ==========================================

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=[0, 1, 2]
)

plt.figure(figsize=(8, 6))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=LABELS,
    yticklabels=LABELS
)

plt.xlabel("Predicted Sentiment")
plt.ylabel("Actual Sentiment")
plt.title("News Sentiment Confusion Matrix")

plt.tight_layout()

plt.savefig(
    "results/confusion_matrix.png",
    dpi=150
)

plt.close()


# ==========================================
# TRAINING GRAPHS
# ==========================================

plt.figure(figsize=(16, 5))

plt.subplot(1, 3, 1)

plt.plot(
    history.history["accuracy"],
    label="Training"
)

plt.plot(
    history.history["val_accuracy"],
    label="Validation"
)

plt.title("Model Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(alpha=0.3)


plt.subplot(1, 3, 2)

plt.plot(
    history.history["loss"],
    label="Training"
)

plt.plot(
    history.history["val_loss"],
    label="Validation"
)

plt.title("Model Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid(alpha=0.3)


plt.subplot(1, 3, 3)

plt.plot(
    history.history["val_macro_f1"],
    label="Validation Macro F1"
)

plt.title("Macro F1 Score")
plt.xlabel("Epoch")
plt.ylabel("F1 Score")
plt.legend()
plt.grid(alpha=0.3)

plt.tight_layout()

plt.savefig(
    "results/training_graph.png",
    dpi=150
)

plt.close()


# ==========================================
# SAVE INCORRECT PREDICTIONS
# ==========================================

error_df = pd.DataFrame({

    "headline": X_test,

    "actual": [
        LABELS[int(i)] for i in y_test
    ],

    "predicted": [
        LABELS[int(i)] for i in y_pred
    ],

    "confidence": (
        np.max(probabilities, axis=1) * 100
    ).round(2)
})

error_df = error_df[
    error_df["actual"] != error_df["predicted"]
]

error_df.to_csv(
    "results/incorrect_predictions.csv",
    index=False
)

print(
    "\nIncorrect predictions:",
    len(error_df)
)


# ==========================================
# SAVE MODEL AND TOKENIZER
# ==========================================

model.save(
    "models/news_sentiment.keras"
)

with open(
    "models/tokenizer.json",
    "w",
    encoding="utf-8"
) as f:

    f.write(tokenizer.to_json())

config = {

    "max_len": MAX_LEN,

    "max_words": MAX_WORDS,

    "labels": LABELS,

    "confidence_threshold": 60,

    "test_accuracy": float(accuracy),

    "macro_f1": float(macro_f1)
}

with open(
    "models/config.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        config,
        f,
        indent=4
    )


print("\n================================")
print("TRAINING COMPLETED SUCCESSFULLY")
print("================================")

print("Model saved in models/")
print("Evaluation saved in results/")
print("Run python predict.py to test.")
