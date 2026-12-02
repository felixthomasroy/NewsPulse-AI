
import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import json
import numpy as np

from tensorflow.keras.models import load_model

from tensorflow.keras.preprocessing.text import (
    tokenizer_from_json
)

from tensorflow.keras.preprocessing.sequence import (
    pad_sequences
)

from preprocess import clean_text


class SentimentPredictor:

    def __init__(self):

        model_path = "models/news_sentiment.keras"
        tokenizer_path = "models/tokenizer.json"
        config_path = "models/config.json"

        for path in [
            model_path,
            tokenizer_path,
            config_path
        ]:

            if not os.path.exists(path):

                raise FileNotFoundError(
                    f"Missing file: {path}. "
                    "Run python train.py first."
                )

        self.model = load_model(
            model_path,
            compile=False
        )

        with open(
            tokenizer_path,
            encoding="utf-8"
        ) as f:

            self.tokenizer = tokenizer_from_json(
                f.read()
            )

        with open(
            config_path,
            encoding="utf-8"
        ) as f:

            self.config = json.load(f)

        self.labels = self.config["labels"]

        self.threshold = self.config.get(
            "confidence_threshold",
            60
        )

        self.oov_index = (
            self.tokenizer.word_index.get(
                self.tokenizer.oov_token
            )
        )


    # ======================================
    # BATCH PREDICTION
    # ======================================

    def predict_batch(self, texts):

        if len(texts) == 0:
            return []

        cleaned = [
            clean_text(text)
            for text in texts
        ]

        sequences = (
            self.tokenizer.texts_to_sequences(
                cleaned
            )
        )

        padded = pad_sequences(
            sequences,
            maxlen=self.config["max_len"],
            padding="post",
            truncating="post"
        )

        predictions = self.model.predict(
            padded,
            batch_size=256,
            verbose=0
        )

        results = []

        for sequence, prediction in zip(
            sequences,
            predictions
        ):

            index = int(
                np.argmax(prediction)
            )

            sentiment = self.labels[index]

            confidence = float(
                prediction[index]
            ) * 100

            used_tokens = sequence[
                :self.config["max_len"]
            ]

            unknown_count = sum(
                token == self.oov_index
                for token in used_tokens
            )

            unknown_percentage = (
                unknown_count
                / max(len(used_tokens), 1)
            ) * 100

            probabilities = {

                label: round(
                    float(probability) * 100,
                    2
                )

                for label, probability in zip(
                    self.labels,
                    prediction
                )
            }

            reliable = (
                confidence >= self.threshold
                and unknown_percentage <= 40
                and len(used_tokens) > 0
            )

            if not used_tokens:

                status = "Invalid or empty headline"

            elif unknown_percentage > 40:

                status = "Many unfamiliar words"

            elif confidence < self.threshold:

                status = "Low confidence"

            else:

                status = "Higher confidence"

            results.append({

                "sentiment": sentiment,

                "confidence": round(
                    confidence,
                    2
                ),

                "probabilities": probabilities,

                "unknown_words": round(
                    unknown_percentage,
                    2
                ),

                "reliable": reliable,

                "status": status
            })

        return results


    # ======================================
    # SINGLE HEADLINE PREDICTION
    # ======================================

    def predict(self, text):

        return self.predict_batch(
            [text]
        )[0]


# ==========================================
# TERMINAL TESTING
# ==========================================

if __name__ == "__main__":

    print("\nLoading trained model...")

    predictor = SentimentPredictor()

    print("\n================================")
    print("NEWS SENTIMENT AI")
    print("Improved Bidirectional LSTM")
    print("================================")

    while True:

        text = input(
            "\nEnter news headline or exit: "
        ).strip()

        if text.lower() == "exit":

            print("Application closed.")
            break

        if not text:

            print("Please enter a valid headline.")
            continue

        result = predictor.predict(text)

        print("\n--------------------------------")

        print(
            "Sentiment:",
            result["sentiment"]
        )

        print(
            f"Confidence: "
            f"{result['confidence']:.2f}%"
        )

        print(
            "Status:",
            result["status"]
        )

        print("\nSentiment probabilities:")

        for label, probability in (
            result["probabilities"].items()
        ):

            bar = "#" * int(
                probability / 5
            )

            print(
                f"{label:10} "
                f"{probability:6.2f}% "
                f"{bar}"
            )

        print(
            f"\nUnknown words: "
            f"{result['unknown_words']:.2f}%"
        )

        if not result["reliable"]:

            print(
                "Warning: Interpret this "
                "prediction carefully."
            )

        print("--------------------------------")
