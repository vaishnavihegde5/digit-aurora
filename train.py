import argparse
from pathlib import Path
import json
import tensorflow as tf


def build_model():
    return tf.keras.Sequential([
        tf.keras.layers.Input((28, 28, 1)),
        tf.keras.layers.Conv2D(32, 3, activation="relu"),
        tf.keras.layers.MaxPool2D(),
        tf.keras.layers.Conv2D(64, 3, activation="relu"),
        tf.keras.layers.MaxPool2D(),
        tf.keras.layers.Dropout(0.25),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(128, activation="relu"),
        tf.keras.layers.Dropout(0.35),
        tf.keras.layers.Dense(10, activation="softmax"),
    ])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=5)
    args = parser.parse_args()
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
    x_train, x_test = x_train[..., None] / 255.0, x_test[..., None] / 255.0
    model = build_model()
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    model.fit(x_train, y_train, validation_split=0.1, epochs=args.epochs, batch_size=128)
    loss, accuracy = model.evaluate(x_test, y_test, verbose=0)
    Path("artifacts").mkdir(exist_ok=True)
    model.save("artifacts/digit_aurora.keras")
    Path("artifacts/evaluation.json").write_text(json.dumps({"test_loss": loss, "test_accuracy": accuracy}, indent=2))
    print(f"Saved model; test accuracy: {accuracy:.2%}")
