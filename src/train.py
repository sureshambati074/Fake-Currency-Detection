
import os
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from sklearn.metrics import classification_report, confusion_matrix

# Project paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

TRAIN_DIR = os.path.join(BASE_DIR, "data_clean", "train")
VALID_DIR = os.path.join(BASE_DIR, "data_clean", "valid")
TEST_DIR = os.path.join(BASE_DIR, "data_clean", "test")
MODEL_DIR = os.path.join(BASE_DIR, "models")

MODEL_PATH = os.path.join(MODEL_DIR, "currency_classifier.keras")

# Dataset classes (must match folder names)
CLASS_NAMES = ["INR_Counterfeit", "INR_Genuine"]

# Laptop-friendly settings
IMAGE_SIZE = (160, 160)
BATCH_SIZE = 4
EPOCHS = 8
SEED = 42

os.makedirs(MODEL_DIR, exist_ok=True)


def load_dataset(directory, shuffle):
    return tf.keras.utils.image_dataset_from_directory(
        directory,
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="binary",
        class_names=CLASS_NAMES,
        shuffle=shuffle,
        seed=SEED
    )


def main():
    print("Loading datasets...")

    train_ds = load_dataset(TRAIN_DIR, True)
    valid_ds = load_dataset(VALID_DIR, False)
    test_ds = load_dataset(TEST_DIR, False)

    print("Classes:", train_ds.class_names)

    # Limit buffering to reduce RAM usage
    train_ds = train_ds.prefetch(1)
    valid_ds = valid_ds.prefetch(1)
    test_ds = test_ds.prefetch(1)

    # Mild data augmentation
    augmentation = tf.keras.Sequential([
        layers.RandomRotation(0.02),
        layers.RandomZoom(0.05),
        layers.RandomContrast(0.05)
    ])

    # Pretrained MobileNetV2
    base_model = MobileNetV2(
        weights="imagenet",
        include_top=False,
        input_shape=(160, 160, 3)
    )

    base_model.trainable = False

    # Classification model
    inputs = layers.Input(shape=(160, 160, 3))
    x = augmentation(inputs)
    x = preprocess_input(x)
    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(64, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(1, activation="sigmoid")(x)

    model = models.Model(inputs, outputs)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )

    model.summary()

    callbacks = [
        EarlyStopping(
            monitor="val_loss",
            patience=3,
            restore_best_weights=True
        ),
        ModelCheckpoint(
            MODEL_PATH,
            monitor="val_loss",
            save_best_only=True
        )
    ]

    print("\nStarting training...")

    model.fit(
        train_ds,
        validation_data=valid_ds,
        epochs=EPOCHS,
        callbacks=callbacks
    )

    print("\nLoading best saved model...")
    model = tf.keras.models.load_model(MODEL_PATH)

    print("\nEvaluating test dataset...")
    loss, accuracy = model.evaluate(test_ds)

    print(f"Test Loss: {loss:.4f}")
    print(f"Test Accuracy: {accuracy * 100:.2f}%")

    y_true = []
    y_pred = []

    for images, labels in test_ds:
        predictions = model.predict(images, verbose=0)
        y_true.extend(labels.numpy().flatten().astype(int))
        y_pred.extend((predictions.flatten() >= 0.5).astype(int))

    print("\nClassification Report:")
    print(classification_report(
        y_true,
        y_pred,
        target_names=["Counterfeit", "Genuine"],
        zero_division=0
    ))

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_true, y_pred))

    print("\nTraining completed successfully!")


if __name__ == "__main__":
    main()
