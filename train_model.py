
import os
import json
import tensorflow as tf

from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import (
    Dense,
    GlobalAveragePooling2D,
    Dropout,
    BatchNormalization
)
from tensorflow.keras.models import Model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import (
    ModelCheckpoint,
    EarlyStopping,
    ReduceLROnPlateau
)

# Configuration
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 15

DATASET_DIR = "dataset/plantdisease.zip/PlantVillage/PlantVillage"
MODEL_SAVE_PATH = "models/plant_disease_model.h5"
CLASSES_SAVE_PATH = "models/class_indices.json"

os.makedirs("models", exist_ok=True)


# Step 1: Load and preprocess dataset
def build_data_generators():

    train_datagen = ImageDataGenerator(
        rescale=1.0 / 255.0,
        rotation_range=25,
        zoom_range=0.2,
        horizontal_flip=True,
        shear_range=0.2,
        fill_mode="nearest",
        validation_split=0.2
    )

    train_gen = train_datagen.flow_from_directory(
        DATASET_DIR,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        subset="training",
        shuffle=True
    )

    val_gen = train_datagen.flow_from_directory(
        DATASET_DIR,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        subset="validation",
        shuffle=False
    )

    with open(CLASSES_SAVE_PATH, "w") as f:
        json.dump(train_gen.class_indices, f, indent=4)

    print("Number of classes:", len(train_gen.class_indices))

    return train_gen, val_gen, len(train_gen.class_indices)


# Step 2: Build MobileNetV2 model
def build_transfer_model(num_classes):

    base_model = MobileNetV2(
        weights="imagenet",
        include_top=False,
        input_shape=(224, 224, 3)
    )

    base_model.trainable = False

    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = BatchNormalization()(x)
    x = Dense(256, activation="relu")(x)
    x = Dropout(0.4)(x)

    predictions = Dense(
        num_classes,
        activation="softmax"
    )(x)

    model = Model(
        inputs=base_model.input,
        outputs=predictions
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=1e-3
        ),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model, base_model


# Step 3: Train model
def train():

    train_gen, val_gen, num_classes = build_data_generators()

    model, base_model = build_transfer_model(num_classes)

    callbacks = [
        ModelCheckpoint(
            MODEL_SAVE_PATH,
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1
        ),

        EarlyStopping(
            monitor="val_loss",
            patience=4,
            restore_best_weights=True,
            verbose=1
        ),

        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.2,
            patience=2,
            min_lr=1e-6,
            verbose=1
        )
    ]

    print("Phase 1: Training classification head")

    model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=8,
        callbacks=callbacks
    )

    print("Phase 2: Fine-tuning MobileNetV2")

    base_model.trainable = True

    for layer in base_model.layers[:-30]:
        layer.trainable = False

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=1e-4
        ),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )

    model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=EPOCHS,
        callbacks=callbacks
    )

    print("Training completed!")
    print("Model saved at:", MODEL_SAVE_PATH)


if __name__ == "__main__":
    train()
