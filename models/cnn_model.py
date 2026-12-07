from tensorflow.keras import layers, models

# Project configuration
IMAGE_SIZE = 224
NUM_CLASSES = 38

# Build CNN model
def build_cnn_model():

    model = models.Sequential([

        # Input layer
        layers.Input(shape=(IMAGE_SIZE, IMAGE_SIZE, 3)),

        # Normalize pixel values
        layers.Rescaling(1./255),

        # Data augmentation
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.15),
        layers.RandomZoom(0.15),

        # First convolution block
        layers.Conv2D(32, (3, 3), activation="relu", padding="same"),
        layers.MaxPooling2D((2, 2)),

        # Second convolution block
        layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
        layers.MaxPooling2D((2, 2)),

        # Third convolution block
        layers.Conv2D(128, (3, 3), activation="relu", padding="same"),
        layers.MaxPooling2D((2, 2)),

        # Convert feature maps into a vector
        layers.GlobalAveragePooling2D(),

        # Reduce overfitting
        layers.Dropout(0.4),

        # Classification layer
        layers.Dense(NUM_CLASSES, activation="softmax")
    ])

    # Compile model
    model.compile(
        optimizer="adam",
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model


# Create model
if __name__ == "__main__":

    cnn_model = build_cnn_model()

    print("\nCUSTOM CNN MODEL CREATED SUCCESSFULLY!")

    # Display architecture
    cnn_model.summary()