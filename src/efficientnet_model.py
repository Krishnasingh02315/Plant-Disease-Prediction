import tensorflow as tf
from tensorflow.keras import layers, models

IMAGE_SIZE = 224
NUM_CLASSES = 38


def build_efficientnet_model():

    # Load pretrained EfficientNetB0
    base_model = tf.keras.applications.EfficientNetB0(
        input_shape=(IMAGE_SIZE, IMAGE_SIZE, 3),
        include_top=False,
        weights="imagenet"
    )

    # Freeze pretrained layers initially
    base_model.trainable = False

    # Input layer
    inputs = layers.Input(
        shape=(IMAGE_SIZE, IMAGE_SIZE, 3)
    )

    # EfficientNetB0 includes its own input rescaling
    x = base_model(inputs, training=False)

    # Classification layers
    x = layers.GlobalAveragePooling2D()(x)

    x = layers.Dropout(0.3)(x)

    outputs = layers.Dense(
        NUM_CLASSES,
        activation="softmax"
    )(x)

    model = models.Model(
        inputs=inputs,
        outputs=outputs
    )

    # Compile model
    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=0.001
        ),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model


if __name__ == "__main__":

    model = build_efficientnet_model()

    print("\nEFFICIENTNETB0 MODEL CREATED SUCCESSFULLY!")

    model.summary()