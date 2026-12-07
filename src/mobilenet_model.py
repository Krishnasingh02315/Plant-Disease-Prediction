import tensorflow as tf
from tensorflow.keras import layers, models

IMAGE_SIZE = 224
NUM_CLASSES = 38


def build_mobilenet_model():

    # Load MobileNetV2 pretrained on ImageNet
    base_model = tf.keras.applications.MobileNetV2(
        input_shape=(IMAGE_SIZE, IMAGE_SIZE, 3),
        include_top=False,
        weights="imagenet"
    )

    # Freeze pretrained layers initially
    base_model.trainable = False

    # Build our classification model
    inputs = layers.Input(shape=(IMAGE_SIZE, IMAGE_SIZE, 3))

    # MobileNetV2 preprocessing
    x = tf.keras.applications.mobilenet_v2.preprocess_input(inputs)

    # Extract image features
    x = base_model(x, training=False)

    # Classification layers
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(
        NUM_CLASSES,
        activation="softmax"
    )(x)

    model = models.Model(inputs, outputs)

    # Compile model
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model


if __name__ == "__main__":

    model = build_mobilenet_model()

    print("\nMOBILENETV2 MODEL CREATED SUCCESSFULLY!")

    model.summary()