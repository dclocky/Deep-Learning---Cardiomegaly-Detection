import tensorflow as tf
from tensorflow.keras import layers, Model, Input

NUM_CLASSES = 1
INPUT_SHAPE = (224, 224, 3)
weight_decay = 1e-4
initializer = "he_normal"

inputs = Input(shape=INPUT_SHAPE)

x = layers.Conv2D(64, (3,3), activation='relu', padding='same',
                  kernel_initializer=initializer,
                  kernel_regularizer=tf.keras.regularizers.l2(weight_decay))(inputs)
x = layers.Conv2D(64, (3,3), activation='relu', padding='same',
                  kernel_initializer=initializer,
                  kernel_regularizer=tf.keras.regularizers.l2(weight_decay))(x)
x = layers.BatchNormalization()(x)
x = layers.MaxPooling2D(pool_size=(2,2))(x)

x = layers.Conv2D(128, (3,3), activation='relu', padding='same',
                  kernel_initializer=initializer,
                  kernel_regularizer=tf.keras.regularizers.l2(weight_decay))(x)
x = layers.Conv2D(128, (3,3), activation='relu', padding='same',
                  kernel_initializer=initializer,
                  kernel_regularizer=tf.keras.regularizers.l2(weight_decay))(x)
x = layers.BatchNormalization()(x)
x = layers.MaxPooling2D(pool_size=(2,2))(x)

x = layers.Conv2D(256, (3,3), activation='relu', padding='same',
                  kernel_initializer=initializer,
                  kernel_regularizer=tf.keras.regularizers.l2(weight_decay))(x)
x = layers.Conv2D(256, (3,3), activation='relu', padding='same',
                  kernel_initializer=initializer,
                  kernel_regularizer=tf.keras.regularizers.l2(weight_decay))(x)
x = layers.BatchNormalization()(x)
x = layers.MaxPooling2D(pool_size=(2,2))(x)

x = layers.Conv2D(512, (3,3), activation='relu', padding='same',
                  kernel_initializer=initializer,
                  kernel_regularizer=tf.keras.regularizers.l2(weight_decay))(x)
x = layers.Conv2D(512, (3,3), activation='relu', padding='same',
                  kernel_initializer=initializer,
                  kernel_regularizer=tf.keras.regularizers.l2(weight_decay))(x)
x = layers.BatchNormalization()(x)
x = layers.MaxPooling2D(pool_size=(2,2))(x)

x = layers.Flatten()(x)
x = layers.Dense(128, activation='relu',
                 kernel_initializer=initializer,
                 kernel_regularizer=tf.keras.regularizers.l2(weight_decay))(x)
x = layers.Dropout(0.5)(x)

outputs = layers.Dense(NUM_CLASSES, activation='sigmoid')(x)

custom_model = Model(inputs=inputs, outputs=outputs)

custom_model.compile(
    optimizer=tf.keras.optimizers.SGD(learning_rate=0.001, momentum=0.9, nesterov=True),
    loss='binary_crossentropy',
    metrics=['accuracy']
)

custom_model.summary()
