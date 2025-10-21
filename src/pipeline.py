def create_pipeline(x, y, augment=False):
    y = np.expand_dims(y, axis=-1)
    ds = tf.data.Dataset.from_tensor_slices((x, y))
    ds = ds.cache()
    return ds.batch(32).prefetch(tf.data.AUTOTUNE)

train_ds = create_pipeline(x_train, y_train, augment=True)
val_ds = create_pipeline(x_val, y_val)
test_ds = create_pipeline(x_test, y_test)