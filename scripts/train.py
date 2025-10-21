from src.data_loader import load_dataset
from src.pipeline import create_pipeline
from src.model import build_custom_model

x_train, y_train = load_dataset("train")
x_val, y_val = load_dataset("validation")
x_test, y_test = load_dataset("test")

train_ds = create_pipeline(x_train, y_train, augment=True)
val_ds = create_pipeline(x_val, y_val)
test_ds = create_pipeline(x_test, y_test)

model = build_custom_model()
history = model.fit(train_ds, validation_data=val_ds, epochs=50)

model.save("models/best_model.keras")
#

