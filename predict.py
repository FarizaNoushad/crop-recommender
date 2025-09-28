# predict.py
import joblib
import numpy as np

MODEL_PATH = "crop_model.joblib"
ENCODER_PATH = "label_encoder.joblib"

model = joblib.load(MODEL_PATH)
le = joblib.load(ENCODER_PATH)

# Example input: N, P, K, temperature, humidity, ph, rainfall
# Change these values to test
sample_values = [90, 42, 43, 20.87, 82, 6.5, 202]
arr = np.array(sample_values).reshape(1, -1)
pred_code = model.predict(arr)[0]
pred_crop = le.inverse_transform([pred_code])[0]
print("Input:", sample_values)
print("Recommended crop:", pred_crop)
