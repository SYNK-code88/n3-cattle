# backend.py
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
from PIL import Image
import io

# ----- Custom layer definition -----
from tensorflow.keras.layers import Layer

class GetItem(Layer):
    def __init__(self, index, **kwargs):
        super(GetItem, self).__init__(**kwargs)
        self.index = index

    def call(self, inputs):
        return inputs[:, self.index]

# ----- Load model with custom_objects -----
model = load_model("cattle_breed_model.h5", custom_objects={"GetItem": GetItem})

# ----- FastAPI app -----
app = FastAPI()

# Example: class labels (update according to your model)
class_labels = ["Jersey", "Holstein", "Guernsey", "Ayrshire"]

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    try:
        # Read image
        contents = await file.read()
        img = Image.open(io.BytesIO(contents)).convert("RGB")
        img = img.resize((224, 224))  # Adjust to your model input size
        img_array = np.array(img) / 255.0
        img_array = np.expand_dims(img_array, axis=0)

        # Predict
        preds = model.predict(img_array)
        predicted_class = class_labels[np.argmax(preds)]

        return JSONResponse({"breed": predicted_class})
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)
