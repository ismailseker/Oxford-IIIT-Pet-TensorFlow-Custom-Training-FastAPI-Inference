
from fastapi import FastAPI, File, UploadFile
import uvicorn
import io
from PIL import Image
import tensorflow as tf
import numpy as np
import json


IMG_SIZE = 224

app = FastAPI()

model = tf.keras.models.load_model('saved_models/final_model')
with open('labels.json', 'r', encoding='utf-8') as f:
    labels = json.load(f)


def preprocess_image_bytes(image_bytes: bytes):
    img = Image.open(io.BytesIO(image_bytes)).convert('RGB')
    img = img.resize((IMG_SIZE, IMG_SIZE))
    arr = np.array(img).astype(np.float32)
    arr = tf.keras.applications.efficientnet.preprocess_input(arr)
    arr = np.expand_dims(arr, axis=0)
    return arr


@app.post('/predict')
async def predict(file: UploadFile = File(...)):
    content = await file.read()
    x = preprocess_image_bytes(content)
    preds = model.predict(x)
    cls = int(np.argmax(preds, axis=-1)[0])
    prob = float(np.max(preds))
    name = labels[cls] if cls < len(labels) else str(cls)
    return {'class_id': cls, 'class_name': name, 'confidence': prob}


if __name__ == '__main__':
    uvicorn.run('app:app', host='0.0.0.0', port=8000, reload=True)
