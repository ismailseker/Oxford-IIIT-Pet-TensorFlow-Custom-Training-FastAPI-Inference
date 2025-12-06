# 🐶 Oxford-IIIT Pet – TensorFlow Custom Training + FastAPI Inference

This project demonstrates an end‑to‑end machine learning pipeline built with **TensorFlow** and **FastAPI**, using the **Oxford-IIIT Pet Dataset**. The system includes:

* **Custom Training Loop** using `tf.GradientTape`
* **Data Augmentation Pipeline** using `tf.data` and `tf.image`
* **Model Save / Load** using TensorFlow SavedModel format
* **Callback System** (ModelCheckpoint, EarlyStopping)
* **FastAPI Inference Service** for real-time predictions

This README explains how to install, run, and extend the project.

---

# 📁 Project Structure

```
project/
│
├── data_prep.py           # Dataset download + tf.data pipeline setup
├── train.py               # Custom training loop + callbacks
├── model.py               # Model architecture
├── inference.py           # FastAPI inference service
├── requirements.txt       # Dependencies
├── saved_model/           # Saved model (generated after training)
└── README.md              # This file
```

---

# 🔧 Setup

### 1. Create a virtual environment

```bash
python -m venv venv
source venv/bin/activate   # Mac/Linux
venv\Scripts\activate      # Windows
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

---

# 📦 Dataset Preparation

The Oxford-IIIT Pet Dataset will be downloaded automatically using TensorFlow.

Run:

```bash
python data_prep.py
```

This script:

* Downloads the dataset
* Applies preprocessing
* Builds a TensorFlow `tf.data.Dataset`
* Applies augmentation using `tf.image`

---

# 🧠 Training the Model

Training uses a **custom training loop** with `GradientTape`.

Run:

```bash
python train.py
```

This script:

* Builds the model
* Configures optimizer and loss
* Loads the augmented dataset
* Uses callbacks such as:

  * `ModelCheckpoint`
  * `EarlyStopping`
* Saves the model to the `saved_model/` directory

---

# 💾 Saving & Loading the Model

### Saving

After training, the model is saved automatically inside:

```
saved_model/
```

### Loading

```python
model = tf.keras.models.load_model("saved_model")
```

---

# 🚀 FastAPI Inference Service

Start the prediction API:

```bash
uvicorn inference:app --reload
```

FastAPI will be available at:

* Swagger UI: **[http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)**
* Prediction endpoint: **POST /predict**

### Example request

```bash
curl -X POST "http://127.0.0.1:8000/predict" \
     -F "file=@cat.jpg"
```

---

# 🧪 API Output

The API returns:

* Predicted class (pet breed)
* Confidence score
* Inference time

---

# 🛠 Development Notes

* Data augmentation is done with **TensorFlow ops** (GPU accelerated)
* Custom loop provides fine-grained control over loss, metrics, and updates
* API handles image input using Pillow + TensorFlow preprocessing

---

# 📌 Future Improvements

* Dockerization
* MLOps integration (MLflow / Weights & Biases)
* Batch inference endpoint
* Image search using vector embeddings

---

# 🙋 Support

If you want to modify any part of this project, add new modules, or need deeper explanations, feel free to ask. We can continue building this step-by-step like a real AI Engineer workflow!
