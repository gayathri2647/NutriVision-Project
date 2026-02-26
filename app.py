"""
NutriVision – app.py
────────────────────────────────────────────────────────────────────────────
Flask backend that:
  1. Loads classification_model.h5 (Keras/TensorFlow, EfficientNet, 101 classes)
  2. Accepts POST /analyze with a food image (multipart/form-data, field: "image")
  3. Pre-processes the image → 224×224, normalises to [0,1]
  4. Runs model.predict() → maps class index → food label (Food-101 alphabetical order)
  5. Looks up nutrition from nutritional_database.json
  6. Applies per-food standard serving sizes
  7. Returns JSON matched to what script.js / the frontend expects
────────────────────────────────────────────────────────────────────────────
Start with:
    python app.py
Then open index.html in your browser.
"""

import json
import os
import io
import numpy as np

from flask import Flask, request, jsonify
from flask_cors import CORS
from PIL import Image

# ── TensorFlow / Keras ────────────────────────────────────────────────────
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"   # suppress TF info/warning logs
import tensorflow as tf
from tensorflow import keras

# ─────────────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH  = os.path.join(BASE_DIR, "classification_model.h5")
DB_PATH     = os.path.join(BASE_DIR, "nutritional_database.json")
IMAGE_SIZE  = (224, 224)   # matches config.json
HOST        = "0.0.0.0"
PORT        = 5000

# ─────────────────────────────────────────────────────────────────────────
# FOOD-101 CLASS LABELS (alphabetically sorted — same order used by the
# Food-101 dataset and Keras ImageDataGenerator with sort=True)
# These must exactly match the ordering used when the .h5 model was trained.
# ─────────────────────────────────────────────────────────────────────────
CLASS_LABELS = [
    "apple_pie", "baby_back_ribs", "baklava", "beef_carpaccio", "beef_tartare",
    "beet_salad", "beignets", "bibimbap", "bread_pudding", "breakfast_burrito",
    "bruschetta", "caesar_salad", "cannoli", "caprese_salad", "cappuccino",
    "carrot_cake", "ceviche", "cheesecake", "cheese_plate", "chicken_curry",
    "chicken_quesadilla", "chicken_wings", "chocolate_cake", "chocolate_mousse",
    "churros", "clam_chowder", "club_sandwich", "crab_cakes", "creme_brulee",
    "croque_madame", "cup_cakes", "deviled_eggs", "donuts", "dumplings",
    "eggs_benedict", "escargots", "falafel", "filet_mignon", "fish_and_chips",
    "foie_gras", "french_fries", "french_onion_soup", "french_toast",
    "fried_calamari", "fried_rice", "frozen_yogurt", "garlic_bread", "gnocchi",
    "greek_salad", "grilled_cheese_sandwich", "grilled_salmon", "guacamole",
    "gyoza", "hamburger", "hot_and_sour_soup", "hot_dog", "huevos_rancheros",
    "hummus", "ice_cream", "lasagna", "lobster_bisque", "lobster_roll_sandwich",
    "macaroni_and_cheese", "macarons", "miso_soup", "mussels", "nachos",
    "omelette", "onion_rings", "oysters", "pad_thai", "paella", "pancakes",
    "panna_cotta", "peking_duck", "pho", "pizza", "pork_chop", "poutine",
    "prime_rib", "pulled_pork_sandwich", "ramen", "ravioli", "red_velvet_cake",
    "risotto", "samosa", "sashimi", "scallops", "seaweed_salad",
    "shrimp_and_grits", "spaghetti_bolognese", "spaghetti_carbonara",
    "spring_rolls", "steak", "strawberry_shortcake", "sushi", "tacos",
    "takoyaki", "tiramisu", "tuna_tartare", "waffles",
]

# ── Standard serving sizes per food (grams) ───────────────────────────────
STANDARD_SERVING_G = {
    "apple_pie": 125,         "baby_back_ribs": 200,   "baklava": 60,
    "beef_carpaccio": 80,     "beef_tartare": 150,      "beet_salad": 150,
    "beignets": 80,           "bibimbap": 400,           "bread_pudding": 150,
    "breakfast_burrito": 200, "bruschetta": 100,         "caesar_salad": 200,
    "cannoli": 90,            "caprese_salad": 150,      "cappuccino": 180,
    "carrot_cake": 120,       "ceviche": 150,            "cheesecake": 120,
    "cheese_plate": 100,      "chicken_curry": 300,      "chicken_quesadilla": 200,
    "chicken_wings": 250,     "chocolate_cake": 120,     "chocolate_mousse": 100,
    "churros": 100,           "clam_chowder": 250,       "club_sandwich": 250,
    "crab_cakes": 150,        "creme_brulee": 150,       "croque_madame": 200,
    "cup_cakes": 90,          "deviled_eggs": 100,       "donuts": 75,
    "dumplings": 150,         "eggs_benedict": 250,      "escargots": 100,
    "falafel": 150,           "filet_mignon": 225,       "fish_and_chips": 350,
    "foie_gras": 60,          "french_fries": 150,       "french_onion_soup": 300,
    "french_toast": 150,      "fried_calamari": 150,     "fried_rice": 300,
    "frozen_yogurt": 170,     "garlic_bread": 60,        "gnocchi": 250,
    "greek_salad": 200,       "grilled_cheese_sandwich": 200, "grilled_salmon": 180,
    "guacamole": 60,          "gyoza": 150,              "hamburger": 250,
    "hot_and_sour_soup": 300, "hot_dog": 100,            "huevos_rancheros": 350,
    "hummus": 60,             "ice_cream": 130,           "lasagna": 300,
    "lobster_bisque": 250,    "lobster_roll_sandwich": 250, "macaroni_and_cheese": 300,
    "macarons": 50,           "miso_soup": 200,           "mussels": 200,
    "nachos": 150,            "omelette": 180,            "onion_rings": 120,
    "oysters": 100,           "pad_thai": 300,            "paella": 350,
    "pancakes": 200,          "panna_cotta": 150,         "peking_duck": 200,
    "pho": 400,               "pizza": 200,               "pork_chop": 200,
    "poutine": 300,           "prime_rib": 250,           "pulled_pork_sandwich": 250,
    "ramen": 400,             "ravioli": 250,             "red_velvet_cake": 120,
    "risotto": 300,           "samosa": 100,              "sashimi": 120,
    "scallops": 150,          "seaweed_salad": 100,       "shrimp_and_grits": 300,
    "spaghetti_bolognese": 350, "spaghetti_carbonara": 350, "spring_rolls": 120,
    "steak": 225,             "strawberry_shortcake": 150, "sushi": 180,
    "tacos": 200,             "takoyaki": 150,            "tiramisu": 120,
    "tuna_tartare": 120,      "waffles": 180,
}

# ─────────────────────────────────────────────────────────────────────────
# STARTUP: load model + nutrition database once
# ─────────────────────────────────────────────────────────────────────────
print("Loading nutritional database…")
with open(DB_PATH, "r") as f:
    NUTRITION_DB = json.load(f)

print(f"Loading model from {MODEL_PATH} …")
MODEL = keras.models.load_model(MODEL_PATH)
print("Model loaded. Ready to serve requests.\n")

# ─────────────────────────────────────────────────────────────────────────
# FLASK APP
# ─────────────────────────────────────────────────────────────────────────
app = Flask(__name__)

# Allow requests from any origin (needed when the frontend is opened as a
# local file:// URL, which sends origin: null)
CORS(app, resources={r"/*": {"origins": "*"}})


# ── Helpers ───────────────────────────────────────────────────────────────

def preprocess_image(file_bytes: bytes) -> np.ndarray:
    """
    Load image from bytes, resize to 224×224, normalise to [0,1],
    and expand to batch shape (1, 224, 224, 3).
    """
    img = Image.open(io.BytesIO(file_bytes)).convert("RGB")
    img = img.resize(IMAGE_SIZE, Image.LANCZOS)
    arr = np.array(img, dtype=np.float32) / 255.0
    return np.expand_dims(arr, axis=0)


def get_serving(label: str) -> tuple:
    """Return (serving_grams, source_string)."""
    if label in STANDARD_SERVING_G:
        return STANDARD_SERVING_G[label], "standard serving estimate"
    return 100.0, "default (100 g)"


def build_result(label: str, confidence: float) -> dict:
    """
    Given a predicted food label and confidence score,
    look up nutrition and return the JSON dict the frontend expects.
    """
    nutrition = NUTRITION_DB.get(label)
    serving_g, serving_source = get_serving(label)

    if nutrition:
        scale = serving_g / 100.0
        return {
            "food_name":      label.replace("_", " ").title(),
            "confidence":     round(float(confidence), 4),
            "serving_g":      serving_g,
            "serving_source": serving_source,
            "calories":       round(nutrition["calories_per_100g"] * scale, 1),
            "protein":        round(nutrition["protein_per_100g"]  * scale, 1),
            "fat":            round(nutrition["fat_per_100g"]      * scale, 1),
            "carbs":          round(nutrition["carbs_per_100g"]    * scale, 1),
            "fiber":          round(nutrition["fiber_per_100g"]    * scale, 1),
        }
    else:
        # Nutrition not found — return zeros so the frontend still renders
        return {
            "food_name":      label.replace("_", " ").title(),
            "confidence":     round(float(confidence), 4),
            "serving_g":      100,
            "serving_source": "unknown",
            "calories": 0, "protein": 0, "fat": 0, "carbs": 0, "fiber": 0,
        }


# ── Routes ────────────────────────────────────────────────────────────────

@app.route("/", methods=["GET"])
def index():
    """Health-check endpoint."""
    return jsonify({"status": "NutriVision API is running", "version": "1.0.0"})


@app.route("/analyze", methods=["POST"])
def analyze():
    """
    Accept a food image and return nutrition data.

    Request:  POST multipart/form-data
              field: "image" (JPG / PNG / WEBP)

    Response: JSON  { food_name, confidence, serving_g, serving_source,
                      calories, protein, fat, carbs, fiber }
    """
    # ── Validate input ────────────────────────────────────────────────────
    if "image" not in request.files:
        return jsonify({"error": "No image field in request"}), 400

    file = request.files["image"]
    if file.filename == "":
        return jsonify({"error": "Empty filename"}), 400

    allowed = {"image/jpeg", "image/png", "image/webp"}
    if file.content_type not in allowed:
        return jsonify({"error": f"Unsupported file type: {file.content_type}"}), 415

    # ── Pre-process & predict ─────────────────────────────────────────────
    try:
        file_bytes = file.read()
        img_array  = preprocess_image(file_bytes)

        predictions = MODEL.predict(img_array, verbose=0)[0]   # shape: (101,)

        # Top-1 prediction
        top_idx    = int(np.argmax(predictions))
        confidence = float(predictions[top_idx])
        label      = CLASS_LABELS[top_idx]

    except Exception as exc:
        print(f"Prediction error: {exc}")
        return jsonify({"error": "Model inference failed", "detail": str(exc)}), 500

    # ── Build and return result ───────────────────────────────────────────
    result = build_result(label, confidence)
    print(f"  → Predicted: {result['food_name']}  ({confidence*100:.1f}%)")
    return jsonify(result)


# ─────────────────────────────────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print(f"Starting NutriVision API on http://{HOST}:{PORT}")
    app.run(host=HOST, port=PORT, debug=False)
