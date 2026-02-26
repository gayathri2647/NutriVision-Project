"""
NutriVision – app.py
────────────────────────────────────────────────────────────────────────────
Flask backend that:
  1. Loads the nateraw/food ViT model via HuggingFace Transformers
     (same model used by test.py — cached after first download)
  2. Accepts  POST /analyze  with a food image (field: "image")
  3. Pre-processes the image and runs classification (101 Food-101 categories)
  4. Looks up nutrition from nutritional_database.json
  5. Returns JSON matched to what the frontend (script.js) expects

Start:
    python app.py
Then open index.html in your browser.
────────────────────────────────────────────────────────────────────────────
"""

import json
import os
import io

from flask import Flask, request, jsonify
from flask_cors import CORS
from PIL import Image
from transformers import pipeline

# ── Paths ─────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH  = os.path.join(BASE_DIR, "nutritional_database.json")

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

# ── Load nutrition database ────────────────────────────────────────────────
print("Loading nutritional database…")
with open(DB_PATH, "r") as f:
    NUTRITION_DB = json.load(f)

# ── Load food classifier (nateraw/food — ViT fine-tuned on Food-101) ───────
# Model is ~344 MB and cached after the first download in ~/.cache/huggingface
print("Loading food classification model (nateraw/food)…")
print("(First run downloads ~344 MB — subsequent runs load from cache)")
CLASSIFIER = pipeline("image-classification", model="nateraw/food", top_k=1)
print("Model loaded. Ready.\n")

# ── Confidence threshold ───────────────────────────────────────────────────
# Predictions below this score are treated as "not a food image".
# Raise this value (e.g. 0.65) for stricter detection.
CONFIDENCE_THRESHOLD = 0.40

# ── Flask app ──────────────────────────────────────────────────────────────
app = Flask(__name__)
# Allow file:// and any localhost origin so the browser can POST from index.html
CORS(app, resources={r"/*": {"origins": "*"}})


# ── Helpers ────────────────────────────────────────────────────────────────

def normalize_key(label: str) -> str:
    """'Beef Tartare' → 'beef_tartare'"""
    return label.lower().replace(" ", "_").replace("-", "_")


def get_serving(key: str) -> tuple:
    """Return (grams, source_string)."""
    if key in STANDARD_SERVING_G:
        return STANDARD_SERVING_G[key], "standard serving estimate"
    return 100.0, "default (100 g)"


def not_detected_result(confidence: float) -> dict:
    """
    Returned when the model confidence is below CONFIDENCE_THRESHOLD.
    The frontend uses the 'not_detected' flag to render a rejection card.
    """
    return {
        "not_detected":   True,
        "food_name":      "Not Detected",
        "confidence":     round(confidence, 4),
        "serving_g":      0,
        "serving_source": "",
        "calories":       0,
        "protein":        0,
        "fat":            0,
        "carbs":          0,
        "fiber":          0,
        "health_status":  "Invalid Image – Please upload a clear food image",
    }


def build_result(label: str, confidence: float) -> dict:
    """Map a predicted food label to the full nutrition JSON the frontend expects."""
    key       = normalize_key(label)
    nutrition = NUTRITION_DB.get(key)
    serving_g, serving_source = get_serving(key)

    base = {
        "not_detected":   False,
        "food_name":      label.replace("_", " ").title(),
        "confidence":     round(confidence, 4),
        "serving_g":      serving_g,
        "serving_source": serving_source,
        "health_status":  "",
    }

    if nutrition:
        scale = serving_g / 100.0
        base.update({
            "calories": round(nutrition["calories_per_100g"] * scale, 1),
            "protein":  round(nutrition["protein_per_100g"]  * scale, 1),
            "fat":      round(nutrition["fat_per_100g"]      * scale, 1),
            "carbs":    round(nutrition["carbs_per_100g"]    * scale, 1),
            "fiber":    round(nutrition["fiber_per_100g"]    * scale, 1),
        })
    else:
        base.update({"calories": 0, "protein": 0, "fat": 0, "carbs": 0, "fiber": 0})

    return base


# ── Routes ─────────────────────────────────────────────────────────────────

@app.route("/", methods=["GET"])
def health():
    return jsonify({"status": "NutriVision API running", "model": "nateraw/food"})


@app.route("/analyze", methods=["POST"])
def analyze():
    """
    POST multipart/form-data  { image: <file> }
    → JSON  { food_name, confidence, serving_g, serving_source,
               calories, protein, fat, carbs, fiber }
    """
    # ── Validate ──────────────────────────────────────────────────────────
    if "image" not in request.files:
        return jsonify({"error": "No 'image' field in request"}), 400

    file = request.files["image"]
    if not file.filename:
        return jsonify({"error": "Empty filename"}), 400

    # ── Read & classify ───────────────────────────────────────────────────
    try:
        img_bytes = file.read()
        img       = Image.open(io.BytesIO(img_bytes)).convert("RGB")

        # HuggingFace pipeline accepts a PIL Image directly
        predictions = CLASSIFIER(img)           # returns [{"label": ..., "score": ...}]
        top         = predictions[0]
        label       = top["label"]              # e.g. "pizza"
        confidence  = float(top["score"])

    except Exception as exc:
        print(f"Inference error: {exc}")
        return jsonify({"error": "Model inference failed", "detail": str(exc)}), 500

    # ── Confidence threshold check ─────────────────────────────────────────
    # Low-confidence predictions (< 50%) are most likely non-food images.
    if confidence < CONFIDENCE_THRESHOLD:
        result = not_detected_result(confidence)
        print(f"  ✗ Rejected ({confidence*100:.1f}% < {CONFIDENCE_THRESHOLD*100:.0f}% threshold)")
        return jsonify(result)

    # ── Build and return full nutrition result ────────────────────────────
    result = build_result(label, confidence)
    print(f"  ✓ {result['food_name']}  ({confidence*100:.1f}%)")
    return jsonify(result)


# ── Entry point ────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("Starting NutriVision Flask API on http://127.0.0.1:5000")
    print("Open index.html in your browser while this is running.\n")
    app.run(host="0.0.0.0", port=5000, debug=False)
