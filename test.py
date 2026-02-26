import json
import os
import sys
from pathlib import Path
from transformers import pipeline

# ── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).parent
DB_PATH  = BASE_DIR / "nutritional_database.json"

# ── Standard serving sizes per food (grams) ───────────────────────────────────
# These are guideline-based typical serving sizes used when the user does not
# supply a portion weight. The image model cannot measure weight from pixels.
STANDARD_SERVING_G = {
    "apple_pie": 125,        "baby_back_ribs": 200,   "baklava": 60,
    "beef_carpaccio": 80,    "beef_tartare": 150,      "beet_salad": 150,
    "beignets": 80,          "bibimbap": 400,           "bread_pudding": 150,
    "breakfast_burrito": 200,"bruschetta": 100,         "caesar_salad": 200,
    "cannoli": 90,           "caprese_salad": 150,      "cappuccino": 180,
    "carrot_cake": 120,      "ceviche": 150,            "cheesecake": 120,
    "cheese_plate": 100,     "chicken_curry": 300,      "chicken_quesadilla": 200,
    "chicken_wings": 250,    "chocolate_cake": 120,     "chocolate_mousse": 100,
    "churros": 100,          "clam_chowder": 250,       "club_sandwich": 250,
    "crab_cakes": 150,       "creme_brulee": 150,       "croque_madame": 200,
    "cup_cakes": 90,         "deviled_eggs": 100,       "donuts": 75,
    "dumplings": 150,        "eggs_benedict": 250,      "escargots": 100,
    "falafel": 150,          "filet_mignon": 225,       "fish_and_chips": 350,
    "foie_gras": 60,         "french_fries": 150,       "french_onion_soup": 300,
    "french_toast": 150,     "fried_calamari": 150,     "fried_rice": 300,
    "frozen_yogurt": 170,    "garlic_bread": 60,        "gnocchi": 250,
    "greek_salad": 200,      "grilled_cheese_sandwich": 200, "grilled_salmon": 180,
    "guacamole": 60,         "gyoza": 150,              "hamburger": 250,
    "hot_and_sour_soup": 300,"hot_dog": 100,            "huevos_rancheros": 350,
    "hummus": 60,            "ice_cream": 130,           "lasagna": 300,
    "lobster_bisque": 250,   "lobster_roll_sandwich": 250, "macaroni_and_cheese": 300,
    "macarons": 50,          "miso_soup": 200,           "mussels": 200,
    "nachos": 150,           "omelette": 180,            "onion_rings": 120,
    "oysters": 100,          "pad_thai": 300,            "paella": 350,
    "pancakes": 200,         "panna_cotta": 150,         "peking_duck": 200,
    "pho": 400,              "pizza": 200,               "pork_chop": 200,
    "poutine": 300,          "prime_rib": 250,           "pulled_pork_sandwich": 250,
    "ramen": 400,            "ravioli": 250,             "red_velvet_cake": 120,
    "risotto": 300,          "samosa": 100,              "sashimi": 120,
    "scallops": 150,         "seaweed_salad": 100,       "shrimp_and_grits": 300,
    "spaghetti_bolognese": 350, "spaghetti_carbonara": 350, "spring_rolls": 120,
    "steak": 225,            "strawberry_shortcake": 150, "sushi": 180,
    "tacos": 200,            "takoyaki": 150,            "tiramisu": 120,
    "tuna_tartare": 120,     "waffles": 180,
}

# ── Load nutritional database ─────────────────────────────────────────────────
with open(DB_PATH, "r") as f:
    nutrition_db: dict = json.load(f)

# ── Load food classification model ───────────────────────────────────────────
# BinhQuocNguyen/food-recognition-model is a placeholder repo with no real weights.
# nateraw/food is a ViT model fine-tuned on Food-101 (same 101 categories).
print("Loading food recognition model (nateraw/food)...")
classifier = pipeline("image-classification", model="nateraw/food", top_k=5)
print("Model loaded.\n")


def normalize_key(label: str) -> str:
    return label.lower().replace(" ", "_").replace("-", "_")


def lookup_nutrition(label: str) -> dict | None:
    return nutrition_db.get(normalize_key(label))


def get_serving(label: str) -> tuple[float, str]:
    """Return (serving_grams, source) where source is 'standard' or 'default'."""
    key = normalize_key(label)
    if key in STANDARD_SERVING_G:
        return STANDARD_SERVING_G[key], "standard serving estimate"
    return 100.0, "default (100g)"


def detect_calories(image_path: str, portion_g: float | None = None) -> None:
    """Classify image and print calorie + nutrition info for top predictions."""
    if not os.path.exists(image_path):
        print(f"Error: Image not found → '{image_path}'")
        sys.exit(1)

    print(f"Analyzing: {image_path}\n")
    predictions = classifier(image_path)

    print("=" * 58)
    print(f"{'FOOD RECOGNITION & CALORIE ESTIMATION':^58}")
    print("=" * 58)

    for rank, pred in enumerate(predictions, 1):
        label      = pred["label"]
        confidence = pred["score"] * 100
        nutrition  = lookup_nutrition(label)

        # Determine portion: user-supplied > per-food standard > 100g default
        if portion_g is not None:
            serving, source = portion_g, "user-supplied"
        else:
            serving, source = get_serving(label)

        print(f"\n#{rank}  {label.replace('_', ' ').title()}  ({confidence:.1f}% confidence)")
        print("-" * 48)

        if nutrition:
            scale = serving / 100.0
            print(f"  Portion         : {serving:.0f} g  [{source}]")
            print(f"  Calories        : {nutrition['calories_per_100g'] * scale:.0f} kcal")
            print(f"  Protein         : {nutrition['protein_per_100g']  * scale:.1f} g")
            print(f"  Carbohydrates   : {nutrition['carbs_per_100g']    * scale:.1f} g")
            print(f"  Fat             : {nutrition['fat_per_100g']      * scale:.1f} g")
            print(f"  Fiber           : {nutrition['fiber_per_100g']    * scale:.1f} g")
        else:
            print(f"  ⚠  No nutrition data found for '{label}'")

    print("\n" + "=" * 58)
    print("⚠  Portion sizes are guideline estimates — the image model")
    print("   cannot measure weight from pixels. Override with:")
    print("   python test.py <image> <grams>")


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    img_path = sys.argv[1] if len(sys.argv) >= 2 else input("Enter path to food image: ").strip().strip('"')

    portion = None
    if len(sys.argv) >= 3:
        try:
            portion = float(sys.argv[2])
        except ValueError:
            print("Warning: Invalid portion size — using standard serving estimate.")

    detect_calories(img_path, portion)
