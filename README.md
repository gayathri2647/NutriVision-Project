# 🥗 NutriVision – AI Food Recognition & Nutrition Analyzer

Upload a food photo and instantly get calorie + macro-nutrient estimates — powered by a Vision Transformer (ViT) fine-tuned on **Food-101** and a local nutritional database covering all 101 categories.

---

## ✨ Features

- 🖼️ **Drag-and-drop web UI** — upload, preview, and analyze food images in the browser
- 🤖 **AI classification** — ViT model (`nateraw/food`) identifies food with top-5 predictions
- 📊 **Animated nutrition cards** — calories, protein, fat, carbs, fiber with progress bars
- 🏷️ **Health badge** — "Good for Health" or "High Calorie – Limit Intake" based on thresholds
- 📅 **Daily intake tracker** — session-level running totals vs. daily goals
- 🐍 **CLI mode** — run analysis directly from the terminal without a browser
- 🔌 **Backend-ready** — frontend connects to Flask / FastAPI with one config change

---

## How It Works

```
Image → ViT Classifier (nateraw/food) → Food Label → Nutritional DB Lookup → Report
```

1. **Classification** — `nateraw/food` identifies the food and returns top-5 predictions with confidence scores.
2. **Nutrition Lookup** — The detected label is matched against `nutritional_database.json` (101 foods, USDA-sourced data).
3. **Portion Scaling** — Calories and macros are scaled to a realistic serving size (guideline-based or user-supplied).
4. **Health Rating** — If `calories < 400 kcal` **and** `fat < 20 g`, a green *Good for Health* badge is shown; otherwise a red *High Calorie – Limit Intake* badge.

---

## Project Structure

```
NutriVision/
├── index.html                # Frontend web app (main entry point)
├── style.css                 # Health-themed stylesheet (green / white / orange)
├── script.js                 # Upload logic, API fetch, results rendering, daily tracker
├── test.py                   # CLI analysis script
├── nutritional_database.json # Calorie & macro data for 101 foods (USDA)
├── config.json               # Model configuration metadata
└── README.md
```

---

## 🖥️ Web App (Recommended)

### 1. Open in browser

Just double-click `index.html` — no build step needed.

The app ships in **mock mode** by default, so you can explore the full UI without a backend:

1. Drag a food photo into the upload zone (or click *Browse Files*)
2. Click **Analyze Food**
3. View the nutrition card, health badge, and animated progress bars

### 2. Connect to Python backend

When your backend is running, edit two lines in `script.js`:

```js
CONFIG.MOCK_MODE   = false;
CONFIG.BACKEND_URL = 'http://127.0.0.1:5000/analyze'; // Flask (or 8000 for FastAPI)
```

**Expected API contract — `POST /analyze`**

- **Request:** `multipart/form-data` with field `image`
- **Response:** JSON

```json
{
  "food_name":      "Pizza",
  "confidence":     0.87,
  "serving_g":      200,
  "serving_source": "standard serving estimate",
  "calories":       530,
  "protein":        22,
  "fat":            21,
  "carbs":          64,
  "fiber":          2.8
}
```

**Minimal Flask example:**

```python
from flask import Flask, request, jsonify
from flask_cors import CORS

app = Flask(__name__)
CORS(app)  # required for browser requests from a local file

@app.route('/analyze', methods=['POST'])
def analyze():
    image = request.files['image']
    # Run your classifier here (see test.py for reference)
    return jsonify({ "food_name": "Pizza", "confidence": 0.87, ... })
```

Install CORS support: `pip install flask-cors`

---

## 🖥️ CLI (Terminal)

### 1. Install dependencies

```bash
pip install "torch>=2.4" torchvision transformers pillow --index-url https://download.pytorch.org/whl/cpu
```

> **Note:** The model (~350 MB) is downloaded from Hugging Face on first run and cached automatically.

### 2. Run

```bash
# Auto portion estimate (guideline serving size per food type)
python test.py path/to/food_image.jpg

# Override with your own portion size in grams
python test.py path/to/food_image.jpg 350

# Interactive mode (prompts for image path)
python test.py
```

### Sample Output

```
Analyzing: pizza.jpg

==========================================================
          FOOD RECOGNITION & CALORIE ESTIMATION
==========================================================

#1  Pizza  (94.3% confidence)
------------------------------------------------
  Portion         : 200 g  [standard serving estimate]
  Calories        : 500 kcal
  Protein         : 24.0 g
  Carbohydrates   : 60.0 g
  Fat             : 20.0 g
  Fiber           : 4.0 g

⚠  Portion sizes are guideline estimates — the image model
   cannot measure weight from pixels. Override with:
   python test.py <image> <grams>
```

---

## Supported Foods (101 categories)

Apple Pie · Baby Back Ribs · Baklava · Beef Carpaccio · Beef Tartare · Beet Salad · Beignets · Bibimbap · Bread Pudding · Breakfast Burrito · Bruschetta · Caesar Salad · Cannoli · Caprese Salad · Cappuccino · Carrot Cake · Ceviche · Cheesecake · Cheese Plate · Chicken Curry · Chicken Quesadilla · Chicken Wings · Chocolate Cake · Chocolate Mousse · Churros · Clam Chowder · Club Sandwich · Crab Cakes · Crème Brûlée · Croque Madame · Cupcakes · Deviled Eggs · Donuts · Dumplings · Eggs Benedict · Escargots · Falafel · Filet Mignon · Fish & Chips · Foie Gras · French Fries · French Onion Soup · French Toast · Fried Calamari · Fried Rice · Frozen Yogurt · Garlic Bread · Gnocchi · Greek Salad · Grilled Cheese Sandwich · Grilled Salmon · Guacamole · Gyoza · Hamburger · Hot & Sour Soup · Hot Dog · Huevos Rancheros · Hummus · Ice Cream · Lasagna · Lobster Bisque · Lobster Roll · Mac & Cheese · Macarons · Miso Soup · Mussels · Nachos · Omelette · Onion Rings · Oysters · Pad Thai · Paella · Pancakes · Panna Cotta · Peking Duck · Pho · Pizza · Pork Chop · Poutine · Prime Rib · Pulled Pork Sandwich · Ramen · Ravioli · Red Velvet Cake · Risotto · Samosa · Sashimi · Scallops · Seaweed Salad · Shrimp & Grits · Spaghetti Bolognese · Spaghetti Carbonara · Spring Rolls · Steak · Strawberry Shortcake · Sushi · Tacos · Takoyaki · Tiramisu · Tuna Tartare · Waffles

---

## Limitations

| Limitation | Detail |
|---|---|
| **Portion size** | The model cannot estimate weight from a photo. Guideline serving sizes are used as a smart default. |
| **Multi-food images** | Only the dominant food is reported per run. |
| **Accuracy** | Calorie values are approximate; not a substitute for clinical dietary advice. |
| **Out-of-scope foods** | Only the 101 Food-101 categories are supported. |
| **CPU inference** | The installed PyTorch build is CPU-only; inference is slower than GPU. |

---

## Tech Stack

| Layer | Technology |
|---|---|
| **AI Model** | `nateraw/food` — ViT-Base fine-tuned on Food-101 (HuggingFace Transformers) |
| **Nutrition DB** | Custom JSON (USDA-sourced, 101 foods) |
| **Frontend** | Vanilla HTML · CSS · JavaScript (no framework) |
| **Backend (optional)** | Python · Flask or FastAPI |

---

## License

MIT
