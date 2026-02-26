/**
 * NutriVision – script.js
 * ─────────────────────────────────────────────────────────────────────────
 * Handles:
 *  • Drag-and-drop & click-to-browse image upload
 *  • Image preview
 *  • "Analyze Food" button: POST image to Flask backend (app.py)
 *    Falls back to mock data if the server is unreachable
 *  • Results rendering with animated progress bars and health badge
 *  • Daily intake summary tracker (session-level)
 *  • Toast notifications for errors / info
 * ─────────────────────────────────────────────────────────────────────────
 */

'use strict';

/* ── CONFIG ──────────────────────────────────────────────────────────────
   Backend is app.py running on port 5000.
   Set MOCK_MODE: true here if you want to test the UI without the server.
   ─────────────────────────────────────────────────────────────────────── */
const CONFIG = {
  /** Flask backend endpoint (start app.py first) */
  BACKEND_URL: 'http://127.0.0.1:5000/analyze',

  /** Accepted image MIME types */
  ACCEPTED_TYPES: ['image/jpeg', 'image/png', 'image/webp'],

  /** Max upload size — 10 MB */
  MAX_SIZE_BYTES: 10 * 1024 * 1024,

  /**
   * MOCK_MODE = false → sends image to classification_model.h5 via app.py
   * MOCK_MODE = true  → uses demo data (no server needed)
   * Falls back to mock automatically if the API call fails.
   */
  MOCK_MODE: false,

  /** Health thresholds (per serving) */
  GOOD_CAL: 400,
  GOOD_FAT: 20,

  /** Daily recommended values for progress bar percentages */
  DAILY_GOALS: { calories: 2000, protein: 50, fat: 70, carbs: 300, fiber: 28 },
};

/* ── MOCK DATA (fallback only) ────────────────────────────────────────── */
const MOCK_RESULTS = [
  {
    food_name: 'Caesar Salad', confidence: 0.91, serving_g: 200,
    serving_source: 'standard serving estimate',
    calories: 184, protein: 9.4, fat: 13.2, carbs: 8.6, fiber: 2.1
  },
  {
    food_name: 'Pizza', confidence: 0.87, serving_g: 200,
    serving_source: 'standard serving estimate',
    calories: 530, protein: 22, fat: 21, carbs: 64, fiber: 2.8
  },
  {
    food_name: 'Grilled Salmon', confidence: 0.94, serving_g: 180,
    serving_source: 'standard serving estimate',
    calories: 367, protein: 40, fat: 22, carbs: 0, fiber: 0
  },
];
const getMockResult = () => MOCK_RESULTS[Math.floor(Math.random() * MOCK_RESULTS.length)];

/* ── DOM REFERENCES ───────────────────────────────────────────────────── */
const dom = {
  dropZone: document.getElementById('drop-zone'),
  dropPrompt: document.getElementById('drop-prompt'),
  fileInput: document.getElementById('file-input'),
  browseBtn: document.getElementById('browse-btn'),
  previewContainer: document.getElementById('preview-container'),
  previewImg: document.getElementById('preview-img'),
  changeImgBtn: document.getElementById('change-img-btn'),
  analyzeBtn: document.getElementById('analyze-btn'),
  analyzeBtnText: document.getElementById('analyze-btn-text'),
  analyzeSpinner: document.getElementById('analyze-spinner'),
  resultsSection: document.getElementById('results-section'),
  resultImg: document.getElementById('result-img'),
  resultFoodName: document.getElementById('result-food-name'),
  healthBadge: document.getElementById('health-badge'),
  resultConfidence: document.getElementById('result-confidence'),
  resultServing: document.getElementById('result-serving'),
  resetBtn: document.getElementById('reset-btn'),
  valCalories: document.getElementById('val-calories'),
  valProtein: document.getElementById('val-protein'),
  valFat: document.getElementById('val-fat'),
  valCarbs: document.getElementById('val-carbs'),
  valFiber: document.getElementById('val-fiber'),
  barCalories: document.getElementById('bar-calories'),
  barProtein: document.getElementById('bar-protein'),
  barFat: document.getElementById('bar-fat'),
  barCarbs: document.getElementById('bar-carbs'),
  barFiber: document.getElementById('bar-fiber'),
  dailyCalories: document.getElementById('daily-calories'),
  dailyProtein: document.getElementById('daily-protein'),
  dailyFat: document.getElementById('daily-fat'),
  dailyMeals: document.getElementById('daily-meals'),
  dailyBarCal: document.getElementById('daily-bar-cal'),
  dailyBarPro: document.getElementById('daily-bar-pro'),
  dailyBarFat: document.getElementById('daily-bar-fat'),
  dailyCalPct: document.getElementById('daily-cal-pct'),
  dailyProPct: document.getElementById('daily-pro-pct'),
  dailyFatPct: document.getElementById('daily-fat-pct'),
  toast: document.getElementById('toast'),
  toastMsg: document.getElementById('toast-msg'),
};

/* ── STATE ────────────────────────────────────────────────────────────── */
const state = {
  selectedFile: null,
  previewURL: null,
  daily: { calories: 0, protein: 0, fat: 0, meals: 0 },
};
let toastTimer = null;

/* ── FILE SELECTION ───────────────────────────────────────────────────── */

function handleFileSelect(file) {
  if (!file) return;
  if (!CONFIG.ACCEPTED_TYPES.includes(file.type)) {
    showToast('⚠️ Please upload a JPG, PNG, or WEBP image.'); return;
  }
  if (file.size > CONFIG.MAX_SIZE_BYTES) {
    showToast('⚠️ File is too large. Max size is 10 MB.'); return;
  }
  if (state.previewURL) URL.revokeObjectURL(state.previewURL);
  state.selectedFile = file;
  state.previewURL = URL.createObjectURL(file);
  showPreview(state.previewURL);
}

function showPreview(url) {
  dom.previewImg.src = url;
  dom.dropPrompt.hidden = true;
  dom.previewContainer.hidden = false;
  dom.analyzeBtn.disabled = false;
}

function resetDropZone() {
  dom.dropPrompt.hidden = false;
  dom.previewContainer.hidden = true;
  dom.previewImg.src = '';
  dom.analyzeBtn.disabled = true;
  state.selectedFile = null;
  if (state.previewURL) { URL.revokeObjectURL(state.previewURL); state.previewURL = null; }
  dom.fileInput.value = '';
}

dom.dropZone.addEventListener('click', e => { if (!e.target.closest('.btn')) dom.fileInput.click(); });
dom.dropZone.addEventListener('keydown', e => {
  if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); dom.fileInput.click(); }
});
dom.browseBtn.addEventListener('click', e => { e.stopPropagation(); dom.fileInput.click(); });
dom.fileInput.addEventListener('change', () => { if (dom.fileInput.files.length) handleFileSelect(dom.fileInput.files[0]); });
dom.changeImgBtn.addEventListener('click', e => { e.stopPropagation(); resetDropZone(); });

/* ── DRAG AND DROP ────────────────────────────────────────────────────── */

dom.dropZone.addEventListener('dragenter', e => { e.preventDefault(); dom.dropZone.classList.add('drop-zone--active'); });
dom.dropZone.addEventListener('dragover', e => { e.preventDefault(); dom.dropZone.classList.add('drop-zone--active'); });
dom.dropZone.addEventListener('dragleave', e => {
  if (!dom.dropZone.contains(e.relatedTarget)) dom.dropZone.classList.remove('drop-zone--active');
});
dom.dropZone.addEventListener('drop', e => {
  e.preventDefault();
  dom.dropZone.classList.remove('drop-zone--active');
  handleFileSelect(e.dataTransfer.files[0]);
});

/* ── ANALYZE ──────────────────────────────────────────────────────────── */

dom.analyzeBtn.addEventListener('click', analyzeFood);

async function analyzeFood() {
  if (!state.selectedFile) return;
  setLoadingState(true);

  try {
    let result;

    if (CONFIG.MOCK_MODE) {
      await delay(1800);
      result = getMockResult();
    } else {
      /* ── POST to Flask / app.py ────────────────────────────────────── */
      const formData = new FormData();
      formData.append('image', state.selectedFile);

      const response = await fetchWithTimeout(CONFIG.BACKEND_URL, {
        method: 'POST',
        body: formData,
      }, 60_000);   // 60 s timeout (model inference can be slow on CPU)

      if (!response.ok) {
        const err = await response.json().catch(() => ({}));
        throw new Error(err.error || `HTTP ${response.status}`);
      }

      result = await response.json();
    }

    renderResults(result);

  } catch (err) {
    console.warn('Backend error — falling back to mock data:', err.message);
    renderResults(getMockResult());
    showToast(`⚠️ Backend error: ${err.message}. Showing demo data.`, 5000);
  } finally {
    setLoadingState(false);
  }
}

function setLoadingState(isLoading) {
  dom.analyzeBtn.disabled = isLoading;
  dom.analyzeBtnText.textContent = isLoading ? 'Analyzing…' : 'Analyze Food';
  dom.analyzeSpinner.hidden = !isLoading;
  isLoading
    ? dom.analyzeBtn.setAttribute('aria-busy', 'true')
    : dom.analyzeBtn.removeAttribute('aria-busy');
}

/* ── RENDER RESULTS ───────────────────────────────────────────────────── */

function renderResults(data) {
  const { not_detected, food_name, confidence, serving_g, serving_source,
    calories, protein, fat, carbs, fiber, health_status } = data;

  // ── NOT DETECTED ─────────────────────────────────────────────
  // Confidence was below 50% — render a rejection card instead.
  if (not_detected) {
    dom.resultImg.src = state.previewURL || dom.previewImg.src;
    dom.resultImg.alt = 'Non-food image';
    dom.resultFoodName.textContent = '⚠️ Not Detected';
    dom.resultConfidence.textContent =
      `Model confidence: ${(confidence * 100).toFixed(1)}% (below 50% threshold)`;
    dom.resultServing.textContent = '';

    // Health badge → show rejection status
    dom.healthBadge.textContent = '❌ ' + (health_status || 'Invalid Image – Please upload a food image');
    dom.healthBadge.className = 'health-badge health-badge--rejected';

    // Clear all macro values and bars
    dom.valCalories.textContent = '—'; dom.valProtein.textContent = '—';
    dom.valFat.textContent = '—'; dom.valCarbs.textContent = '—';
    dom.valFiber.textContent = '—';
    ['barCalories', 'barProtein', 'barFat', 'barCarbs', 'barFiber'].forEach(id => {
      dom[id].style.width = '0%';
    });

    dom.resultsSection.hidden = false;
    dom.resultsSection.scrollIntoView({ behavior: 'smooth', block: 'start' });
    return;   // skip nutrition lookup and daily tracker
  }

  // ── VALID FOOD DETECTED ───────────────────────────────────────

  dom.resultImg.src = state.previewURL || dom.previewImg.src;
  dom.resultImg.alt = `Analyzed food: ${food_name}`;
  dom.resultFoodName.textContent = food_name;
  dom.resultConfidence.textContent = `Model confidence: ${(confidence * 100).toFixed(1)}%`;
  dom.resultServing.textContent = `Portion: ${serving_g} g  ·  ${serving_source}`;

  dom.valCalories.textContent = `${Math.round(calories)} kcal`;
  dom.valProtein.textContent = `${protein.toFixed(1)} g`;
  dom.valFat.textContent = `${fat.toFixed(1)} g`;
  dom.valCarbs.textContent = `${(carbs || 0).toFixed(1)} g`;
  dom.valFiber.textContent = `${(fiber || 0).toFixed(1)} g`;

  const isHealthy = calories < CONFIG.GOOD_CAL && fat < CONFIG.GOOD_FAT;
  dom.healthBadge.textContent = isHealthy ? '✅ Good for Health' : '⚠️ High Calorie – Limit Intake';
  dom.healthBadge.className = `health-badge health-badge--${isHealthy ? 'good' : 'bad'}`;

  const goals = CONFIG.DAILY_GOALS;
  requestAnimationFrame(() => {
    setTimeout(() => {
      animateBar(dom.barCalories, calories, goals.calories);
      animateBar(dom.barProtein, protein, goals.protein);
      animateBar(dom.barFat, fat, goals.fat);
      animateBar(dom.barCarbs, carbs || 0, goals.carbs);
      animateBar(dom.barFiber, fiber || 0, goals.fiber);
    }, 200);
  });

  dom.resultsSection.hidden = false;
  dom.resultsSection.scrollIntoView({ behavior: 'smooth', block: 'start' });
  updateDailySummary(calories, protein, fat);
}

function animateBar(el, value, goal) {
  el.style.width = `${Math.min((value / goal) * 100, 100).toFixed(1)}%`;
}

/* ── DAILY SUMMARY ────────────────────────────────────────────────────── */

function updateDailySummary(calories, protein, fat) {
  const d = state.daily;
  d.calories += calories; d.protein += protein; d.fat += fat; d.meals += 1;

  dom.dailyCalories.textContent = `${Math.round(d.calories)} kcal`;
  dom.dailyProtein.textContent = `${d.protein.toFixed(1)} g`;
  dom.dailyFat.textContent = `${d.fat.toFixed(1)} g`;
  dom.dailyMeals.textContent = d.meals;

  const g = CONFIG.DAILY_GOALS;
  const cp = clamp((d.calories / g.calories) * 100, 0, 100);
  const pp = clamp((d.protein / g.protein) * 100, 0, 100);
  const fp = clamp((d.fat / g.fat) * 100, 0, 100);

  dom.dailyBarCal.style.width = `${cp.toFixed(1)}%`;
  dom.dailyBarPro.style.width = `${pp.toFixed(1)}%`;
  dom.dailyBarFat.style.width = `${fp.toFixed(1)}%`;
  dom.dailyCalPct.textContent = `${Math.round(cp)}%`;
  dom.dailyProPct.textContent = `${Math.round(pp)}%`;
  dom.dailyFatPct.textContent = `${Math.round(fp)}%`;
}

/* ── RESET ────────────────────────────────────────────────────────────── */

dom.resetBtn.addEventListener('click', () => {
  dom.resultsSection.hidden = true;
  resetDropZone();
  document.getElementById('upload-section').scrollIntoView({ behavior: 'smooth', block: 'start' });
});

/* ── TOAST ────────────────────────────────────────────────────────────── */

function showToast(message, duration = 3000) {
  if (toastTimer) clearTimeout(toastTimer);
  dom.toastMsg.textContent = message;
  dom.toast.hidden = false;
  toastTimer = setTimeout(() => { dom.toast.hidden = true; }, duration);
}

/* ── UTILITIES ────────────────────────────────────────────────────────── */

const delay = ms => new Promise(r => setTimeout(r, ms));
const clamp = (v, min, max) => Math.min(Math.max(v, min), max);

async function fetchWithTimeout(url, options, ms) {
  const ctrl = new AbortController();
  const id = setTimeout(() => ctrl.abort(), ms);
  try { return await fetch(url, { ...options, signal: ctrl.signal }); }
  finally { clearTimeout(id); }
}
