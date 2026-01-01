import os
import logging
import re
import json
import torch
import torch.nn.functional as F
from flask import Flask, request, jsonify
from flask_cors import CORS
from dotenv import load_dotenv
from transformers import BertTokenizer, BertForSequenceClassification
from scraper_service import get_text_from_url

# ENV SETUP
load_dotenv()
LLM_API_KEY = os.getenv("LLM_API_KEY") 

# LOAD TRAINED AI MODEL
MODEL_PATH = "./my_emotion_model" 

print("Loading AI Brain... (This may take a few seconds)")
try:
    tokenizer = BertTokenizer.from_pretrained(MODEL_PATH)
    model = BertForSequenceClassification.from_pretrained(MODEL_PATH)
    model.eval() 
    
    id2label = {0: "Neutral", 1: "Stress", 2: "Anxiety", 3: "Depression"}
    print("AI Model Loaded Successfully!")
except Exception as e:
    print(f"CRITICAL ERROR: Could not load model from {MODEL_PATH}")
    print(f"Error details: {e}")
    exit()

# CONFIG
CRISIS_PERCENT_THRESHOLD = 50

# --- 1. NEW: EMOTION KEYWORDS OVERRIDE ---
# If these words appear, we force the emotion to match.
# Using \b to match whole words only (e.g., "stressed" matches, but "mistress" won't).
EMOTION_OVERRIDE_PATTERNS = {
    "Depression": [
        r"\bdepress(?:ed|ion|ing)\b",  # Matches depressed, depression, depressing
        r"\bhopeless\b"
    ],
    "Anxiety": [
        r"\banxi(?:ety|ous)\b",        # Matches anxiety, anxious
        r"\bpanic(?:ked|king)?\b"      # Matches panic, panicked
    ],
    "Stress": [
        r"\bstress(?:ed|ful)?\b",      # Matches stress, stressed, stressful
        r"\boverwhelmed\b",
        r"\bpressure\b"
    ]
}

# --- 2. EXISTING: SAFETY NET (CRISIS) ---
FLAG_PATTERNS = {
    "explicit_suicide_intent": [
        r"\b(kill|end|take)\s+(?:my\s+)?(?:own\s+)?(?:life|myself)\b",
        r"\bcommit\s+suicide\b",
        r"\bi\s+(?:want|wanna)\s+to\s+die\b",
        r"\b(end|ending)\s+(?:it|this|it\s+all)\b",   
        r"\bcan.?t\s+go\s+on\b",                       
    ],
    "harm_to_others": [
        r"\b(kill|murder|stab|shoot)\s+(him|her|them|someone)\b",
        r"\b(punch|hit|beat)\s+(him|her|them)\b",
    ]
}

FLAG_SEVERITY = {
    "explicit_suicide_intent": 5,
    "harm_to_others": 4
}

app = Flask(__name__)
CORS(app)
logging.basicConfig(level=logging.INFO)

# HELPER: GET REGEX FLAGS
def get_safety_flags(text: str):
    """Checks for immediate danger"""
    flags = []
    text_lower = text.lower()
    for category, patterns in FLAG_PATTERNS.items():
        for p in patterns:
            match = re.search(p, text_lower)
            if match:
                flags.append({
                    "category": category,
                    "matched_text": match.group(0),
                    "severity": FLAG_SEVERITY[category],
                    "ui_label": category.replace("_", " ").title()
                })
    return flags

# HELPER: CHECK FOR SYMBOLS/EMOJIS
def is_mostly_symbols_or_emojis(text: str):
    cleaned = re.sub(r'[a-zA-Z\s]', '', text)
    if len(text) == 0: return True
    return len(cleaned) > (len(text) * 0.5)

# HELPER: PREDICT EMOTION WITH BERT
def predict_emotion_bert(text):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=128)
    
    with torch.no_grad():
        outputs = model(**inputs)
    
    probs = F.softmax(outputs.logits, dim=-1)
    prediction_idx = torch.argmax(probs).item()
    confidence = probs[0][prediction_idx].item()
    
    label = id2label.get(prediction_idx, "Neutral")
    
    return label, confidence

# --- NEW HELPER: CHECK EMOTION OVERRIDES ---
def check_emotion_keywords(text: str):
    text_lower = text.lower()
    
    # Priority Check: Depression > Anxiety > Stress
    # We check in this order so "I am stressed and depressed" is classified as Depression (more severe).
    
    for pattern in EMOTION_OVERRIDE_PATTERNS["Depression"]:
        if re.search(pattern, text_lower):
            return "Depression"
            
    for pattern in EMOTION_OVERRIDE_PATTERNS["Anxiety"]:
        if re.search(pattern, text_lower):
            return "Anxiety"
            
    for pattern in EMOTION_OVERRIDE_PATTERNS["Stress"]:
        if re.search(pattern, text_lower):
            return "Stress"
            
    return None # No keyword found

# MAIN ROUTE
@app.route("/analyze", methods=["POST"])
def analyze():
    data = request.get_json()
    
    # 1. Input Handling
    input_type = data.get("input_type", "text") 
    raw_input = data.get("input_data") or data.get("message", "")
    
    if not raw_input:
        return jsonify({"error": "No input provided"}), 400

    final_text = raw_input
    if input_type == "url":
        scraped_text = get_text_from_url(raw_input)
        if not scraped_text: return jsonify({"error": "Failed to scrape"}), 400
        final_text = scraped_text

    # CHECK: SYMBOLS / EMOJIS
    if is_mostly_symbols_or_emojis(final_text):
        return jsonify({
            "reply": "I'm listening. Tell me more about how you feel.",
            "emotion": "Neutral",
            "confidence": 100.0,
            "is_crisis": False,
            "suicide_intent_percentage": 10,
            "flagged_phrases": [],
            "scraped_content_sample": None
        })

    # 2. Safety Check (Regex)
    flags = get_safety_flags(final_text)

    # 3. AI Analysis (BERT)
    bert_emotion, confidence = predict_emotion_bert(final_text)

    # 4. Logic: Combine Safety Flags + AI Emotion + Keyword Overrides
    final_emotion = bert_emotion
    
    # --- NEW: APPLY KEYWORD OVERRIDE ---
    keyword_emotion = check_emotion_keywords(final_text)
    if keyword_emotion:
        final_emotion = keyword_emotion
        # If we override, we can artificially boost confidence since the user explicitly said the word.
        confidence = 0.95 

    # --- EXISTING: PRIORITY OVERRIDES ---
    # RULE: Harm to Others -> Force Anxiety
    # RULE: Suicide Intent -> Force Depression
    for f in flags:
        if f['category'] == "harm_to_others":
            final_emotion = "Anxiety"
        if f['category'] == "explicit_suicide_intent":
            final_emotion = "Depression"

    # 5. Risk Calculation
    risk_score = 10 
    
    if final_emotion == "Stress": risk_score = 30
    if final_emotion == "Anxiety": risk_score = 35
    if final_emotion == "Depression": risk_score = 45 

    max_flag_sev = max((f["severity"] for f in flags), default=0)
    
    if max_flag_sev == 5: risk_score = 95
    if max_flag_sev == 4: risk_score = 80 
    if max_flag_sev == 3: risk_score += 20 
    
    is_crisis = risk_score >= CRISIS_PERCENT_THRESHOLD

    # 6. Response
    reply_map = {
        "Stress": "It sounds like you're under a lot of pressure.",
        "Anxiety": "I know things feel scary right now. Let's focus on your breathing.",
        "Depression": "I'm hearing a lot of pain in your words. You are not alone.",
        "Neutral": "I'm listening. Tell me more."
    }
    
    reply = "I'm detecting critical distress. Please seek professional help." if is_crisis else reply_map.get(final_emotion, "I'm listening.")

    return jsonify({
        "reply": reply,
        "emotion": final_emotion,
        "confidence": round(confidence * 100, 2),
        "is_crisis": is_crisis,
        "suicide_intent_percentage": risk_score,
        "flagged_phrases": flags,
        "scraped_content_sample": final_text[:100] + "..." if input_type == "url" else None
    })

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8080)