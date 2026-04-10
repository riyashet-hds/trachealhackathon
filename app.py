from flask import Flask, request, jsonify
from flask_cors import CORS
import requests
import json
import os

app = Flask(__name__)
CORS(app)

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
DEEPSEEK_API_KEY = os.environ.get("DEEPSEEK_API_KEY", "")

GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/gemini-1.5-flash:generateContent"
DEEPSEEK_URL = "https://api.deepseek.com/v1/chat/completions"

SYSTEM_PROMPT = """You are a clinical AI assistant specialising in post-discharge care and readmission prevention.

Analyse the discharge notes and output ONLY valid JSON in this exact format:
{
  "summary": "Clinical summary in 2-3 sentences covering diagnosis, key concerns, and discharge plan",
  "risk_score": <integer 0-100 representing 30-day readmission risk>,
  "risk_level": "<high|medium|low>",
  "risk_factors": [
    "Factor 1 (clinical or social)",
    "Factor 2",
    "Factor 3"
  ],
  "barriers": [
    {
      "type": "<medication|transport|literacy|social|clinical>",
      "description": "Specific barrier identified from notes"
    }
  ],
  "interventions": [
    {
      "priority": "<urgent|standard>",
      "action": "Specific proactive action to take NOW, not a reminder to book",
      "rationale": "Why this addresses a root cause of readmission risk"
    }
  ],
  "symptom_checks": [
    "Specific symptom question to ask patient in day-3 check-in call",
    "Another symptom check question",
    "Another symptom check question"
  ],
  "escalation_triggers": [
    "Clinical sign or symptom that should trigger immediate escalation to clinical review"
  ]
}

Risk scoring guidance:
- High (70-100): multiple chronic conditions, prior readmission, complex medication regimen, social barriers, unclear discharge instructions
- Medium (40-69): single chronic condition, moderate complexity, some social support
- Low (0-39): first admission, simple regimen, strong social support, clear instructions

CRITICAL: Interventions must address ROOT CAUSES, not surface symptoms. Do not say 'remind patient to book appointment'. Instead say things like:
- 'Initiate same-day care navigation call to assess transport and financial barriers to follow-up'
- 'Arrange home visit by community health worker within 72 hours given no documented social support'
- 'Conduct structured teach-back session on insulin technique before discharge is finalised'
- 'Flag to pharmacist for medication reconciliation — 5+ drug regimen with high non-adherence risk'

Do not include any text outside the JSON. Do not use markdown code blocks."""


def call_gemini(note):
    url = f"{GEMINI_URL}?key={GEMINI_API_KEY}"
    response = requests.post(
        url,
        headers={"Content-Type": "application/json"},
        json={
            "contents": [{"parts": [{"text": SYSTEM_PROMPT + "\n\nDischarge notes:\n" + note}]}],
            "generationConfig": {"temperature": 0.3, "maxOutputTokens": 1024}
        },
        timeout=30
    )
    result = response.json()
    raw = result["candidates"][0]["content"]["parts"][0]["text"]
    raw = raw.replace("```json", "").replace("```", "").strip()
    return json.loads(raw)


def call_deepseek(note):
    response = requests.post(
        DEEPSEEK_URL,
        headers={"Authorization": f"Bearer {DEEPSEEK_API_KEY}", "Content-Type": "application/json"},
        json={
            "model": "deepseek-chat",
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": note}
            ],
            "temperature": 0.3
        },
        timeout=30
    )
    result = response.json()
    raw = result["choices"][0]["message"]["content"]
    raw = raw.replace("```json", "").replace("```", "").strip()
    return json.loads(raw)


MOCK_RESPONSE = {
    "summary": (
        "67-year-old male with 10-year history of type 2 diabetes presenting with right foot "
        "wound infection and suboptimal glycaemic control (fasting BG 8.9 mmol/L). New incidental "
        "finding of irregular cardiac rhythm requires urgent cardiology review. Discharge plan "
        "involves 4 specialist follow-ups and a complex 5-drug regimen."
    ),
    "risk_score": 78,
    "risk_level": "high",
    "risk_factors": [
        "Complex polypharmacy (5 drugs including new antibiotic — high non-adherence risk)",
        "New cardiac arrhythmia diagnosis requiring urgent cardiology review — no prior cardiac history",
        "Active wound infection in diabetic patient — high risk of rapid deterioration",
        "No documented social support or transport arrangements in discharge notes",
        "Multiple simultaneous specialist referrals with no designated care coordinator"
    ],
    "barriers": [
        {
            "type": "clinical",
            "description": "New irregular cardiac rhythm detected during admission — patient has no prior cardiac history and no understanding of significance or urgency"
        },
        {
            "type": "medication",
            "description": "5-drug regimen introduced simultaneously including new antibiotic; high complexity increases non-adherence probability, especially in elderly patient"
        },
        {
            "type": "literacy",
            "description": "Discharge notes do not document that patient or caregiver understood wound care instructions or blood glucose monitoring technique"
        },
        {
            "type": "social",
            "description": "No social support or transport documented — patient may be unable to attend wound care clinic in 3 days independently"
        }
    ],
    "interventions": [
        {
            "priority": "urgent",
            "action": "Initiate same-day care navigation call to assess transport and social support. If barriers present, arrange community health worker home visit within 72 hours for wound assessment and medication review.",
            "rationale": "Wound infection in a diabetic patient deteriorates rapidly. A 3-day clinic appointment that the patient cannot reach is not a care plan — it is a readmission waiting to happen."
        },
        {
            "priority": "urgent",
            "action": "Fast-track cardiology referral for new arrhythmia — do not wait for routine queue. Flag as 'new diagnosis, no prior cardiac follow-up' to request expedited slot within 7 days.",
            "rationale": "New cardiac arrhythmia in a diabetic patient with uncontrolled glucose is a serious risk factor. A pending referral letter is not equivalent to clinical action."
        },
        {
            "priority": "standard",
            "action": "Conduct structured pharmacist-led teach-back session before patient leaves ward. Confirm patient can correctly name each medication, its purpose, and timing. Simplify schedule if possible.",
            "rationale": "5-drug regimen with a new antibiotic is a known non-adherence risk. Verbal instructions at discharge are retained poorly. Teach-back is the evidence-based method to confirm understanding."
        },
        {
            "priority": "standard",
            "action": "Enrol patient in 14-day conversational symptom monitoring protocol. Daily automated check-in via SMS: wound status, blood glucose reading, medication adherence, breathlessness or palpitations.",
            "rationale": "Cardiac and wound deterioration can be clinically silent until crisis. Daily symptom data allows early escalation — not detection at the 30-day readmission threshold."
        }
    ],
    "symptom_checks": [
        "How is your foot wound today? Has the redness spread, or is there any new discharge or smell?",
        "Have you taken all your medications today, including the antibiotic? Have you had any side effects — nausea, rash, or stomach pain?",
        "Have you had any new symptoms — chest fluttering, shortness of breath, or dizziness — since discharge?",
        "What was your fasting blood glucose reading this morning? Was it above 10?"
    ],
    "escalation_triggers": [
        "Patient reports chest palpitations, shortness of breath, or dizziness → immediate GP/ED referral for cardiac evaluation",
        "Wound redness has spread beyond original margins or new pus reported → same-day wound clinic or ED assessment",
        "Fasting blood glucose > 15 mmol/L on two consecutive days → urgent endocrinology phone consultation",
        "Patient has not taken medications for 2+ consecutive days → care coordinator outreach within 24 hours"
    ]
}


@app.route('/generate', methods=['POST'])
def generate():
    data = request.get_json()
    note = data.get('note', '')

    if not note:
        return jsonify({"error": "Please enter doctor's notes"}), 400

    result = None
    source = None

    if GEMINI_API_KEY:
        try:
            result = call_gemini(note)
            source = "gemini"
        except Exception as e:
            print(f"Gemini failed: {e}")

    if result is None and DEEPSEEK_API_KEY:
        try:
            result = call_deepseek(note)
            source = "deepseek"
        except Exception as e:
            print(f"DeepSeek failed: {e}")

    if result is None:
        result = MOCK_RESPONSE
        source = "mock"

    result["source"] = source
    result["success"] = True
    return jsonify(result)


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
