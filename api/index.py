"""
TracHeal — Unified API (Vercel Serverless Function)
Team: Cache Hit Dubai | HSIL Hackathon 2026

Merges the team's four prototypes: Riya (output schema, integration, deployment)
+ Om (TF-IDF RAG) + Yang (PDF upload) + Skylar/Xu Liu (risk_drivers).
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
import requests as http_requests
import json
import logging
import os
import re
import io
import math

app = Flask(__name__)
CORS(app)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("tracheal")

# ── API Configuration ────────────────────────────────────────────────────────
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
DEEPSEEK_API_KEY = os.environ.get("DEEPSEEK_API_KEY", "")

GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent"
DEEPSEEK_URL = "https://api.deepseek.com/v1/chat/completions"

TOP_K = 3  # number of RAG chunks to retrieve
MAX_NOTE_CHARS = 50_000  # cap pasted/extracted input so the TF-IDF step stays bounded

# ── Sample Patient Records (RAG knowledge base) ──────────────────────────────
# SYNTHETIC DATA. "Ahmed Al-Rashidi" is a fictional patient invented for the
# demo; the MRN, dates, clinics, and clinicians below are fabricated. No real
# patient data is used anywhere in this repository.
SAMPLE_DOCS = {
    "Ahmed_Hospital_Discharge.txt": """[SYNTHETIC RECORD — fictional demo patient]
Patient: Ahmed Al-Rashidi | DOB: 1968-03-15 | MRN: SYNTH-00421
Discharge Date: 2025-01-10 | Ward: Cardiology, DHA Hospital Dubai

PRIMARY DIAGNOSIS: Acute decompensated heart failure (ADHF), NYHA Class III

DISCHARGE MEDICATIONS:
- Furosemide 40mg oral once daily
- Carvedilol 6.25mg twice daily (new)
- Lisinopril 10mg once daily
- Spironolactone 25mg once daily
- Aspirin 100mg once daily

FOLLOW-UP PLAN:
1. Cardiology outpatient review within 14 days — URGENT
2. GP review within 7 days for blood pressure monitoring
3. Repeat renal function (eGFR, electrolytes) within 10 days — critical given new diuretic
4. Cardiac rehabilitation referral initiated — awaiting scheduling
5. Echo repeat at 3-month cardiology appointment

NOTES: Patient counselled on fluid restriction (1.5L/day), daily weight monitoring.
Patient verbally acknowledged discharge instructions. Written Arabic summary provided.
Discharge coordinator notified for follow-up scheduling. Referral sent to Dr. Hassan (Cardiology).""",

    "Ahmed_GP_Clinic_Notes.txt": """[SYNTHETIC RECORD — fictional demo patient]
GP Clinic: Al Wasl Medical Centre | Provider: Dr. Fatima Nour
Patient: Ahmed Al-Rashidi | Date of Visit: 2025-01-18

REASON FOR VISIT: Post-discharge follow-up (heart failure admission)

NOTES: Patient presents 8 days post-discharge. Complains of persistent ankle swelling
and mild shortness of breath on exertion. Weight increased by 2.1 kg since discharge.

VITALS: BP 158/94 mmHg (elevated — target <130/80). HR 82 bpm. O2 Sat 96% room air.

ASSESSMENT:
- Fluid retention — Furosemide dose may require adjustment
- Blood pressure poorly controlled — Carvedilol uptitration pending cardiology review
- Renal function bloods ORDERED TODAY (results pending) — patient reminded it was overdue

CONCERNS: Patient has NOT yet received cardiology follow-up appointment.
Receptionist unable to confirm referral was received by Dr. Hassan's clinic.
Cardiac rehab appointment still not scheduled as of this date.

ACTIONS:
- Chased cardiology referral via phone — left voicemail, awaiting callback
- Advised patient to attend ED if weight increases >2kg further or breathlessness worsens
- Next GP review in 1 week""",

    "Ahmed_Pharmacy_Record.txt": """[SYNTHETIC RECORD — fictional demo patient]
Pharmacy: Aster Pharmacy, Jumeirah | Date: 2025-01-12
Patient: Ahmed Al-Rashidi | Insurance: DHA Basic Plan

DISPENSED:
- Furosemide 40mg x 30 tabs — collected
- Carvedilol 6.25mg x 60 tabs — collected
- Aspirin 100mg x 30 tabs — collected

NOT DISPENSED / ISSUES:
- Lisinopril 10mg: STOCK ISSUE — patient directed to return in 3 days (2025-01-15)
  NOTE: Pharmacy records show NO subsequent collection for Lisinopril as of 2025-01-20.
  Patient may be missing critical ACE-inhibitor for cardiac protection.

- Spironolactone 25mg: Insurance pre-authorisation PENDING — not dispensed.
  Pharmacy awaiting DHA approval. Patient unaware of delay.

ALLERGY FLAG: No known drug allergies on file.
INTERACTION ALERT: Combination of Lisinopril + Spironolactone requires monitoring
for hyperkalaemia — renal function review essential before co-administration.""",
}


# ── Pure-Python TF-IDF ───────────────────────────────────────────────────────
# Rewritten from Om's NumPy prototype in pure Python to fit Vercel's 50 MB
# serverless bundle limit. O(N·V) dense matrices: fine for a 3-document demo
# corpus, deliberately not a production retrieval design (see docs/ARCHITECTURE.md).

def _tokenize(text):
    return [t for t in text.lower().split() if len(t) > 2]


def tfidf_score(query, chunks):
    """TF-IDF cosine similarity without NumPy. Same algorithm as the prototype."""
    if not chunks:
        return []

    corpus = [c["chunk"] for c in chunks]
    q_tokens = _tokenize(query)
    all_docs = [_tokenize(doc) for doc in corpus]
    N = len(corpus)

    vocab = sorted(set(t for doc in all_docs for t in doc) | set(q_tokens))
    v_idx = {t: i for i, t in enumerate(vocab)}
    V = len(vocab)

    # Term frequency (normalized per document)
    tf = [[0.0] * V for _ in range(N)]
    for i, tokens in enumerate(all_docs):
        for t in tokens:
            if t in v_idx:
                tf[i][v_idx[t]] += 1
        if tokens:
            length = len(tokens)
            for j in range(V):
                tf[i][j] /= length

    # IDF
    df = [sum(1 for i in range(N) if tf[i][j] > 0) + 1 for j in range(V)]
    idf = [math.log((N + 1) / df[j]) + 1 for j in range(V)]

    # TF-IDF matrix
    tfidf = [[tf[i][j] * idf[j] for j in range(V)] for i in range(N)]

    # Query vector
    q_vec = [0.0] * V
    for t in q_tokens:
        if t in v_idx:
            q_vec[v_idx[t]] += 1
    q_vec = [q_vec[j] * idf[j] for j in range(V)]

    # Cosine similarity
    def dot(a, b):
        return sum(x * y for x, y in zip(a, b))

    def norm(a):
        return math.sqrt(sum(x * x for x in a))

    q_norm = norm(q_vec)
    scored = []
    for i, chunk_meta in enumerate(chunks):
        d_norm = norm(tfidf[i])
        denom = d_norm * q_norm
        score = dot(tfidf[i], q_vec) / denom if denom > 1e-9 else 0.0
        scored.append({**chunk_meta, "score": round(score, 4)})

    return sorted(scored, key=lambda x: x["score"], reverse=True)


def run_rag(query_text):
    """Load sample docs, chunk, score, return top-K with attribution."""
    flat_chunks = []
    doc_count = 0
    for fname, content in SAMPLE_DOCS.items():
        doc_count += 1
        name = fname.replace(".txt", "")
        paragraphs = [p.strip() for p in content.split("\n\n") if len(p.strip()) > 30]
        if not paragraphs:
            paragraphs = [content.strip()]
        for chunk in paragraphs:
            flat_chunks.append({"chunk": chunk, "source": name, "filename": fname})

    scored = tfidf_score(query_text, flat_chunks)
    top = scored[:TOP_K]

    rag_context = "\n\n---\n\n".join(
        f"[SOURCE: {c['source']}]\n{c['chunk']}" for c in top
    )
    rag_sources = [
        {
            "source": c["source"],
            "score": c["score"],
            "excerpt": c["chunk"][:220] + ("..." if len(c["chunk"]) > 220 else ""),
        }
        for c in top
    ]
    audit = {
        "documents_scanned": doc_count,
        "chunks_evaluated": len(flat_chunks),
        "chunks_used": len(top),
        "retrieval_method": "TF-IDF Cosine Similarity",
    }
    return rag_context, rag_sources, audit


# ── System Prompt ────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are a clinical AI assistant specialising in post-discharge care and readmission prevention.

You will be given discharge notes, potentially augmented with retrieved patient records from a knowledge base. Analyse everything and output ONLY valid JSON in this exact format:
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
  ],
  "risk_drivers": [
    "Risk: [Type] – Recommend [Action]"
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

For risk_drivers, analyse patient-facing barriers:
- High Jargon Score: flag complex medical terms the patient may not understand
- Cost/Logistic Concerns: expensive medications, complex schedules, transport barriers
- Psychological Barriers: fear of diagnosis, treatment anxiety, denial
- Task Complexity: too many follow-up actions risking patient overwhelm

Do not include any text outside the JSON. Do not use markdown code blocks."""


# ── LLM Calls ───────────────────────────────────────────────────────────────

def clean_json(text):
    """Remove markdown wrappers and extract JSON."""
    text = text.replace("```json", "").replace("```", "").strip()
    match = re.search(r'\{.*\}', text, re.DOTALL)
    if match:
        return match.group(0)
    return text


def call_gemini(note, rag_context=""):
    prompt_text = SYSTEM_PROMPT
    if rag_context:
        prompt_text += f"\n\nRETRIEVED PATIENT RECORDS (ranked by relevance):\n{rag_context}"
    prompt_text += f"\n\nDischarge notes:\n{note}"

    url = f"{GEMINI_URL}?key={GEMINI_API_KEY}"
    response = http_requests.post(
        url,
        headers={"Content-Type": "application/json"},
        json={
            "contents": [{"parts": [{"text": prompt_text}]}],
            "generationConfig": {"temperature": 0.3, "maxOutputTokens": 2048},
        },
        timeout=30,
    )
    result = response.json()
    # A quota error or safety block returns a body without "candidates";
    # surface that as a clear error instead of a bare KeyError.
    if "candidates" not in result or not result["candidates"]:
        reason = result.get("error", {}).get("message") or result.get("promptFeedback", "no candidates returned")
        raise RuntimeError(f"Gemini returned no candidates: {reason}")
    raw = result["candidates"][0]["content"]["parts"][0]["text"]
    return json.loads(clean_json(raw))


def call_deepseek(note, rag_context=""):
    prompt_text = note
    if rag_context:
        prompt_text = f"RETRIEVED PATIENT RECORDS:\n{rag_context}\n\nDischarge notes:\n{note}"

    response = http_requests.post(
        DEEPSEEK_URL,
        headers={
            "Authorization": f"Bearer {DEEPSEEK_API_KEY}",
            "Content-Type": "application/json",
        },
        json={
            "model": "deepseek-chat",
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt_text},
            ],
            "temperature": 0.3,
        },
        timeout=30,
    )
    result = response.json()
    if "choices" not in result or not result["choices"]:
        reason = result.get("error", {}).get("message", "no choices returned")
        raise RuntimeError(f"DeepSeek returned no choices: {reason}")
    raw = result["choices"][0]["message"]["content"]
    return json.loads(clean_json(raw))


# ── Mock Response ────────────────────────────────────────────────────────────
# Deterministic fallback for a fictional 67-year-old diabetic patient. Keeps the
# demo functional with no API keys configured; the response is labelled
# source="mock" so the caller can tell.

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
        "Multiple simultaneous specialist referrals with no designated care coordinator",
    ],
    "barriers": [
        {
            "type": "clinical",
            "description": "New irregular cardiac rhythm detected during admission — patient has no prior cardiac history and no understanding of significance or urgency",
        },
        {
            "type": "medication",
            "description": "5-drug regimen introduced simultaneously including new antibiotic; high complexity increases non-adherence probability, especially in elderly patient",
        },
        {
            "type": "literacy",
            "description": "Discharge notes do not document that patient or caregiver understood wound care instructions or blood glucose monitoring technique",
        },
        {
            "type": "social",
            "description": "No social support or transport documented — patient may be unable to attend wound care clinic in 3 days independently",
        },
    ],
    "interventions": [
        {
            "priority": "urgent",
            "action": "Initiate same-day care navigation call to assess transport and social support. If barriers present, arrange community health worker home visit within 72 hours for wound assessment and medication review.",
            "rationale": "Wound infection in a diabetic patient deteriorates rapidly. A 3-day clinic appointment that the patient cannot reach is not a care plan — it is a readmission waiting to happen.",
        },
        {
            "priority": "urgent",
            "action": "Fast-track cardiology referral for new arrhythmia — do not wait for routine queue. Flag as 'new diagnosis, no prior cardiac follow-up' to request expedited slot within 7 days.",
            "rationale": "New cardiac arrhythmia in a diabetic patient with uncontrolled glucose is a serious risk factor. A pending referral letter is not equivalent to clinical action.",
        },
        {
            "priority": "standard",
            "action": "Conduct structured pharmacist-led teach-back session before patient leaves ward. Confirm patient can correctly name each medication, its purpose, and timing. Simplify schedule if possible.",
            "rationale": "5-drug regimen with a new antibiotic is a known non-adherence risk. Verbal instructions at discharge are retained poorly. Teach-back is the evidence-based method to confirm understanding.",
        },
        {
            "priority": "standard",
            "action": "Enrol patient in 14-day conversational symptom monitoring protocol. Daily automated check-in via SMS: wound status, blood glucose reading, medication adherence, breathlessness or palpitations.",
            "rationale": "Cardiac and wound deterioration can be clinically silent until crisis. Daily symptom data allows early escalation — not detection at the 30-day readmission threshold.",
        },
    ],
    "symptom_checks": [
        "How is your foot wound today? Has the redness spread, or is there any new discharge or smell?",
        "Have you taken all your medications today, including the antibiotic? Have you had any side effects — nausea, rash, or stomach pain?",
        "Have you had any new symptoms — chest fluttering, shortness of breath, or dizziness — since discharge?",
        "What was your fasting blood glucose reading this morning? Was it above 10?",
    ],
    "escalation_triggers": [
        "Patient reports chest palpitations, shortness of breath, or dizziness → immediate GP/ED referral for cardiac evaluation",
        "Wound redness has spread beyond original margins or new pus reported → same-day wound clinic or ED assessment",
        "Fasting blood glucose > 15 mmol/L on two consecutive days → urgent endocrinology phone consultation",
        "Patient has not taken medications for 2+ consecutive days → care coordinator outreach within 24 hours",
    ],
    "risk_drivers": [
        "Risk: High Jargon Score – Recommend explaining 'postprandial hyperglycemia' and 'arrhythmia' in plain language",
        "Risk: Complexity – 5+ follow-up tasks detected; high risk of patient feeling overwhelmed",
        "Risk: Cost/Logistic – Multiple specialist clinics require separate trips; no transport documented",
    ],
}


# ── PDF Extraction ───────────────────────────────────────────────────────────

def extract_pdf_text(file_storage):
    """Extract text from uploaded PDF using PyPDF2. Returns None if unreadable."""
    try:
        import PyPDF2
        pdf_reader = PyPDF2.PdfReader(io.BytesIO(file_storage.read()))
        text = ""
        for page in pdf_reader.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
        return text.strip()
    except Exception:
        logger.warning("PDF extraction failed", exc_info=True)
        return None


# ── API Endpoints ────────────────────────────────────────────────────────────

@app.route("/api/generate", methods=["POST", "OPTIONS"])
def generate():
    if request.method == "OPTIONS":
        return "", 200

    note = ""

    # PDF upload path
    if "file" in request.files:
        file = request.files["file"]
        if file and file.filename and file.filename.lower().endswith(".pdf"):
            note = extract_pdf_text(file) or ""
            if not note:
                return jsonify({"error": "Could not extract text from that PDF."}), 400
        else:
            return jsonify({"error": "Invalid file format. Only PDF accepted."}), 400
    else:
        # JSON text path
        data = request.get_json(silent=True)
        if data:
            note = data.get("note", "")

    if not note or len(note.strip()) < 20:
        return jsonify({"error": "Please provide discharge notes or upload a PDF."}), 400
    if len(note) > MAX_NOTE_CHARS:
        return jsonify({"error": f"Note too large (max {MAX_NOTE_CHARS} characters)."}), 413

    note = note.strip()

    # RAG retrieval
    rag_context, rag_sources, audit = run_rag(note)

    # LLM cascade: Gemini → DeepSeek → Mock
    result = None
    source = None

    if GEMINI_API_KEY:
        try:
            result = call_gemini(note, rag_context)
            source = "gemini"
        except Exception:
            logger.warning("Gemini call failed, falling back", exc_info=True)

    if result is None and DEEPSEEK_API_KEY:
        try:
            result = call_deepseek(note, rag_context)
            source = "deepseek"
        except Exception:
            logger.warning("DeepSeek call failed, falling back", exc_info=True)

    if result is None:
        result = MOCK_RESPONSE
        source = "mock"
        logger.info("Serving deterministic mock response (no LLM available)")

    return jsonify({
        "success": True,
        "source": source,
        "summary": result.get("summary", ""),
        "risk_score": result.get("risk_score", 0),
        "risk_level": result.get("risk_level", "medium"),
        "risk_factors": result.get("risk_factors", []),
        "barriers": result.get("barriers", []),
        "interventions": result.get("interventions", []),
        "symptom_checks": result.get("symptom_checks", []),
        "escalation_triggers": result.get("escalation_triggers", []),
        "risk_drivers": result.get("risk_drivers", []),
        "rag_sources": rag_sources,
        "audit": audit,
    })


@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})


# ── Local Dev ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
