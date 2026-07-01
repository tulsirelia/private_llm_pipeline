# 🔐 Private LLM Pipeline

A **privacy-preserving middleware** that sits between your application and a public LLM (Google Gemini). It automatically detects and masks PII (Personally Identifiable Information) and sensitive data from user prompts *before* they are sent to the LLM, then restores the original values in the response — so the final reply looks completely natural.

```
User Prompt  →  [Detect PII]  →  [Mask]  →  LLM  →  [Restore]  →  Final Response
                    ↑                ↑                   ↑
             Microsoft Presidio   Placeholder         Reverse map
             + Custom Patterns     mapping
```

---

## ✨ Detected Entity Types

| Category      | Entity Types |
|---------------|-------------|
| Personal      | `PERSON`, `PHONE_NUMBER`, `NRP` |
| Online        | `EMAIL_ADDRESS`, `URL`, `IP_ADDRESS`, `CRYPTO` |
| Financial     | `CREDIT_CARD`, `IBAN_CODE` |
| Credentials   | `API_KEY`, `PASSWORD`, `DB_CONNECTION_STRING` |

---

## 🗂️ Project Structure

```
private_llm_pipeline/
├── detector/
│   ├── pii_detector.py       # Presidio AnalyzerEngine + spaCy en_core_web_lg
│   └── custom_patterns.py    # API_KEY, PASSWORD, DB_CONNECTION_STRING recognizers
├── masking/
│   ├── masker.py             # Replace PII spans with [TYPE_N] placeholders
│   └── restorer.py           # Swap placeholders back into LLM response
├── llm/
│   └── llm_client.py         # Google Gemini API wrapper (gemini-1.5-flash)
├── evaluation/
│   ├── detection_eval.py     # 20-case labelled eval → Precision/Recall/F1 table
│   └── utility_eval.py       # BERTScore utility degradation measurement
├── api/
│   └── main.py               # FastAPI service (POST /query, GET /health)
├── tests/
│   └── test_pipeline.py      # 5 pytest unit tests (LLM mocked)
├── pipeline.py               # PrivateLLMPipeline main class + CLI
├── requirements.txt
├── .env.example
└── README.md
```

---

## 🚀 Installation

### 1. Clone / enter the project directory

```bash
cd private_llm_pipeline
```

### 2. Create and activate a virtual environment

```bash
# Windows
python -m venv .venv
.venv\Scripts\activate

# macOS / Linux
python -m venv .venv
source .venv/bin/activate
```

### 3. Install Python dependencies

```bash
pip install -r requirements.txt
```

### 4. Download the spaCy model

Presidio uses `en_core_web_lg` for NER. Download it once:

```bash
python -m spacy download en_core_web_lg
```

### 5. Configure your API key

```bash
# Copy the example file
cp .env.example .env

# Edit .env and add your Gemini API key
# Get one free at https://aistudio.google.com/app/apikey
GEMINI_API_KEY=your_real_key_here
```

---

## 🖥️ Run the API Server

```bash
uvicorn api.main:app --reload --port 8000
```

The interactive API docs are available at:
- **Swagger UI**: http://localhost:8000/docs
- **ReDoc**:      http://localhost:8000/redoc

### Example API call

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"prompt": "Hi, I am Alice Smith. Email me at alice@example.com. My API key is api_key=ABCDEFGHIJKLMNOPQRSTU12345"}'
```

**Response:**
```json
{
  "response": "Hi, I am Alice Smith. I will send the information to alice@example.com right away.",
  "entities_detected": [
    {"entity_type": "PERSON",        "value": "Alice Smith",                         "start": 10, "end": 21, "score": 0.85},
    {"entity_type": "EMAIL_ADDRESS", "value": "alice@example.com",                   "start": 32, "end": 50, "score": 1.0},
    {"entity_type": "API_KEY",       "value": "api_key=ABCDEFGHIJKLMNOPQRSTU12345", "start": 64, "end": 99, "score": 0.85}
  ],
  "masked_prompt": "Hi, I am [PERSON_1]. Email me at [EMAIL_ADDRESS_1]. My API key is [API_KEY_1]"
}
```

---

## 🧪 Run Tests

```bash
pytest tests/test_pipeline.py -v
```

All 5 tests mock the Gemini API — **no real API key is needed for testing**.

---

## 📊 Run Detection Evaluation

Evaluates detection quality on 20 labelled prompts and prints a P/R/F1 table:

```bash
python -m evaluation.detection_eval
```

Sample output:
```
======================================================
  PII DETECTION EVALUATION RESULTS
======================================================
Entity Type                    Precision     Recall         F1   TP   FP   FN
──────────────────────────────────────────────────────────
API_KEY                            1.000      1.000      1.000    4    0    0
CREDIT_CARD                        1.000      1.000      1.000    2    0    0
DB_CONNECTION_STRING               1.000      1.000      1.000    3    0    0
EMAIL_ADDRESS                      1.000      1.000      1.000    4    0    0
...
OVERALL                            0.952      0.923      0.937   24    2    2
======================================================
```

---

## 📈 Run Utility Evaluation

Measures BERTScore similarity between masked-pipeline and direct LLM responses:

```bash
python -m evaluation.utility_eval
```

Or programmatically:

```python
from evaluation.utility_eval import compute_utility_score

score = compute_utility_score(
    pipeline_response="The individual should contact support via their email.",
    direct_response="Alice should contact support via alice@example.com.",
)
# {'bert_f1': 0.92, 'degradation': 0.08, ...}
```

---

## ▶️ Run Pipeline from CLI

```bash
python pipeline.py
# or pass a custom prompt:
python pipeline.py "My name is Bob Jones. Call me at +1-800-555-0100."
```

---

## 🔍 Example Masking in Action

**Input prompt:**
```
Hi, I am Alice Johnson. Reach me at alice@example.com or +1-415-555-9876.
My API key is api_key=ABCDEFGHIJKLMNOPQRSTU123.
Database: postgresql://alice:secret@db.prod.com/orders
```

**Masked prompt sent to LLM:**
```
Hi, I am [PERSON_1]. Reach me at [EMAIL_ADDRESS_1] or [PHONE_NUMBER_1].
My API key is [API_KEY_1].
Database: [DB_CONNECTION_STRING_1]
```

**LLM response (with placeholders):**
```
Hello [PERSON_1], your details have been noted. We will follow up at [EMAIL_ADDRESS_1].
```

**Restored final response:**
```
Hello Alice Johnson, your details have been noted. We will follow up at alice@example.com.
```

---

## ⚠️ Notes

- The spaCy `en_core_web_lg` model must be downloaded separately (see Installation).
- The placeholder mapping is **per-request** — there is no shared state between API calls.
- If the same PII value appears multiple times in a prompt, it always gets the same placeholder.
- Custom recognizers (API_KEY, PASSWORD, DB_CONNECTION_STRING) use regex patterns and do not require the spaCy model.

---

## 📄 License

MIT
