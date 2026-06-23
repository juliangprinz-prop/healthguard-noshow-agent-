# 🏥 HealthGuard — No-Show Management Agent

> **Startup Case Study · Health No-Show Agent**  
> ML-powered appointment prediction + LangChain agentic workflow for autonomous slot management.

---

## 🚀 Quick Start

```bash
git clone <your-repo>
cd health_noshow_agent

pip install -r requirements.txt

# Step 1: Generate training data (already included, but can regenerate)
python data/generate_data.py

# Step 2: Train the ML model
python models/train_model.py

# Step 3: Run the app
streamlit run app.py
```

The app runs at **http://localhost:8501**

---

## 🧠 System Architecture

```
┌──────────────────────────────────────────────────────────────┐
│                    Streamlit Frontend                         │
│   Patient Input Form  │  Live Queue  │  Agent ReAct Trace    │
└───────────────────────┬──────────────────────────────────────┘
                        │
              ┌─────────▼──────────┐
              │   ML Predictor     │
              │  (Random Forest +  │
              │   Calibration)     │
              │  → risk probability│
              │  → CI, risk level  │
              └─────────┬──────────┘
                        │
              ┌─────────▼──────────────────────────┐
              │   LangChain ReAct Agent             │
              │                                     │
              │  Tools:                             │
              │  • send_reminder      (SMS/Email)   │
              │  • call_patient       (Phone)       │
              │  • find_standby_patient             │
              │  • reassign_appointment             │
              │  • notify_clinic_staff              │
              │  • log_case           (CRM)         │
              └─────────────────────────────────────┘
```

---

## 📊 ML Model

| Feature | Description |
|---|---|
| `age` | Patient age |
| `gender` | M / F |
| `distance_km` | Distance to clinic |
| `prev_noshow_count` | Historical no-shows |
| `appointment_type` | General / Specialist / Dental / Mental Health / Follow-up |
| `lead_days` | Days between booking and appointment |
| `hour_of_day` | Appointment hour (8–17) |
| `day_of_week` | Mon=0 … Fri=4 |
| `sms_reminder_sent` | Whether reminder was sent |
| `weather_score` | Expected weather (0=bad, 1=good) |
| `chronic_condition` | 1 if chronic condition |
| `insurance_type` | Private / Public / None |

**Model:** Random Forest (200 trees, calibrated with isotonic regression)  
**Performance:** ROC-AUC ~0.67 | CV-AUC 0.649 ± 0.015

---

## 🤖 Agentic Workflow

Risk-based escalation:

| Risk Level | No-Show Prob | Actions |
|---|---|---|
| 🟢 LOW | < 30% | Send SMS reminder → Log |
| 🟡 MEDIUM | 30–50% | SMS + Email reminder → Log |
| 🟠 HIGH | 50–70% | Call patient → Find standby → Reassign → Notify staff → Log |
| 🔴 CRITICAL | > 70% | Urgent call → Standby → Reassign → Urgent staff alert → Log |

---

## 🧪 Tests

```bash
pytest tests/ -v
```

10 unit tests covering: model loading, probability range, risk tiers, CI validity, determinism, AUC baseline.

---

## 🗂️ Project Structure

```
health_noshow_agent/
├── app.py                    # Streamlit app (entry point)
├── requirements.txt
├── README.md
├── data/
│   ├── generate_data.py      # Synthetic dataset generation (5,000 rows)
│   └── appointments.csv      # Generated dataset
├── models/
│   ├── train_model.py        # Model training + evaluation
│   ├── predictor.py          # Inference wrapper
│   ├── noshow_model.pkl      # Trained model (generated)
│   └── model_metadata.json   # Metrics + feature schema
├── agent/
│   └── noshow_agent.py       # LangChain tools + ReAct agent
└── tests/
    └── test_predictor.py     # Pytest unit tests
```

---

## 🔑 API Key

For live agent execution, provide your **Anthropic API key** in the sidebar.  
Without a key, the app shows a deterministic demo trace.

---

## 🏆 Competitive Differentiators

- ✅ **Calibrated ML probabilities** with 95% confidence intervals
- ✅ **Risk-tiered agentic escalation** (4 levels, 6 tools)
- ✅ **Standby patient matching** — zero slot waste
- ✅ **Full ReAct trace** visible in UI (Thought → Action → Observation)
- ✅ **10 unit tests** with determinism and AUC baseline checks
- ✅ **Works without API key** (demo mode)
- ✅ **One-command setup** (`streamlit run app.py`)
