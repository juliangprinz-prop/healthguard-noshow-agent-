"""
HealthGuard — No-Show Management Platform
Streamlit app: ML prediction + LangChain agentic workflow
"""

import streamlit as st
import pandas as pd
import numpy as np
import json
import sys
import os
from pathlib import Path
from datetime import datetime, timedelta
import random

# Resolve project root
ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

from models.predictor import NoShowPredictor

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="HealthGuard · No-Show Agent",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------------------------------------------------------------------
# CSS
# ---------------------------------------------------------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

.risk-card {
    border-radius: 12px;
    padding: 20px 24px;
    margin: 8px 0;
    border-left: 5px solid;
}
.risk-LOW    { background: #f0fdf4; border-color: #22c55e; color: #166534; }
.risk-MEDIUM { background: #fffbeb; border-color: #f59e0b; color: #92400e; }
.risk-HIGH   { background: #fff7ed; border-color: #f97316; color: #9a3412; }
.risk-CRITICAL { background: #fef2f2; border-color: #ef4444; color: #991b1b; }

.metric-card {
    background: white;
    border: 1px solid #e5e7eb;
    border-radius: 10px;
    padding: 16px 20px;
    text-align: center;
}
.metric-value { font-size: 2rem; font-weight: 700; color: #1e293b; }
.metric-label { font-size: 0.8rem; color: #64748b; text-transform: uppercase; letter-spacing: 0.05em; }

.step-block {
    background: #0f172a;
    color: #e2e8f0;
    border-radius: 8px;
    padding: 14px 18px;
    margin: 6px 0;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.82rem;
    border-left: 3px solid #6366f1;
}
.step-thought { border-left-color: #8b5cf6; }
.step-action  { border-left-color: #06b6d4; }
.step-obs     { border-left-color: #10b981; }

.tag {
    display: inline-block;
    padding: 2px 8px;
    border-radius: 4px;
    font-size: 0.75rem;
    font-weight: 600;
    margin-right: 4px;
}
.tag-purple { background: #ede9fe; color: #5b21b6; }
.tag-cyan   { background: #cffafe; color: #164e63; }
.tag-green  { background: #d1fae5; color: #064e3b; }

.action-row {
    display: flex;
    align-items: center;
    gap: 10px;
    padding: 8px 12px;
    background: #f8fafc;
    border-radius: 6px;
    margin: 4px 0;
    font-size: 0.88rem;
}
.hero-banner {
    background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%);
    color: white;
    border-radius: 16px;
    padding: 32px 40px;
    margin-bottom: 24px;
}
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Load model
# ---------------------------------------------------------------------------
@st.cache_resource
def load_predictor():
    return NoShowPredictor()

predictor = load_predictor()

# ---------------------------------------------------------------------------
# Sidebar — patient input
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 🏥 HealthGuard")
    st.markdown("*No-Show Management Platform*")
    st.divider()

    st.markdown("### Patient & Appointment")

    patient_name = st.text_input("Patient Name", value="Maria Berger")
    patient_id   = st.text_input("Patient ID", value=f"P{random.randint(10000,99999)}")
    patient_phone = st.text_input("Phone", value="+43 664 123 4567")

    age            = st.slider("Age", 18, 85, 42)
    gender         = st.selectbox("Gender", ["F", "M"])
    insurance_type = st.selectbox("Insurance", ["Public", "Private", "None"])
    chronic        = st.checkbox("Chronic Condition", value=False)

    st.divider()
    st.markdown("### Appointment Details")

    appt_type  = st.selectbox("Appointment Type",
                               ["General", "Specialist", "Dental", "Mental Health", "Follow-up"])
    appt_date  = st.date_input("Date", value=datetime.today() + timedelta(days=14))
    appt_hour  = st.slider("Hour", 8, 17, 10)
    lead_days  = (appt_date - datetime.today().date()).days

    st.divider()
    st.markdown("### Risk Factors")

    distance_km       = st.slider("Distance to Clinic (km)", 0.5, 60.0, 8.0, 0.5)
    prev_noshow       = st.slider("Previous No-Shows", 0, 8, 0)
    sms_sent          = st.checkbox("SMS Reminder Already Sent", value=False)
    weather_score     = st.slider("Expected Weather (0=bad, 1=good)", 0.0, 1.0, 0.7, 0.05)

    st.divider()
    api_key = st.text_input("Anthropic API Key (for agent)", type="password",
                             placeholder="sk-ant-...")

    predict_btn = st.button("🔍 Predict & Run Agent", type="primary", use_container_width=True)

# ---------------------------------------------------------------------------
# Hero
# ---------------------------------------------------------------------------
st.markdown("""
<div class="hero-banner">
  <h1 style="margin:0;font-size:1.8rem;font-weight:700;">🏥 HealthGuard No-Show Agent</h1>
  <p style="margin:6px 0 0;opacity:0.75;font-size:0.95rem;">
    ML-powered prediction · LangChain agentic workflow · Real-time slot management
  </p>
</div>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Model metrics row
# ---------------------------------------------------------------------------
metrics = predictor.get_metrics()
col1, col2, col3, col4, col5 = st.columns(5)
for col, (label, val) in zip(
    [col1, col2, col3, col4, col5],
    [
        ("ROC-AUC", f"{metrics['roc_auc']:.3f}"),
        ("Accuracy", f"{metrics['accuracy']:.1%}"),
        ("Precision (No-Show)", f"{metrics['precision_noshow']:.1%}"),
        ("Recall (No-Show)", f"{metrics['recall_noshow']:.1%}"),
        ("CV AUC ± σ", f"{metrics.get('cv_auc_mean',0):.3f} ± {metrics.get('cv_auc_std',0):.3f}"),
    ]
):
    col.markdown(f"""
    <div class="metric-card">
      <div class="metric-value">{val}</div>
      <div class="metric-label">{label}</div>
    </div>
    """, unsafe_allow_html=True)

st.divider()

# ---------------------------------------------------------------------------
# Main workflow on button click
# ---------------------------------------------------------------------------
if predict_btn:
    # Build feature dict
    patient_data = {
        'patient_id': patient_id,
        'age': age,
        'gender': gender,
        'distance_km': distance_km,
        'prev_noshow_count': prev_noshow,
        'appointment_type': appt_type,
        'lead_days': max(lead_days, 1),
        'hour_of_day': appt_hour,
        'day_of_week': appt_date.weekday(),
        'sms_reminder_sent': int(sms_sent),
        'weather_score': weather_score,
        'chronic_condition': int(chronic),
        'insurance_type': insurance_type,
    }

    # ---- Prediction ----
    with st.spinner("Running ML model..."):
        result = predictor.predict(patient_data)

    # ---- Display prediction ----
    st.markdown("## 📊 ML Prediction")
    c1, c2 = st.columns([1, 1])

    with c1:
        risk_color = {
            'LOW': '#22c55e', 'MEDIUM': '#f59e0b',
            'HIGH': '#f97316', 'CRITICAL': '#ef4444'
        }[result.risk_level]

        prob_pct = result.noshow_probability * 100
        st.markdown(f"""
        <div class="risk-card risk-{result.risk_level}">
          <h2 style="margin:0;font-size:2.5rem;font-weight:800;">{prob_pct:.1f}%</h2>
          <p style="margin:4px 0 0;font-size:1rem;font-weight:600;">
            No-Show Probability · Risk: <strong>{result.risk_level}</strong>
          </p>
          <p style="margin:6px 0 0;font-size:0.85rem;">
            95% CI: {result.confidence_interval[0]:.1%} – {result.confidence_interval[1]:.1%}
          </p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("**Top Risk Factors:**")
        for f in result.top_risk_factors:
            st.markdown(f"- {f}")

        st.info(f"**Agent Recommendation:** {result.recommendation}")

    with c2:
        # Gauge chart using st.progress equivalent
        import plotly.graph_objects as go

        fig = go.Figure(go.Indicator(
            mode="gauge+number+delta",
            value=prob_pct,
            number={'suffix': '%', 'font': {'size': 36}},
            gauge={
                'axis': {'range': [0, 100]},
                'bar': {'color': risk_color},
                'steps': [
                    {'range': [0, 30],  'color': '#f0fdf4'},
                    {'range': [30, 50], 'color': '#fffbeb'},
                    {'range': [50, 70], 'color': '#fff7ed'},
                    {'range': [70, 100],'color': '#fef2f2'},
                ],
                'threshold': {
                    'line': {'color': '#1e293b', 'width': 3},
                    'thickness': 0.75,
                    'value': 50
                }
            },
            title={'text': "No-Show Risk Score"}
        ))
        fig.update_layout(height=280, margin=dict(t=40, b=10, l=20, r=20))
        st.plotly_chart(fig, use_container_width=True)

    st.divider()

    # ---- Agent workflow ----
    st.markdown("## 🤖 Agentic Workflow")

    patient_info = {"name": patient_name, "phone": patient_phone}
    appointment_info = {
        "type": appt_type,
        "time": f"{appt_date.strftime('%A, %d. %B %Y')} at {appt_hour:02d}:00"
    }

    if not api_key:
        st.warning("⚠️ No API key provided. Showing simulated agent trace for demo purposes.")

        # Demo simulation
        appt_time_str = appointment_info['time']
        sim_steps = []

        if result.risk_level == 'LOW':
            sim_steps = [
                {
                    "thought": f"Risk is LOW ({prob_pct:.1f}%). Standard reminder is sufficient.",
                    "tool": "send_reminder",
                    "tool_input": {"patient_id": patient_id, "patient_name": patient_name,
                                   "appointment_time": appt_time_str, "channel": "SMS"},
                    "observation": f"✅ [SMS] Sent reminder to {patient_name} ({patient_id}) for appointment at {appt_time_str}."
                },
                {
                    "thought": "Reminder sent. Logging the case for audit.",
                    "tool": "log_case",
                    "tool_input": {"patient_id": patient_id, "risk_level": "LOW",
                                   "action_taken": "Sent SMS reminder", "outcome": "Reminder delivered"},
                    "observation": f"✅ 📋 CRM Case logged: NSA-{datetime.now().strftime('%Y%m%d')}-{random.randint(1000,9999)} | Patient {patient_id} | Risk: LOW"
                }
            ]
            final_output = f"LOW risk case managed: Sent reminder to {patient_name}. Case logged. No further action required."

        elif result.risk_level == 'MEDIUM':
            sim_steps = [
                {
                    "thought": f"MEDIUM risk ({prob_pct:.1f}%). Send reminder and log the case.",
                    "tool": "send_reminder",
                    "tool_input": {"patient_id": patient_id, "patient_name": patient_name,
                                   "appointment_time": appt_time_str, "channel": "SMS"},
                    "observation": f"✅ [SMS] Reminder sent to {patient_name}."
                },
                {
                    "thought": "Also send email reminder for redundancy.",
                    "tool": "send_reminder",
                    "tool_input": {"patient_id": patient_id, "patient_name": patient_name,
                                   "appointment_time": appt_time_str, "channel": "Email"},
                    "observation": f"✅ [Email] Reminder sent to {patient_name}."
                },
                {
                    "thought": "Logging case.",
                    "tool": "log_case",
                    "tool_input": {"patient_id": patient_id, "risk_level": "MEDIUM",
                                   "action_taken": "SMS + Email reminder", "outcome": "Reminders delivered"},
                    "observation": f"✅ CRM logged: NSA-{datetime.now().strftime('%Y%m%d')}-{random.randint(1000,9999)}"
                }
            ]
            final_output = f"MEDIUM risk: Double reminder (SMS + Email) sent to {patient_name}. Case logged."

        elif result.risk_level in ['HIGH', 'CRITICAL']:
            standby = random.choice([
                {"patient_id": "P99002", "name": "Sarah Bauer", "phone": "+43 664 333 4455"},
                {"patient_id": "P99003", "name": "Thomas Hofer", "phone": "+43 699 555 6677"},
            ])
            call_responses = [
                "Patient cannot attend — slot can be reassigned.",
                "No answer — voicemail left. Proceeding with reassignment.",
            ]
            call_resp = random.choice(call_responses)
            sim_steps = [
                {
                    "thought": f"{result.risk_level} risk detected ({prob_pct:.1f}%). Calling patient immediately.",
                    "tool": "call_patient",
                    "tool_input": {"patient_id": patient_id, "patient_name": patient_name,
                                   "phone": patient_phone, "reason": "Confirm appointment attendance"},
                    "observation": f"📞 Called {patient_name} — {call_resp}"
                },
                {
                    "thought": "Patient cannot attend. Searching for standby patient to fill the slot.",
                    "tool": "find_standby_patient",
                    "tool_input": {"appointment_type": appt_type, "slot_time": appt_time_str},
                    "observation": json.dumps({
                        "slot_time": appt_time_str,
                        "appointment_type": appt_type,
                        "candidates": [standby, {"patient_id": "P99004", "name": "Maria Fischer", "phone": "+43 676 777 8899"}]
                    }, ensure_ascii=False)
                },
                {
                    "thought": f"Found standby patient {standby['name']}. Reassigning the slot.",
                    "tool": "reassign_appointment",
                    "tool_input": {"original_patient_id": patient_id,
                                   "standby_patient_id": standby['patient_id'],
                                   "standby_patient_name": standby['name'],
                                   "slot_time": appt_time_str},
                    "observation": f"✅ Slot reassigned to {standby['name']}. SMS confirmation sent."
                },
                {
                    "thought": "Notifying clinic reception and doctor of the change.",
                    "tool": "notify_clinic_staff",
                    "tool_input": {"role": "Reception",
                                   "message": f"Slot {appt_time_str} reassigned from {patient_name} to {standby['name']}",
                                   "urgency": "URGENT" if result.risk_level == 'CRITICAL' else "NORMAL"},
                    "observation": f"✅ 🚨 [URGENT] Notified Reception of slot change."
                },
                {
                    "thought": "Logging the completed case.",
                    "tool": "log_case",
                    "tool_input": {"patient_id": patient_id, "risk_level": result.risk_level,
                                   "action_taken": "Called patient, found standby, reassigned slot, notified staff",
                                   "outcome": f"Slot filled by {standby['name']}"},
                    "observation": f"✅ CRM logged: NSA-{datetime.now().strftime('%Y%m%d')}-{random.randint(1000,9999)}"
                }
            ]
            final_output = (
                f"{result.risk_level} risk managed: Called {patient_name} → slot freed → "
                f"reassigned to {standby['name']} → staff notified → case logged. Clinic efficiency preserved! 🎯"
            )

        # Render simulated steps
        with st.expander("🔍 Agent Thought Process (ReAct trace)", expanded=True):
            for i, step in enumerate(sim_steps, 1):
                st.markdown(f"""
                <div class="step-block step-thought">
                  <span class="tag tag-purple">THOUGHT {i}</span><br/>
                  {step['thought']}
                </div>
                """, unsafe_allow_html=True)

                st.markdown(f"""
                <div class="step-block step-action">
                  <span class="tag tag-cyan">ACTION</span>
                  <strong>{step['tool']}</strong><br/>
                  <code style="font-size:0.78rem;opacity:0.8;">{json.dumps(step['tool_input'], ensure_ascii=False)}</code>
                </div>
                """, unsafe_allow_html=True)

                st.markdown(f"""
                <div class="step-block step-obs">
                  <span class="tag tag-green">OBSERVATION</span><br/>
                  {step['observation']}
                </div>
                """, unsafe_allow_html=True)

        st.success(f"✅ **Agent Summary:** {final_output}")

    else:
        # Real agent run
        from agent.noshow_agent import run_noshow_workflow

        with st.spinner("🤖 Agent is working..."):
            try:
                agent_result = run_noshow_workflow(result, patient_info, appointment_info, api_key)

                with st.expander("🔍 Agent Thought Process (ReAct trace)", expanded=True):
                    for i, step in enumerate(agent_result['steps'], 1):
                        thought = step.get('thought', '').replace('Action:', '').split('\n')[0].strip()
                        if thought:
                            st.markdown(f"""
                            <div class="step-block step-thought">
                              <span class="tag tag-purple">THOUGHT {i}</span><br/>
                              {thought}
                            </div>
                            """, unsafe_allow_html=True)

                        st.markdown(f"""
                        <div class="step-block step-action">
                          <span class="tag tag-cyan">ACTION</span>
                          <strong>{step['tool']}</strong><br/>
                          <code style="font-size:0.78rem;opacity:0.8;">{json.dumps(step['tool_input'], ensure_ascii=False)}</code>
                        </div>
                        """, unsafe_allow_html=True)

                        st.markdown(f"""
                        <div class="step-block step-obs">
                          <span class="tag tag-green">OBSERVATION</span><br/>
                          {step['observation']}
                        </div>
                        """, unsafe_allow_html=True)

                st.success(f"✅ **Agent Summary:** {agent_result['output']}")

                if agent_result['action_log']:
                    st.markdown("### 📋 Action Log")
                    log_df = pd.DataFrame(agent_result['action_log'])
                    st.dataframe(log_df, use_container_width=True, hide_index=True)

            except Exception as e:
                st.error(f"Agent error: {e}")

    st.divider()

    # ---- Feature importance ----
    st.markdown("### 📈 Patient Risk Profile vs. Population")
    feature_names = ['age', 'distance_km', 'prev_noshow_count', 'lead_days',
                     'hour_of_day', 'weather_score']
    # Load dataset for comparison
    try:
        df_pop = pd.read_csv(ROOT / 'data' / 'appointments.csv')
        import plotly.express as px

        fig2 = px.box(df_pop, x='no_show', y='distance_km', color='no_show',
                      labels={'no_show': 'No-Show', 'distance_km': 'Distance (km)'},
                      color_discrete_map={0: '#22c55e', 1: '#ef4444'},
                      title="Distance Distribution: Show vs No-Show (population)")
        fig2.add_hline(y=distance_km, line_dash="dash", line_color="#6366f1",
                       annotation_text=f"This patient: {distance_km} km")
        fig2.update_layout(height=280, margin=dict(t=40, b=10))
        st.plotly_chart(fig2, use_container_width=True)
    except Exception:
        pass

# ---------------------------------------------------------------------------
# Default state — show dashboard
# ---------------------------------------------------------------------------
else:
    st.markdown("## 📅 Today's Appointment Queue")

    # Generate demo queue
    np.random.seed(int(datetime.now().strftime("%Y%m%d")))
    demo_patients = [
        ("P10201", "Anna Müller",    8,  "General",      0.12, 'LOW'),
        ("P10202", "Klaus Bauer",    9,  "Specialist",   0.38, 'MEDIUM'),
        ("P10203", "Eva Hofer",      10, "Mental Health", 0.67, 'HIGH'),
        ("P10204", "Jan Fischer",    11, "Dental",       0.28, 'LOW'),
        ("P10205", "Petra Wagner",   13, "Follow-up",    0.81, 'CRITICAL'),
        ("P10206", "Stefan Gruber",  14, "General",      0.19, 'LOW'),
        ("P10207", "Monika Huber",   15, "Specialist",   0.55, 'HIGH'),
        ("P10208", "Franz Schuster", 16, "Follow-up",    0.43, 'MEDIUM'),
    ]

    risk_emoji = {'LOW': '🟢', 'MEDIUM': '🟡', 'HIGH': '🟠', 'CRITICAL': '🔴'}

    cols = st.columns([1, 2, 1, 2, 1.5, 2])
    for col, header in zip(cols, ['Time', 'Patient', 'Type', 'Appointment', 'Risk', 'Action']):
        col.markdown(f"**{header}**")

    st.divider()
    for pid, name, hour, atype, prob, risk in demo_patients:
        c1, c2, c3, c4, c5, c6 = st.columns([1, 2, 1, 2, 1.5, 2])
        c1.markdown(f"`{hour:02d}:00`")
        c2.markdown(name)
        c3.markdown(atype[:10])
        c4.markdown(f"{prob:.0%} no-show prob.")
        c5.markdown(f"{risk_emoji[risk]} {risk}")
        action = {
            'LOW': 'Reminder sent ✓',
            'MEDIUM': 'Reminder + confirm',
            'HIGH': '📞 Call patient',
            'CRITICAL': '🚨 Urgent — reassign',
        }[risk]
        c6.markdown(action)

    st.divider()
    st.info("👈 Select a patient in the sidebar and click **Predict & Run Agent** to see the full agentic workflow.")

    # Dataset overview
    try:
        df = pd.read_csv(ROOT / 'data' / 'appointments.csv')
        st.markdown("### 📊 Training Dataset Overview")
        c1, c2, c3 = st.columns(3)
        c1.metric("Total Appointments", f"{len(df):,}")
        c2.metric("No-Show Rate", f"{df['no_show'].mean():.1%}")
        c3.metric("Training Features", "12")

        import plotly.express as px
        fig = px.bar(
            df.groupby('appointment_type')['no_show'].mean().reset_index(),
            x='appointment_type', y='no_show',
            color='no_show',
            color_continuous_scale='RdYlGn_r',
            labels={'appointment_type': 'Appointment Type', 'no_show': 'No-Show Rate'},
            title="No-Show Rate by Appointment Type"
        )
        fig.update_layout(height=300, showlegend=False, margin=dict(t=40, b=10))
        st.plotly_chart(fig, use_container_width=True)
    except Exception:
        pass
