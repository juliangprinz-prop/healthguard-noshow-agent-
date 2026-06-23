"""
HealthGuard — No-Show Management Platform
The real workflow: add patients → see risk → agent acts automatically
"""

import streamlit as st
import pandas as pd
import numpy as np
import json
import sys
import random
from pathlib import Path
from datetime import datetime, timedelta, date, time

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

from models.predictor import NoShowPredictor

st.set_page_config(
    page_title="HealthGuard",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="collapsed"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

.risk-LOW    { background:#f0fdf4; border:1.5px solid #22c55e; border-radius:10px; padding:12px 16px; }
.risk-MEDIUM { background:#fffbeb; border:1.5px solid #f59e0b; border-radius:10px; padding:12px 16px; }
.risk-HIGH   { background:#fff7ed; border:1.5px solid #f97316; border-radius:10px; padding:12px 16px; }
.risk-CRITICAL { background:#fef2f2; border:1.5px solid #ef4444; border-radius:10px; padding:12px 16px; }

.patient-card {
    background: white;
    border: 1px solid #e5e7eb;
    border-radius: 12px;
    padding: 18px 22px;
    margin-bottom: 12px;
    box-shadow: 0 1px 4px rgba(0,0,0,0.06);
}
.step-block {
    background: #0f172a;
    color: #e2e8f0;
    border-radius: 8px;
    padding: 12px 16px;
    margin: 5px 0;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.8rem;
    border-left: 3px solid #6366f1;
    white-space: pre-wrap;
    word-break: break-word;
}
.step-action { border-left-color: #06b6d4; }
.step-obs    { border-left-color: #10b981; }

.tag { display:inline-block; padding:2px 8px; border-radius:4px; font-size:0.72rem; font-weight:700; margin-right:4px; }
.tag-purple { background:#ede9fe; color:#5b21b6; }
.tag-cyan   { background:#cffafe; color:#164e63; }
.tag-green  { background:#d1fae5; color:#064e3b; }

.hero { background:linear-gradient(135deg,#1e293b,#0f172a); color:white; border-radius:16px; padding:28px 36px; margin-bottom:24px; }
.badge { display:inline-block; padding:3px 10px; border-radius:20px; font-size:0.78rem; font-weight:600; }
</style>
""", unsafe_allow_html=True)

# ── session state ──────────────────────────────────────────────────────────────
if 'appointments' not in st.session_state:
    st.session_state.appointments = []
if 'standby_list' not in st.session_state:
    st.session_state.standby_list = [
        {"name": "Hans Müller",   "phone": "+43 664 111 2233", "condition": "Checkup",     "wait_since": "2024-06-10"},
        {"name": "Sarah Bauer",   "phone": "+43 664 333 4455", "condition": "Follow-up",   "wait_since": "2024-06-12"},
        {"name": "Thomas Hofer",  "phone": "+43 699 555 6677", "condition": "Lab results", "wait_since": "2024-06-14"},
        {"name": "Maria Fischer", "phone": "+43 676 777 8899", "condition": "Referral",    "wait_since": "2024-06-15"},
    ]
if 'action_log' not in st.session_state:
    st.session_state.action_log = []

@st.cache_resource
def load_predictor():
    return NoShowPredictor()
predictor = load_predictor()

RISK_EMOJI = {'LOW':'🟢','MEDIUM':'🟡','HIGH':'🟠','CRITICAL':'🔴'}
RISK_LABEL = {'LOW':'Niedrig','MEDIUM':'Mittel','HIGH':'Hoch','CRITICAL':'Kritisch'}

def log_action(icon, text):
    ts = datetime.now().strftime("%H:%M:%S")
    st.session_state.action_log.insert(0, f"`{ts}` {icon} {text}")
    if len(st.session_state.action_log) > 50:
        st.session_state.action_log.pop()

def simulate_agent(appt):
    """Returns list of ReAct steps for demo mode."""
    r = appt['prediction']
    name = appt['name']
    pid  = appt['id']
    slot = f"{appt['date']} {appt['time']}"
    prob_pct = f"{r.noshow_probability:.0%}"
    steps = []

    if r.risk_level == 'LOW':
        steps = [
            {"tag":"THOUGHT","style":"","text":f"Risiko ist NIEDRIG ({prob_pct}). Eine Standard-Erinnerung ist ausreichend."},
            {"tag":"ACTION", "style":"step-action","text":f"send_reminder({name}, channel=SMS, time={slot})"},
            {"tag":"OBS",    "style":"step-obs","text":f"✅ SMS-Erinnerung an {name} gesendet."},
            {"tag":"THOUGHT","style":"","text":"Erinnerung zugestellt. Fall dokumentieren."},
            {"tag":"ACTION", "style":"step-action","text":f"log_case({pid}, risk=LOW, outcome=Reminder sent)"},
            {"tag":"OBS",    "style":"step-obs","text":f"✅ Fall NSA-{random.randint(1000,9999)} im CRM gespeichert."},
        ]
        summary = f"✅ LOW-Risiko: SMS-Erinnerung an {name} gesendet."

    elif r.risk_level == 'MEDIUM':
        steps = [
            {"tag":"THOUGHT","style":"","text":f"MITTLERES Risiko ({prob_pct}). SMS + Email senden und bestätigen."},
            {"tag":"ACTION", "style":"step-action","text":f"send_reminder({name}, channel=SMS)"},
            {"tag":"OBS",    "style":"step-obs","text":f"✅ SMS gesendet."},
            {"tag":"ACTION", "style":"step-action","text":f"send_reminder({name}, channel=Email)"},
            {"tag":"OBS",    "style":"step-obs","text":f"✅ Email gesendet."},
            {"tag":"ACTION", "style":"step-action","text":f"log_case({pid}, risk=MEDIUM)"},
            {"tag":"OBS",    "style":"step-obs","text":f"✅ Fall dokumentiert."},
        ]
        summary = f"✅ MEDIUM-Risiko: SMS + Email an {name} gesendet."

    else:
        standby = st.session_state.standby_list[0] if st.session_state.standby_list else {"name":"—","phone":"—"}
        call_resp = random.choice([
            "Patient kann nicht kommen — Slot freigegeben.",
            "Keine Antwort — Mailbox hinterlassen. Slot wird neu vergeben.",
            "Patient bittet um Verschiebung auf nächste Woche.",
        ])
        urgency = "DRINGEND" if r.risk_level == 'CRITICAL' else "NORMAL"
        steps = [
            {"tag":"THOUGHT","style":"","text":f"{'KRITISCHES' if r.risk_level=='CRITICAL' else 'HOHES'} Risiko ({prob_pct})! Sofort Patienten anrufen."},
            {"tag":"ACTION", "style":"step-action","text":f"call_patient({name}, phone={appt['phone']}, reason=Terminbestätigung)"},
            {"tag":"OBS",    "style":"step-obs","text":f"📞 {call_resp}"},
            {"tag":"THOUGHT","style":"","text":"Slot ist frei. Jetzt Ersatzpatienten auf der Warteliste suchen."},
            {"tag":"ACTION", "style":"step-action","text":f"find_standby_patient(type={appt['type']}, slot={slot})"},
            {"tag":"OBS",    "style":"step-obs","text":f"✅ Gefunden: {standby['name']} ({standby['phone']}) wartet seit {standby.get('wait_since','—')}."},
            {"tag":"THOUGHT","style":"","text":f"Perfekt. Termin an {standby['name']} übergeben."},
            {"tag":"ACTION", "style":"step-action","text":f"reassign_appointment({pid} → {standby['name']}, slot={slot})"},
            {"tag":"OBS",    "style":"step-obs","text":f"✅ Termin neu vergeben. Bestätigungs-SMS an {standby['name']} gesendet."},
            {"tag":"ACTION", "style":"step-action","text":f"notify_clinic_staff(role=Rezeption, urgency={urgency})"},
            {"tag":"OBS",    "style":"step-obs","text":f"✅ Rezeption informiert über Terminwechsel."},
            {"tag":"ACTION", "style":"step-action","text":f"log_case({pid}, risk={r.risk_level}, outcome=Slot reassigned to {standby['name']})"},
            {"tag":"OBS",    "style":"step-obs","text":f"✅ Fall NSA-{random.randint(1000,9999)} vollständig dokumentiert."},
        ]
        summary = f"🔄 {r.risk_level}: {name} kann nicht → Termin an **{standby['name']}** vergeben. Klinik informiert."

        # update standby list
        if st.session_state.standby_list:
            used = st.session_state.standby_list.pop(0)
            log_action("🔄", f"Termin von **{name}** an **{used['name']}** vergeben ({slot})")

    log_action("🤖", summary.replace("✅ ","").replace("🔄 ",""))
    return steps, summary

# ══════════════════════════════════════════════════════════════════════════════
# HEADER
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("""
<div class="hero">
  <h1 style="margin:0;font-size:1.9rem;font-weight:800;">🏥 HealthGuard</h1>
  <p style="margin:6px 0 0;opacity:0.7;font-size:0.95rem;">
    No-Show Management · Automatische Terminvergabe · KI-Agent
  </p>
</div>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# TABS
# ══════════════════════════════════════════════════════════════════════════════
tab1, tab2, tab3 = st.tabs(["📅 Termine verwalten", "⏳ Warteliste", "📋 Aktivitätslog"])

# ─────────────────────────────────────────────────────────────────────────────
# TAB 1 — Termine
# ─────────────────────────────────────────────────────────────────────────────
with tab1:
    # ── Add appointment form ──────────────────────────────────────────────────
    with st.expander("➕ Neuen Termin hinzufügen", expanded=len(st.session_state.appointments)==0):
        with st.form("add_appt", clear_on_submit=True):
            c1, c2, c3 = st.columns(3)
            with c1:
                name  = st.text_input("Patientenname *", placeholder="z.B. Maria Berger")
                phone = st.text_input("Telefonnummer", placeholder="+43 664 ...")
                age   = st.number_input("Alter", 18, 90, 40)
            with c2:
                appt_date = st.date_input("Termin-Datum", value=datetime.today()+timedelta(days=7))
                appt_time = st.time_input("Uhrzeit", value=time(10, 0))
                appt_type = st.selectbox("Terminart", ["Allgemein","Spezialist","Zahnarzt","Mental Health","Nachsorge"])
            with c3:
                distance   = st.slider("Entfernung zur Klinik (km)", 0.5, 60.0, 8.0, 0.5)
                prev_ns    = st.slider("Frühere No-Shows", 0, 8, 0)
                insurance  = st.selectbox("Versicherung", ["Öffentlich","Privat","Keine"])
                chronic    = st.checkbox("Chronische Erkrankung")
                sms_sent   = st.checkbox("SMS Erinnerung bereits gesendet")

            submitted = st.form_submit_button("✅ Termin speichern & Risiko berechnen", type="primary", use_container_width=True)

            if submitted and name:
                type_map = {"Allgemein":"General","Spezialist":"Specialist",
                            "Zahnarzt":"Dental","Mental Health":"Mental Health","Nachsorge":"Follow-up"}
                ins_map  = {"Öffentlich":"Public","Privat":"Private","Keine":"None"}
                lead = max((appt_date - datetime.today().date()).days, 1)

                patient_data = {
                    'patient_id': f"P{random.randint(10000,99999)}",
                    'age': age, 'gender': 'F',
                    'distance_km': distance,
                    'prev_noshow_count': prev_ns,
                    'appointment_type': type_map[appt_type],
                    'lead_days': lead,
                    'hour_of_day': appt_time.hour,
                    'day_of_week': appt_date.weekday(),
                    'sms_reminder_sent': int(sms_sent),
                    'weather_score': 0.7,
                    'chronic_condition': int(chronic),
                    'insurance_type': ins_map[insurance],
                }
                pred = predictor.predict(patient_data)

                appt = {
                    'id': patient_data['patient_id'],
                    'name': name, 'phone': phone or "—",
                    'date': appt_date.strftime("%d.%m.%Y"),
                    'time': appt_time.strftime("%H:%M"),
                    'type': appt_type,
                    'prediction': pred,
                    'status': 'active',
                    'agent_run': False,
                }
                st.session_state.appointments.append(appt)
                log_action("➕", f"Termin hinzugefügt: **{name}** am {appt['date']} um {appt['time']} — Risiko: {pred.risk_level} ({pred.noshow_probability:.0%})")
                st.rerun()

    # ── Appointment list ──────────────────────────────────────────────────────
    if not st.session_state.appointments:
        st.info("Noch keine Termine. Füge oben einen Termin hinzu!")
    else:
        # Summary metrics
        appts = st.session_state.appointments
        mc1, mc2, mc3, mc4 = st.columns(4)
        mc1.metric("Termine gesamt", len(appts))
        mc2.metric("Hohe Risiko-Termine", sum(1 for a in appts if a['prediction'].risk_level in ['HIGH','CRITICAL']))
        mc3.metric("Warteliste", len(st.session_state.standby_list))
        mc4.metric("Agent-Aktionen", sum(1 for a in appts if a['agent_run']))

        st.markdown("---")

        for i, appt in enumerate(st.session_state.appointments):
            r = appt['prediction']
            risk_color_hex = {'LOW':'#22c55e','MEDIUM':'#f59e0b','HIGH':'#f97316','CRITICAL':'#ef4444'}[r.risk_level]
            prob_pct = r.noshow_probability

            with st.container():
                # Card header
                col_name, col_dt, col_type, col_risk, col_prob, col_btn = st.columns([2.5, 1.8, 1.5, 1.2, 1.5, 1.5])

                col_name.markdown(f"**{appt['name']}**  \n`{appt['id']}` · {appt['phone']}")
                col_dt.markdown(f"📅 {appt['date']}  \n🕐 {appt['time']} Uhr")
                col_type.markdown(f"🏥 {appt['type']}")
                col_risk.markdown(f"{RISK_EMOJI[r.risk_level]} **{RISK_LABEL[r.risk_level]}**")

                # Probability bar
                bar_color = risk_color_hex
                col_prob.markdown(f"**{prob_pct:.0%}** No-Show")
                col_prob.progress(prob_pct)

                if appt['status'] == 'reassigned':
                    col_btn.markdown(f"🔄 *Vergeben an {appt.get('reassigned_to','—')}*")
                elif appt['agent_run']:
                    col_btn.success("✅ Erledigt")
                else:
                    if col_btn.button("🤖 Agent starten", key=f"agent_{i}", type="primary" if r.risk_level in ['HIGH','CRITICAL'] else "secondary"):
                        st.session_state[f"show_agent_{i}"] = True
                        st.session_state.appointments[i]['agent_run'] = True
                        if r.risk_level in ['HIGH','CRITICAL'] and st.session_state.standby_list:
                            st.session_state.appointments[i]['status'] = 'reassigned'
                            st.session_state.appointments[i]['reassigned_to'] = st.session_state.standby_list[0]['name']
                        st.rerun()

                # Show agent trace if triggered
                if st.session_state.get(f"show_agent_{i}"):
                    steps, summary = simulate_agent(appt)
                    st.session_state[f"show_agent_{i}"] = False  # don't re-run

                    with st.expander(f"🤖 Agent-Protokoll für {appt['name']}", expanded=True):
                        for step in steps:
                            style_class = step['style']
                            if step['tag'] == 'THOUGHT':
                                st.markdown(f"""<div class="step-block">
                                  <span class="tag tag-purple">💭 GEDANKE</span><br/>{step['text']}</div>""",
                                  unsafe_allow_html=True)
                            elif step['tag'] == 'ACTION':
                                st.markdown(f"""<div class="step-block step-action">
                                  <span class="tag tag-cyan">⚡ AKTION</span><br/><code>{step['text']}</code></div>""",
                                  unsafe_allow_html=True)
                            else:
                                st.markdown(f"""<div class="step-block step-obs">
                                  <span class="tag tag-green">✅ ERGEBNIS</span><br/>{step['text']}</div>""",
                                  unsafe_allow_html=True)
                        st.success(summary)

                # Risk factors (collapsible)
                with st.expander("📊 Risikofaktoren & ML-Details", expanded=False):
                    fc1, fc2 = st.columns(2)
                    with fc1:
                        st.markdown("**Risikofaktoren:**")
                        for f in r.top_risk_factors:
                            st.markdown(f"• {f}")
                        st.markdown(f"**Empfehlung:** {r.recommendation}")
                    with fc2:
                        st.markdown(f"**95% Konfidenzintervall:** {r.confidence_interval[0]:.0%} – {r.confidence_interval[1]:.0%}")
                        st.markdown(f"**Modell-Empfehlung:** {r.recommendation}")

                st.divider()

        if st.button("🗑️ Alle Termine löschen", type="secondary"):
            st.session_state.appointments = []
            st.rerun()

# ─────────────────────────────────────────────────────────────────────────────
# TAB 2 — Warteliste
# ─────────────────────────────────────────────────────────────────────────────
with tab2:
    st.markdown("### ⏳ Warteliste — Patienten die einspringen können")
    st.markdown("Diese Patienten werden automatisch kontaktiert wenn ein Termin frei wird.")

    with st.form("add_standby", clear_on_submit=True):
        sc1, sc2, sc3 = st.columns(3)
        sb_name  = sc1.text_input("Name")
        sb_phone = sc2.text_input("Telefon")
        sb_cond  = sc3.text_input("Grund / Beschwerde")
        if st.form_submit_button("➕ Zur Warteliste hinzufügen"):
            if sb_name:
                st.session_state.standby_list.append({
                    "name": sb_name, "phone": sb_phone or "—",
                    "condition": sb_cond or "—",
                    "wait_since": datetime.today().strftime("%Y-%m-%d")
                })
                log_action("⏳", f"**{sb_name}** zur Warteliste hinzugefügt.")
                st.rerun()

    st.markdown("---")
    if not st.session_state.standby_list:
        st.info("Warteliste ist leer.")
    else:
        for j, p in enumerate(st.session_state.standby_list):
            c1, c2, c3, c4, c5 = st.columns([2, 2, 2, 1.5, 1])
            c1.markdown(f"**{p['name']}**")
            c2.markdown(p['phone'])
            c3.markdown(p['condition'])
            c4.markdown(f"Wartet seit: {p.get('wait_since','—')}")
            if c5.button("❌", key=f"rm_sb_{j}"):
                st.session_state.standby_list.pop(j)
                st.rerun()

# ─────────────────────────────────────────────────────────────────────────────
# TAB 3 — Action Log
# ─────────────────────────────────────────────────────────────────────────────
with tab3:
    st.markdown("### 📋 Aktivitätsprotokoll")
    if not st.session_state.action_log:
        st.info("Noch keine Aktivitäten.")
    else:
        for entry in st.session_state.action_log:
            st.markdown(entry)
        if st.button("🗑️ Log leeren"):
            st.session_state.action_log = []
            st.rerun()

# ── Footer metrics bar ────────────────────────────────────────────────────────
st.markdown("---")
m = predictor.get_metrics()
st.caption(
    f"ML-Modell: Random Forest · ROC-AUC {m['roc_auc']:.3f} · "
    f"Genauigkeit {m['accuracy']:.1%} · "
    f"Trainiert auf 5.000 Terminen · "
    f"CV-AUC {m.get('cv_auc_mean',0):.3f} ± {m.get('cv_auc_std',0):.3f}"
)
