"""
LangChain Agentic Workflow for No-Show Management.

Tools:
  1. send_reminder        — Sends SMS/email reminder to patient
  2. call_patient         — Initiates a phone call check-in
  3. find_standby_patient — Finds a waiting-list patient to fill the slot
  4. reassign_appointment — Reassigns appointment to standby patient
  5. log_case             — Logs the incident to the CRM
  6. notify_clinic_staff  — Notifies reception/doctor of status change
"""

import json
import random
import time
from datetime import datetime, timedelta
from typing import Any

from langchain.tools import tool
from langchain.agents import AgentExecutor, create_react_agent
from langchain_core.prompts import PromptTemplate
from langchain_anthropic import ChatAnthropic

# ---------------------------------------------------------------------------
# Simulated backend state (in-memory for demo)
# ---------------------------------------------------------------------------
STANDBY_LIST = [
    {"patient_id": "P99001", "name": "Hans Müller",    "phone": "+43 664 111 2233", "condition": "Checkup"},
    {"patient_id": "P99002", "name": "Sarah Bauer",    "phone": "+43 664 333 4455", "condition": "Follow-up"},
    {"patient_id": "P99003", "name": "Thomas Hofer",   "phone": "+43 699 555 6677", "condition": "Lab results"},
    {"patient_id": "P99004", "name": "Maria Fischer",  "phone": "+43 676 777 8899", "condition": "Referral"},
]

ACTION_LOG = []

def _log(action: str, details: str):
    ts = datetime.now().strftime("%H:%M:%S")
    ACTION_LOG.append({"time": ts, "action": action, "details": details})


# ---------------------------------------------------------------------------
# LangChain Tools
# ---------------------------------------------------------------------------

@tool
def send_reminder(patient_id: str, patient_name: str, appointment_time: str, channel: str = "SMS") -> str:
    """
    Send an appointment reminder to a patient via SMS or email.
    Args:
        patient_id: Unique patient identifier
        patient_name: Full name of the patient
        appointment_time: Appointment datetime string
        channel: 'SMS' or 'Email'
    Returns confirmation string.
    """
    time.sleep(0.3)  # simulate API call
    msg = f"[{channel}] Sent reminder to {patient_name} ({patient_id}) for appointment at {appointment_time}."
    _log("REMINDER_SENT", msg)
    return f"✅ {msg}"


@tool
def call_patient(patient_id: str, patient_name: str, phone: str, reason: str) -> str:
    """
    Initiate an automated or manual phone call to the patient to confirm attendance or ask if they still need the slot.
    Args:
        patient_id: Patient ID
        patient_name: Full name
        phone: Phone number
        reason: Reason for the call (e.g., 'Confirm attendance', 'Offer reschedule')
    Returns patient response simulation.
    """
    time.sleep(0.4)
    responses = [
        "Patient confirmed they will attend.",
        "Patient cannot attend — requested reschedule for next week.",
        "Patient cannot attend — slot can be reassigned.",
        "No answer — voicemail left.",
        "Patient will be 20 minutes late — confirmed attendance.",
    ]
    response = random.choice(responses)
    msg = f"📞 Called {patient_name} ({phone}) — Reason: {reason}. Response: {response}"
    _log("PATIENT_CALLED", msg)
    return msg


@tool
def find_standby_patient(appointment_type: str, slot_time: str) -> str:
    """
    Search the waiting list for a patient who can fill a freed-up appointment slot.
    Args:
        appointment_type: Type of appointment (e.g. 'General', 'Specialist')
        slot_time: The available time slot
    Returns JSON with standby patient details or empty list.
    """
    time.sleep(0.3)
    candidates = random.sample(STANDBY_LIST, min(2, len(STANDBY_LIST)))
    result = {
        "slot_time": slot_time,
        "appointment_type": appointment_type,
        "candidates": candidates
    }
    _log("STANDBY_SEARCH", f"Found {len(candidates)} standby candidates for {slot_time}")
    return json.dumps(result, ensure_ascii=False)


@tool
def reassign_appointment(original_patient_id: str, standby_patient_id: str,
                          standby_patient_name: str, slot_time: str) -> str:
    """
    Reassign an appointment from the original patient to a standby patient from the waiting list.
    Args:
        original_patient_id: The patient who will not attend
        standby_patient_id: The new patient from the standby list
        standby_patient_name: Name of the standby patient
        slot_time: Appointment time slot
    Returns confirmation.
    """
    time.sleep(0.3)
    msg = (f"🔄 Slot {slot_time} reassigned: {original_patient_id} → "
           f"{standby_patient_name} ({standby_patient_id}). "
           f"Confirmation SMS sent to {standby_patient_name}.")
    _log("APPOINTMENT_REASSIGNED", msg)
    return f"✅ {msg}"


@tool
def log_case(patient_id: str, risk_level: str, action_taken: str, outcome: str) -> str:
    """
    Log the no-show management case to the clinic CRM for audit and reporting.
    Args:
        patient_id: Patient ID
        risk_level: Predicted risk level (LOW/MEDIUM/HIGH/CRITICAL)
        action_taken: Summary of actions taken
        outcome: Final outcome (e.g. 'Patient confirmed', 'Slot reassigned')
    Returns CRM ticket ID.
    """
    ticket_id = f"NSA-{datetime.now().strftime('%Y%m%d')}-{random.randint(1000,9999)}"
    msg = f"📋 CRM Case logged: Ticket {ticket_id} | Patient {patient_id} | Risk: {risk_level} | {outcome}"
    _log("CASE_LOGGED", msg)
    return f"✅ {msg}"


@tool
def notify_clinic_staff(role: str, message: str, urgency: str = "NORMAL") -> str:
    """
    Send an internal notification to clinic staff (receptionist, doctor, nurse).
    Args:
        role: Staff role to notify ('Reception', 'Doctor', 'Nurse')
        message: Notification message content
        urgency: 'NORMAL' or 'URGENT'
    Returns confirmation.
    """
    time.sleep(0.2)
    emoji = "🚨" if urgency == "URGENT" else "📬"
    msg = f"{emoji} [{urgency}] Notified {role}: {message}"
    _log("STAFF_NOTIFIED", msg)
    return f"✅ {msg}"


# ---------------------------------------------------------------------------
# Agent setup
# ---------------------------------------------------------------------------

TOOLS = [send_reminder, call_patient, find_standby_patient,
         reassign_appointment, log_case, notify_clinic_staff]

AGENT_PROMPT = PromptTemplate.from_template("""
You are MedAgent, an AI-powered No-Show Management Agent for a medical clinic.
Your goal is to minimize appointment slot waste and patient disruption by executing
a precise, multi-step workflow based on the ML model's no-show risk prediction.

You have access to these tools:
{tools}

Tool names: {tool_names}

PATIENT CONTEXT:
{patient_context}

ML PREDICTION:
- No-show probability: {noshow_probability:.1%}
- Risk level: {risk_level}
- Confidence interval: {confidence_interval}
- Top risk factors: {risk_factors}
- Model recommendation: {recommendation}

INSTRUCTIONS:
Based on the risk level, execute the appropriate workflow:

LOW risk (< 30%): Send a standard reminder only.
MEDIUM risk (30-50%): Send reminder + log the case.
HIGH risk (50-70%): Send reminder → Call patient to confirm → If cannot attend: find standby + reassign + notify staff + log.
CRITICAL risk (> 70%): Immediately call patient → Find standby patient → Reassign slot → Notify doctor urgently → Log case.

Always end with logging the case and a clear summary of what happened.
Be concise but thorough. Take decisive actions.

Begin!

{agent_scratchpad}
""")


def create_noshow_agent(api_key: str | None = None):
    llm = ChatAnthropic(
        model="claude-sonnet-4-6",
        max_tokens=2000,
        temperature=0,
        anthropic_api_key=api_key
    )
    agent = create_react_agent(llm, TOOLS, AGENT_PROMPT)
    executor = AgentExecutor(
        agent=agent,
        tools=TOOLS,
        verbose=True,
        max_iterations=12,
        handle_parsing_errors=True,
        return_intermediate_steps=True
    )
    return executor


def run_noshow_workflow(prediction_result, patient_info: dict,
                         appointment_info: dict, api_key: str | None = None) -> dict:
    """
    Main entry point: runs the LangChain agent for a given patient prediction.
    Returns dict with output, steps, and action log.
    """
    ACTION_LOG.clear()

    patient_context = (
        f"Patient: {patient_info.get('name', 'Unknown')} | "
        f"ID: {prediction_result.patient_id} | "
        f"Phone: {patient_info.get('phone', 'N/A')} | "
        f"Appointment: {appointment_info.get('type', 'N/A')} at "
        f"{appointment_info.get('time', 'N/A')}"
    )

    executor = create_noshow_agent(api_key)

    result = executor.invoke({
        "patient_context": patient_context,
        "noshow_probability": prediction_result.noshow_probability,
        "risk_level": prediction_result.risk_level,
        "confidence_interval": f"{prediction_result.confidence_interval[0]:.1%} – {prediction_result.confidence_interval[1]:.1%}",
        "risk_factors": ", ".join(prediction_result.top_risk_factors),
        "recommendation": prediction_result.recommendation,
    })

    steps = []
    for action, observation in result.get("intermediate_steps", []):
        steps.append({
            "thought": getattr(action, 'log', '').strip(),
            "tool": action.tool,
            "tool_input": action.tool_input,
            "observation": str(observation)
        })

    return {
        "output": result.get("output", ""),
        "steps": steps,
        "action_log": list(ACTION_LOG)
    }
