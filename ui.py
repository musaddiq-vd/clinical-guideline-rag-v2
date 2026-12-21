"""Simple Streamlit UI for Clinical Guideline Compliance & Deviation Audit."""

from __future__ import annotations

import json
import os
import requests
import streamlit as st

st.set_page_config(page_title="Clinical Guideline Compliance Auditor", layout="wide")

PRESETS = {
    "1. Severe Asthma — Discharged Early (Deviation)": {
        "age_months": 48,
        "setting": "ED",
        "chief_complaint": "Acute asthma exacerbation, PRAM 9",
        "clinical_findings": "SpO2 90% on room air",
        "comorbidities": [],
        "treatment_given": "Given inhaled albuterol only; discharged home after 1 hour without systemic steroids.",
    },
    "2. Adolescent Severe Asthma — PICU (Compliant)": {
        "age_months": 144,
        "setting": "ED",
        "chief_complaint": "Severe asthma exacerbation, PRAM 10",
        "clinical_findings": "SpO2 89%, suprasternal retractions, widespread decreased air entry, full past history & exam documented",
        "comorbidities": [],
        "treatment_given": "Given IV Methylprednisolone 80mg within 30 min, IV MgSO4 after hydration with BP every 5 min, admitted to PICU.",
    },
    "3. Cystic Fibrosis Exclusion (Not Eligible)": {
        "age_months": 84,
        "setting": "ED",
        "chief_complaint": "Acute wheezing",
        "clinical_findings": "SpO2 92%",
        "comorbidities": ["Cystic fibrosis"],
        "treatment_given": "Inhaled albuterol given.",
    },
    "4. Intubation & >6h Albuterol (Drug/Lab Deviation)": {
        "age_months": 72,
        "setting": "PICU",
        "chief_complaint": "Life-threatening asthma requiring intubation",
        "clinical_findings": "Refractory hypoxemia, hourly albuterol for 8 hours",
        "comorbidities": [],
        "treatment_given": "Used Morphine for intubation sedation; no potassium check ordered despite 8 hours of hourly albuterol.",
    },
}

st.title("Clinical Guideline Compliance & Deviation Auditor")
st.caption("Azure Functions (`/api/audit`) + Azure AI Search (`cles-v3`) + Section-by-Section LLM Audit")

with st.sidebar:
    st.header("API Configuration")
    api_url = st.text_input(
        "Audit Endpoint URL",
        value=os.getenv(
            "AUDIT_API_URL",
            "https://func-guideline-v3-m268.azurewebsites.net/api/audit",
        ),
    )
    func_key = st.text_input("Function Key (`x-functions-key`)", type="password")

    st.divider()
    st.header("Quick Demo Presets")
    selected_preset = st.selectbox("Load Sample Patient", list(PRESETS.keys()))
    if st.button("Load Preset", use_container_width=True):
        st.session_state["preset_data"] = PRESETS[selected_preset]

data = st.session_state.get("preset_data", PRESETS["1. Severe Asthma — Discharged Early (Deviation)"])

col_left, col_right = st.columns([1, 1.3], gap="large")

with col_left:
    st.subheader("Patient Context & Treatment Given")
    age_months = st.number_input("Age (months)", min_value=0, max_value=1200, value=int(data["age_months"]))
    setting = st.selectbox(
        "Care Setting",
        ["ED", "ED Observation Unit", "General Pediatric wards", "PICU"],
        index=["ED", "ED Observation Unit", "General Pediatric wards", "PICU"].index(data["setting"])
        if data["setting"] in ["ED", "ED Observation Unit", "General Pediatric wards", "PICU"]
        else 0,
    )
    chief_complaint = st.text_input("Chief Complaint", value=data["chief_complaint"])
    clinical_findings = st.text_area("Clinical Findings / Vitals", value=data["clinical_findings"], height=90)
    comorb_str = st.text_input(
        "Comorbidities (comma-separated)",
        value=", ".join(data["comorbidities"]),
    )
    treatment_given = st.text_area("Treatment / Care Given", value=data["treatment_given"], height=120)

    run_btn = st.button("Run Compliance Audit", type="primary", use_container_width=True)

with col_right:
    st.subheader("Compliance & Deviation Report")
    if run_btn:
        if not func_key.strip():
            st.warning("Please enter the Function Key in the left sidebar to call the live Azure Function.")
        else:
            payload = {
                "age_months": int(age_months),
                "setting": setting,
                "chief_complaint": chief_complaint,
                "clinical_findings": clinical_findings,
                "comorbidities": [c.strip() for c in comorb_str.split(",") if c.strip()],
                "treatment_given": treatment_given,
            }
            with st.status("Running LangGraph Compliance Agent...", expanded=True) as status_box:
                st.write("1. Fetching matching guideline & checking eligibility (`cles-v3`)...")
                st.write("2. Fetching clinical sections & auditing deviations in parallel...")
                st.write("3. Checking Reflector (Satisfied vs Re-Retrieve) & building report...")
                try:
                    resp = requests.post(
                        api_url,
                        headers={"x-functions-key": func_key.strip(), "Content-Type": "application/json"},
                        json=payload,
                        timeout=60,
                    )
                    resp.raise_for_status()
                    st.session_state["last_result"] = resp.json()
                    status_box.update(label="LangGraph Audit Complete", state="complete", expanded=False)
                except Exception as exc:
                    status_box.update(label="API Error", state="error", expanded=True)
                    st.error(f"API Error: {exc}")

    res = st.session_state.get("last_result")
    if res and "audit" in res:
        audit = res["audit"]
        m1, m2, m3 = st.columns(3)
        m1.metric("Guideline", f"{audit['guideline_id']} (v{audit['version'] or '-'})")
        m2.metric("Eligible", "Yes" if audit["is_eligible"] else "No")
        m3.metric("Overall Status", audit["overall_status"])

        if audit["is_eligible"]:
            st.success(f"**Eligibility:** {audit['eligibility_reason']}")
        else:
            st.error(f"**Excluded:** {audit['eligibility_reason']}")

        # Visual Connected Agent Execution Flow
        steps_list = audit.get("agent_steps", [])
        re_retrieved = any("re-retriev" in s.lower() and "0 new" not in s.lower() for s in steps_list)
        sec_count = len(audit.get("section_audits", []))

        st.markdown("#### Agent Execution Flow (LangGraph)")
        f1, a1, f2, a2, f3, a3, f4 = st.columns([2.2, 0.4, 2.5, 0.4, 2.4, 0.4, 2.1])
        with f1:
            st.info(f"**1. Fetch Guideline**\n\n`{audit['guideline_id']}`\n\nEligible: {'Yes' if audit['is_eligible'] else 'No'}")
        with a1:
            st.markdown("<div style='text-align:center;padding-top:28px;font-size:20px;'>➜</div>", unsafe_allow_html=True)
        with f2:
            st.info(f"**2. Parallel Audit**\n\n`{sec_count}` sections\n\n`ThreadPoolExecutor`")
        with a2:
            st.markdown("<div style='text-align:center;padding-top:28px;font-size:20px;'>➜</div>", unsafe_allow_html=True)
        with f3:
            if re_retrieved:
                st.warning("**3. Reflector Check**\n\nNot satisfied ↻\n\nRe-fetched & Re-audited")
            else:
                st.success("**3. Reflector Check**\n\nSatisfied ✓\n\nNo re-fetch needed")
        with a3:
            st.markdown("<div style='text-align:center;padding-top:28px;font-size:20px;'>➜</div>", unsafe_allow_html=True)
        with f4:
            if audit["overall_status"] == "Deviation Found":
                st.error(f"**4. Response**\n\n`{audit['overall_status']}`")
            elif audit["overall_status"] == "Compliant":
                st.success(f"**4. Response**\n\n`{audit['overall_status']}`")
            else:
                st.warning(f"**4. Response**\n\n`{audit['overall_status']}`")

        st.divider()

        for sec in audit.get("section_audits", []):
            status = sec["status"]
            icon = "✅" if status == "Compliant" else ("🚨" if status == "Deviation" else "⚪")
            with st.expander(f"{icon} {sec['section_path']} — {status} (`{sec['chunk_id']}`)", expanded=(status == "Deviation")):
                if sec.get("compliant_items"):
                    st.markdown("**Compliant:**")
                    for item in sec["compliant_items"]:
                        st.markdown(f"- {item}")
                if sec.get("deviations"):
                    st.markdown("**Deviations:**")
                    for dev in sec["deviations"]:
                        st.markdown(f"- :red[{dev}]")
                if not sec.get("compliant_items") and not sec.get("deviations"):
                    st.caption("Section not applicable to this patient context.")

        if audit.get("agent_steps"):
            with st.expander("Agent Reasoning & Trace Steps", expanded=True):
                for step in audit["agent_steps"]:
                    st.markdown(f"- {step}")

        with st.expander("Raw JSON Response"):
            st.code(json.dumps(res, indent=2), language="json")
    else:
        st.info("Enter patient details (or load a preset) and click **Run Compliance Audit**.")
