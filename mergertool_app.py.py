"""
Charms -> Journi Date Merger
Replicates original notebook but uses Google Gemini AI instead of OpenAI to match children.
Install: pip install streamlit pandas openpyxl google-genai pydantic
Run:     streamlit run charms_journi_merger.py
"""

import io
from google import genai
from google.genai import types
from pydantic import BaseModel, Field
from typing import List, Literal, Optional
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Charms -> Journi Merger", layout="wide", page_icon="👶")
st.title("👶 Charms → Journi Date Merger")
st.caption("Upload Charms and Journi. Gemini AI matches children by name (no Map file needed), then the latest date from either system is kept.")

# ── The 33 date columns from the original notebook ────────────────────────────
DATE_COLS = [
    "Appendix 4",
    "Care plan received from LA",
    "Care Plan Requested",
    "Parents Evening",
    "Pep meetings",
    "Childrens Guide given to child",
    "Consent to medical treatment",
    "Delegated Authority agreed with LA",
    "Health Plan attached",
    "Immunisations up to date",
    "Individual Risk Safety Plan (IRSP)",
    "Placement Risk Assessment form",
    "Appointment with dentist",
    "Appointment with Optician",
    "Structured Activities",
    "Child-young person has a bank account",
    "Employment",
    "Looked After Care Medical",
    "Placement Planning Meeting",
    "Looked After Care Placement Plan received from LA",
    "Placement Progress Report",
    "Placement Plan Minutes-Agreement",
    "Placement Stability-Disruption meeting",
    "Holiday with Foster Carers",
    "Registered with dentist",
    "Registered with GP",
    "Registered with optician",
    "Looked After Child Review",
    "Looked After Child Review Report Completed by SSW",
    "Wishes and Feelings of the Child-Young Person",
    "Life Story Work- Memorabilia",
    "Pathway plan",
    "School Reports",
]

# ── Pydantic Schema for Structured Gemini Outputs ───────────────────────────
class ChildMatch(BaseModel):
    charms_name: str = Field(description="The exact charms name provided in the list.")
    journi_match: Optional[str] = Field(None, description="The exact matching journi name from the list. If no match exists, return null.")
    confidence: Literal["high", "medium", "low", "none"] = Field(description="Confidence rating: high (certain), medium (very likely), low (uncertain), none (no match found).")
    reason: str = Field(description="A brief explanation for why this match or non-match decision was made.")

class ChildMatchList(BaseModel):
    matches: List[ChildMatch]

# ── AI: detect which column holds the child name ──────────────────────────────
def ai_detect_name_column(headers, sample_rows, file_label, client, selected_model):
    sample_text = "\n".join(
        f"  Row {i+1}: " + ", ".join(f"{k}={repr(v)}" for k, v in row.items())
        for i, row in enumerate(sample_rows[:6])
    )

    prompt = (
        f'Social care spreadsheet called "{file_label}".\n'
        f"Columns: {headers}\n"
        f"Sample rows:\n{sample_text}\n\n"
        "Which column contains the CHILD'S name (not carer, not ID, not date)? "
        "Reply with ONLY the exact column name."
    )

    response = client.models.generate_content(
        model=selected_model,
        contents=prompt
    )

    detected = response.text.strip().strip('"').strip("'")

    if detected in headers:
        return detected

    for h in headers:
        if detected.lower() in h.lower() or h.lower() in detected.lower():
            return h

    return headers[0]

# ── AI: match every Charms child to a Journi child ───────────────────────────
def ai_match_children(charms_names, journi_names, client, selected_model):
    charms_list = "\n".join(f"{i+1}. {n}" for i, n in enumerate(charms_names))
    journi_list = "\n".join(f"{i+1}. {n}" for i, n in enumerate(journi_names))

    prompt = (
        "You are matching children's names between two social care systems: Charms and Journi.\n\n"
        "The two systems may store names differently:\n"
        "- One may use Surname, Firstname; the other Firstname Lastname\n"
        "- Names may have spelling differences, missing middle names, or nicknames\n"
        "- Some children exist in only one system — leave journi_match as null for those\n\n"
        f"CHARMS CHILDREN:\n{charms_list}\n\n"
        f"JOURNI CHILDREN:\n{journi_list}\n\n"
        "Match each Charms child to their Journi entry. Populate the requested JSON schema tracking your choices."
    )

    response = client.models.generate_content(
        model=selected_model,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=ChildMatchList,
            temperature=0.0
        )
    )
    
    structured_data = ChildMatchList.model_validate_json(response.text)
    return [match.model_dump() for match in structured_data.matches]

# ── Core merge — mirrors notebook steps 5-7 exactly ──────────────────────────
def run_merge(charms, journi, charms_col, journi_col, ai_matches, skip_low, date_cols):
    journi_updated = journi.copy()
    journi_index = {str(v).strip(): i for i, v in enumerate(journi[journi_col])}
    log_rows = []

    for match in ai_matches:
        c_name = str(match.get("charms_name", "")).strip()
        j_name = match.get("journi_match")
        conf   = str(match.get("confidence", "none")).lower()
        reason = match.get("reason", "")

        if not j_name or j_name == "null" or conf == "none":
            log_rows.append({"Child (Charms)": c_name, "Child (Journi)": "—",
                              "Confidence": "❌ No match", "Reason": reason, "Dates updated": ""})
            continue

        if skip_low and conf == "low":
            log_rows.append({"Child (Charms)": c_name, "Child (Journi)": j_name,
                              "Confidence": "🟠 Low (skipped)", "Reason": reason,
                              "Dates updated": "Skipped — low confidence"})
            continue

        # Find Charms row
        c_mask = charms[charms_col].astype(str).str.strip() == c_name
        if not c_mask.any():
            log_rows.append({"Child (Charms)": c_name, "Child (Journi)": j_name,
                              "Confidence": conf_label(conf), "Reason": reason,
                              "Dates updated": "⚠️ Charms row not found"})
            continue

        c_row = charms[c_mask].iloc[0]

        # Find Journi row
        j_idx = journi_index.get(str(j_name).strip())
        if j_idx is None:
            log_rows.append({"Child (Charms)": c_name, "Child (Journi)": j_name,
                              "Confidence": conf_label(conf), "Reason": reason,
                              "Dates updated": "⚠️ Journi row not found"})
            continue

        # Steps 5-7 from notebook: parse both dates, keep max, write back
        updated_cols = []

        for col in date_cols:
            charms_val = (
                pd.to_datetime(c_row[col], errors="coerce", dayfirst=True)
                if col in charms.columns else pd.NaT
            )

            journi_val = (
                pd.to_datetime(journi_updated.at[j_idx, col], errors="coerce", dayfirst=True)
                if col in journi_updated.columns else pd.NaT
            )

            if pd.isnull(charms_val) and pd.isnull(journi_val):
                latest = pd.NaT
            elif pd.isnull(charms_val):
                latest = journi_val
            elif pd.isnull(journi_val):
                latest = charms_val
            else:
                latest = max(charms_val, journi_val)

            formatted = latest.strftime("%d/%m/%Y") if pd.notnull(latest) else ""

            if col not in journi_updated.columns:
                journi_updated[col] = ""

            old_val = str(journi_updated.at[j_idx, col]).strip()
            journi_updated.at[j_idx, col] = formatted

            if formatted and formatted != old_val:
                updated_cols.append(col)

        log_rows.append({
            "Child (Charms)": c_name,
            "Child (Journi)": j_name,
            "Confidence": conf_label(conf),
            "Reason": reason,
            "Dates updated": ", ".join(updated_cols) if updated_cols else "No dates changed",
        })

    return journi_updated, pd.DataFrame(log_rows)

def conf_label(c):
    return {
        "high": "🟢 High",
        "medium": "🟡 Medium",
        "low": "🟠 Low",
        "none": "❌ No match"
    }.get(c, "❌ No match")

def status_colour(val):
    if "High"   in str(val):
        return "background-color:#1a3a1a;color:#3fb950"
    if "Medium" in str(val):
        return "background-color:#2d2500;color:#d29922"
    if "Low"    in str(val):
        return "background-color:#2d1800;color:#e07020"
    return "background-color:#2d1010;color:#f85149"

def load_file(f):
    if f is None:
        return None

    return pd.read_csv(f) if f.name.endswith(".csv") else pd.read_excel(f)

# ─────────────────────────────────────────────────────────────────────────────
# UI
# ─────────────────────────────────────────────────────────────────────────────

st.header("🔑 Gemini API Key")

api_key = st.text_input(
    "Paste your Gemini API key",
    type="password",
    placeholder="AIzaSy...",
    help="Never stored — lives only in memory for this session."
)

if api_key:
    st.success("API key entered ✅")

selected_model = st.selectbox(
    "Choose Gemini Model",
    ["gemini-2.5-flash", "gemini-2.5-pro"],
    index=0,
    help="Flash is highly efficient and recommended for speed. Pro excels at trickier string reasoning tasks."
)

st.divider()
st.header("1️⃣ Upload files")

col1, col2 = st.columns(2)

with col1:
    charms_file = st.file_uploader(
        "📂 Charms file (.xlsx / .csv)",
        type=["xlsx", "xls", "csv"]
    )

with col2:
    journi_file = st.file_uploader(
        "📂 Journi file (.xlsx / .csv)",
        type=["xlsx", "xls", "csv"]
    )

charms_df = load_file(charms_file)
journi_df = load_file(journi_file)

if charms_df is not None and journi_df is not None:

    c1, c2 = st.columns(2)

    with c1:
        st.info(f"**Charms:** {len(charms_df)} rows · {len(charms_df.columns)} columns")

    with c2:
        st.info(f"**Journi:** {len(journi_df)} rows · {len(journi_df.columns)} columns")

    with st.expander("👁️ Preview uploaded data"):
        t1, t2 = st.tabs(["Charms (first 10 rows)", "Journi (first 10 rows)"])

        with t1:
            st.dataframe(charms_df.head(10), use_container_width=True)

        with t2:
            st.dataframe(journi_df.head(10), use_container_width=True)

    st.divider()
    st.header("2️⃣ Detect child name columns")

    if "charms_col" not in st.session_state:
        st.session_state["charms_col"] = charms_df.columns[0]

    if "journi_col" not in st.session_state:
        st.session_state["journi_col"] = journi_df.columns[0]

    if not api_key:
        st.warning("Enter your API key above first.")

    else:
        if st.button("🤖 Auto-detect name columns with AI", type="secondary"):
            with st.spinner("Gemini is reading your column headers and sample rows..."):
                try:
                    _client = genai.Client(api_key=api_key)

                    st.session_state["charms_col"] = ai_detect_name_column(
                        charms_df.columns.tolist(),
                        charms_df.head(6).to_dict(orient="records"),
                        "Charms",
                        _client,
                        selected_model
                    )

                    st.session_state["journi_col"] = ai_detect_name_column(
                        journi_df.columns.tolist(),
                        journi_df.head(6).to_dict(orient="records"),
                        "Journi",
                        _client,
                        selected_model
                    )

                    st.success(
                        f"Detected → Charms: **{st.session_state['charms_col']}** | "
                        f"Journi: **{st.session_state['journi_col']}**"
                    )

                except Exception as e:
                    st.error("Column detection failed.")
                    st.exception(e)

    dc1, dc2 = st.columns(2)

    with dc1:
        charms_name_col = st.selectbox(
            "Child name column — Charms",
            charms_df.columns.tolist(),
            index=list(charms_df.columns).index(st.session_state["charms_col"])
            if st.session_state["charms_col"] in charms_df.columns else 0
        )

        st.caption(
            "Samples: " + " | ".join(
                charms_df[charms_name_col].dropna().astype(str).head(5).tolist()
            )
        )

    with dc2:
        journi_name_col = st.selectbox(
            "Child name column — Journi",
            journi_df.columns.tolist(),
            index=list(journi_df.columns).index(st.session_state["journi_col"])
            if st.session_state["journi_col"] in journi_df.columns else 0
        )

        st.caption(
            "Samples: " + " | ".join(
                journi_df[journi_name_col].dropna().astype(str).head(5).tolist()
            )
        )

    st.divider()
    st.header("3️⃣ Settings")

    sc1, sc2 = st.columns([1, 2])

    with sc1:
        skip_low = st.toggle(
            "Skip low-confidence matches",
            value=True,
            help="Recommended — avoids writing wrong dates for uncertain matches."
        )

        st.caption(
            "🟢 High — certain\n\n"
            "🟡 Medium — very likely\n\n"
            "🟠 Low — uncertain\n\n"
            "❌ No match — child only in one system"
        )

    with sc2:
        available_date_cols = [
            c for c in DATE_COLS
            if c in charms_df.columns or c in journi_df.columns
        ]

        missing_date_cols = [
            c for c in DATE_COLS
            if c not in available_date_cols
        ]

        use_all = st.checkbox("Use all available date columns", value=True)

        date_cols_to_use = (
            available_date_cols
            if use_all else st.multiselect(
                "Select date columns",
                available_date_cols,
                default=available_date_cols
            )
        )

        st.caption(f"{len(available_date_cols)} of 33 date columns found in your files.")

        if missing_date_cols:
            with st.expander(f"ℹ️ {len(missing_date_cols)} columns not found in either file"):
                st.write(missing_date_cols)

    st.divider()
    st.header("4️⃣ Run merge")

    if not api_key:
        st.warning("⬆️ Enter your Gemini API key at the top to enable the merge.")

    elif not date_cols_to_use:
        st.warning("Select at least one date column.")

    elif st.button("⚡ Match children with Gemini AI & update dates", type="primary"):

        charms_names = (
            charms_df[charms_name_col]
            .dropna()
            .astype(str)
            .str.strip()
            .tolist()
        )

        journi_names = (
            journi_df[journi_name_col]
            .dropna()
            .astype(str)
            .str.strip()
            .tolist()
        )

        _client = genai.Client(api_key=api_key)

        # Step A: AI matches
        with st.spinner(
            f"🤖 Gemini is matching {len(charms_names)} Charms children "
            f"against {len(journi_names)} Journi children..."
        ):
            try:
                ai_results = ai_match_children(
                    charms_names,
                    journi_names,
                    _client,
                    selected_model
                )

            except Exception as e:
                st.error("AI name matching failed — check your API key and try again.")
                st.exception(e)
                st.stop()

        st.success(f"✅ Gemini returned {len(ai_results)} match decisions.")

        with st.expander("🤖 Gemini match decisions (before dates are applied)"):
            ai_df = pd.DataFrame(ai_results)

            def col_conf(val):
                v = str(val).lower()

                if v == "high":
                    return "background-color:#1a3a1a;color:#3fb950"

                if v == "medium":
                    return "background-color:#2d2500;color:#d29922"

                if v == "low":
                    return "background-color:#2d1800;color:#e07020"

                return "background-color:#2d1010;color:#f85149"

            st.dataframe(
                ai_df.style.map(col_conf, subset=["confidence"]),
                use_container_width=True,
                height=350
            )

        # Step B: apply date logic
        with st.spinner("📅 Applying latest-date logic to matched children..."):
            try:
                output_df, log_df = run_merge(
                    charms_df,
                    journi_df,
                    charms_name_col,
                    journi_name_col,
                    ai_results,
                    skip_low,
                    date_cols_to_use
                )

            except Exception as e:
                st.error("Date merge step failed.")
                st.exception(e)
                st.stop()

        high_med = log_df["Confidence"].str.contains("High|Medium").sum()
        low_skip = log_df["Confidence"].str.contains("Low").sum()
        no_match = log_df["Confidence"].str.contains("No match").sum()

        st.success(
            "✅ Journi_updated.xlsx ready — all original columns kept, only date fields updated."
        )

        m1, m2, m3, m4 = st.columns(4)

        m1.metric("Charms children", len(charms_df))
        m2.metric("Matched (H + M)", int(high_med))
        m3.metric("Low / No match", int(low_skip + no_match))
        m4.metric("Date cols updated", len(date_cols_to_use))

        st.subheader("Match log")

        st.dataframe(
            log_df.style.map(status_colour, subset=["Confidence"]),
            use_container_width=True,
            height=400
        )

        with st.expander("👁️ Preview output (first 20 rows)"):
            st.dataframe(output_df.head(20), use_container_width=True)

        buffer = io.BytesIO()

        with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
            output_df.to_excel(writer, index=False, sheet_name="Journi_updated")

        buffer.seek(0)

        st.download_button(
            label="⬇️ Download Journi_updated.xlsx",
            data=buffer,
            file_name="Journi_updated.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )

else:
    st.info("⬆️ Upload both Charms and Journi files above to get started.")