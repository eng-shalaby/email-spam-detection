"""Streamlit SIEM-style SOC console for Email Spam Detection.

Pages:
- SOC Investigation (default): upload a .eml/.txt file or paste an
  email, and inspect it like a SIEM alert - verdict, risk score,
  headers, authentication heuristics, indicators of compromise,
  keyword analysis, top model features, timeline and raw email.
- Single Prediction: paste a subject and body for a quick verdict.
- Batch Prediction: upload a CSV and download labelled predictions.
- Model Performance: test metrics, confusion matrix and ROC curve.
- Dataset Exploration: class balance, email length and top words.

The dashboard loads the saved model from models/ and never retrains.
Run with:  streamlit run app.py
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.config import (
    CONFUSION_MATRIX_PATH,
    METRICS_PATH,
    MODEL_INFO_PATH,
    MODEL_PATH,
    RAW_DATA_PATH,
    ROC_CURVE_PATH,
    SAMPLE_DATA_PATH,
)
from src.data_preprocessing import clean_text, load_dataset
from src.email_analysis import analyse_email
from src.predict import predict_batch, predict_text
from src.utils import load_artifacts

PROJECT_ROOT = Path(__file__).resolve().parent
SAMPLE_SPAM_PATH = PROJECT_ROOT / "data" / "sample_spam.eml"
SAMPLE_HAM_PATH = PROJECT_ROOT / "data" / "sample_ham.eml"

SOC_DARK_CSS = """
<style>
.stApp { background-color: #0b1220; color: #e2e8f0; }
section[data-testid="stSidebar"] { background-color: #0f172a; }
section[data-testid="stSidebar"] * { color: #e2e8f0; }
h1, h2, h3 { color: #f1f5f9; }
[data-testid="stMetricValue"] { color: #f8fafc; }
.verdict-spam { background-color: #7f1d1d; color: #fecaca; padding: 16px;
  border-radius: 10px; border: 1px solid #ef4444; }
.verdict-ham { background-color: #14532d; color: #bbf7d0; padding: 16px;
  border-radius: 10px; border: 1px solid #22c55e; }
.risk-critical { background-color: #7f1d1d; color: #ffffff; padding: 6px 12px;
  border-radius: 999px; font-weight: 700; }
.risk-high { background-color: #9a3412; color: #ffffff; padding: 6px 12px;
  border-radius: 999px; font-weight: 700; }
.risk-medium { background-color: #854d0e; color: #ffffff; padding: 6px 12px;
  border-radius: 999px; font-weight: 700; }
.risk-low { background-color: #14532d; color: #ffffff; padding: 6px 12px;
  border-radius: 999px; font-weight: 700; }
.soc-card { background-color: #111827; border: 1px solid #1f2937;
  border-radius: 10px; padding: 14px; }
</style>
"""

PAGES = [
    "SOC Investigation",
    "Single Prediction",
    "Batch Prediction",
    "Model Performance",
    "Dataset Exploration",
]
PAGE_KEYS = {
    "soc": "SOC Investigation",
    "single": "Single Prediction",
    "batch": "Batch Prediction",
    "performance": "Model Performance",
    "exploration": "Dataset Exploration",
}


st.set_page_config(
    page_title="Email Spam Detection - SOC Console",
    page_icon="Email",
    layout="wide",
)


@st.cache_resource
def get_artifacts():
    """Load the trained model and vectorizer once per session."""
    return load_artifacts()


@st.cache_data
def load_metrics() -> dict | None:
    if METRICS_PATH.exists():
        return json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    return None


@st.cache_data
def load_model_info() -> dict | None:
    if MODEL_INFO_PATH.exists():
        return json.loads(MODEL_INFO_PATH.read_text(encoding="utf-8"))
    return None


@st.cache_data
def load_exploration_data() -> pd.DataFrame | None:
    path = RAW_DATA_PATH if RAW_DATA_PATH.exists() else SAMPLE_DATA_PATH
    if not path.exists():
        return None
    try:
        return load_dataset(path)
    except Exception:
        return None


def _risk_badge(level: str) -> str:
    css = {
        "Critical": "risk-critical",
        "High": "risk-high",
        "Medium": "risk-medium",
        "Low": "risk-low",
    }.get(level, "risk-low")
    return f'<span class="{css}">{level.upper()}</span>'


def _run_soc_analysis(raw_text: str, source: str) -> dict | None:
    """Run model prediction plus SIEM analysis and store the result."""
    artifacts = get_artifacts()
    if artifacts is None:
        st.warning("No trained model found. Run `python -m src.train` first.")
        return None
    try:
        result = predict_text(raw_text)
    except Exception as exc:
        st.error(f"Prediction failed: {exc}")
        return None
    analysis = analyse_email(
        raw_text,
        result["spam_probability"],
        result["label"],
        result["top_features"],
    )
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    analysis["source"] = source
    analysis["analysed_at"] = now
    analysis["raw_text"] = raw_text
    st.session_state["soc_analysis"] = analysis
    st.session_state["soc_raw_text"] = raw_text
    return analysis


def _load_sample(kind: str) -> None:
    path = SAMPLE_SPAM_PATH if kind == "spam" else SAMPLE_HAM_PATH
    if not path.exists():
        st.warning(f"Sample file not found: {path}")
        return
    raw_text = path.read_text(encoding="utf-8", errors="replace")
    _run_soc_analysis(raw_text, f"Sample {kind.upper()} email ({path.name})")
    st.session_state["soc_auto_sample"] = kind


def _ensure_sample_from_query() -> None:
    try:
        params = st.query_params
        sample = params.get("sample", "")
    except Exception:
        return
    if sample in ("spam", "ham") and st.session_state.get("soc_auto_sample") != sample:
        _load_sample(sample)


def page_soc_investigation() -> None:
    st.header("SOC Investigation Console")
    st.write(
        "Upload an email file or paste an email. Every header, indicator "
        "and model signal is shown like a SIEM alert - nothing is hidden."
    )
    _ensure_sample_from_query()
    metrics = load_metrics()
    if metrics:
        col_a, col_b, col_c, col_d = st.columns(4)
        col_a.metric("Model accuracy", f"{metrics['accuracy']:.4f}")
        col_b.metric("F1 (spam)", f"{metrics['f1']:.4f}")
        col_c.metric("ROC-AUC", f"{metrics['roc_auc']:.4f}")
        col_d.metric("Test set", f"{metrics.get('n_test', 'unknown')} emails")

    st.subheader("1. Ingest email")
    left, right = st.columns([1, 1])
    with left:
        uploaded = st.file_uploader(
            "Upload an email file (.eml / .txt)", type=["eml", "txt"]
        )
        st.caption("The file is parsed locally. No data leaves this machine.")
    with right:
        subject = st.text_input(
            "Subject (paste mode)",
            placeholder="e.g. Congratulations, you have won $1,000,000",
            key="soc_subject",
        )
        body = st.text_area(
            "Body (paste mode)",
            height=140,
            placeholder="Paste the full email body here...",
            key="soc_body",
        )

    btn_col1, btn_col2, btn_col3, btn_col4 = st.columns(4)
    if btn_col1.button("Analyze email", type="primary", key="soc_analyze"):
        if uploaded is not None:
            raw = uploaded.read().decode("utf-8", errors="replace")
            _run_soc_analysis(raw, f"Uploaded file: {uploaded.name}")
        elif subject.strip() or body.strip():
            raw = f"Subject: {subject.strip()}\n\n{body.strip()}"
            _run_soc_analysis(raw, "Pasted subject + body")
        else:
            st.warning("Upload a file, or paste a subject or body first.")
    if btn_col2.button("Load sample SPAM", key="soc_sample_spam"):
        _load_sample("spam")
    if btn_col3.button("Load sample HAM", key="soc_sample_ham"):
        _load_sample("ham")
    if btn_col4.button("Clear investigation", key="soc_clear"):
        st.session_state.pop("soc_analysis", None)
        st.session_state.pop("soc_auto_sample", None)
        st.rerun()

    analysis = st.session_state.get("soc_analysis")
    if not analysis:
        st.info(
            "No email analysed yet. Upload a file, paste an email, or load "
            "a sample above. For screenshots, open this page with "
            "?page=soc&sample=spam or ?page=soc&sample=ham."
        )
        return

    st.divider()
    st.subheader("2. Verdict")
    is_spam = analysis["model_label"] == "spam"
    verdict_cls = "verdict-spam" if is_spam else "verdict-ham"
    verdict_word = "SPAM" if is_spam else "HAM"
    st.markdown(
        f'<div class="{verdict_cls}"><h2 style="margin:0;">Verdict: {verdict_word}</h2>'
        f'<p style="margin:4px 0 0;">Source: {analysis.get("source", "")} &nbsp;|&nbsp; '
        f'Analysed: {analysis.get("analysed_at", "")}</p></div>',
        unsafe_allow_html=True,
    )
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Spam probability", f"{analysis['spam_probability']:.2%}")
    m2.metric("Threat score", f"{analysis['threat_score']} / 100")
    m3.markdown(f"**Risk level**<br>{_risk_badge(analysis['risk_level'])}", unsafe_allow_html=True)
    m4.metric("Model label", analysis["model_label"].upper())
    st.progress(min(max(float(analysis["spam_probability"]), 0.0), 1.0))

    st.subheader("3. Email headers")
    headers = analysis["headers"]
    header_rows = [
        {"Header": name, "Value": value}
        for name, value in headers.items()
        if value
    ]
    if header_rows:
        st.dataframe(pd.DataFrame(header_rows), use_container_width=True, hide_index=True)
    else:
        st.info("No headers were present in the pasted text. Upload a .eml file to see full headers.")
    hops = analysis.get("received_hops", [])
    st.write(f"**Received chain ({len(hops)} hops):**")
    if hops:
        for i, hop in enumerate(hops, start=1):
            st.write(f"{i}. {hop}")
    else:
        st.write("No Received headers found.")

    st.subheader("4. Authentication checks (heuristic)")
    st.caption("Heuristic only: based on headers in this message. No DNS lookup was made.")
    auth = analysis["authentication"]
    auth_rows = [
        {"Check": "SPF", "Result": str(auth.get("spf", ""))},
        {"Check": "DKIM", "Result": str(auth.get("dkim", ""))},
        {"Check": "DMARC", "Result": str(auth.get("dmarc", ""))},
        {"Check": "From domain", "Result": str(auth.get("from_domain", "") or "-")},
        {"Check": "Reply-To domain", "Result": str(auth.get("reply_to_domain", "") or "-")},
        {"Check": "Reply-To mismatch", "Result": "YES - suspicious" if auth.get("reply_to_mismatch") else "No"},
        {"Check": "Display-name spoofing", "Result": "YES - suspicious" if auth.get("display_name_spoofing") else "No"},
    ]
    st.dataframe(pd.DataFrame(auth_rows), use_container_width=True, hide_index=True)
    if auth.get("reply_to_mismatch"):
        st.error("Reply-To domain differs from the From domain. This is a common phishing signal.")
    if auth.get("display_name_spoofing"):
        st.error("Display name looks like a trusted brand but the address does not match it.")

    st.subheader("5. Body analysis - suspicious keywords")
    keyword_counts = analysis["keyword_counts"]
    kw_rows = []
    for category, data in keyword_counts.items():
        terms = ", ".join(f"{t} ({c})" for t, c in data["terms"].items())
        kw_rows.append({"Category": category, "Hits": data["total"], "Matched terms": terms or "-"})
    st.dataframe(pd.DataFrame(kw_rows), use_container_width=True, hide_index=True)
    total_hits = sum(v["total"] for v in keyword_counts.values())
    st.metric("Total suspicious keyword hits", total_hits)
    st.markdown("**Body with suspicious keywords highlighted:**")
    st.markdown(
        f'<div class="soc-card">{analysis["body_highlighted_html"]}</div>',
        unsafe_allow_html=True,
    )

    st.subheader("6. Indicators of Compromise (IOCs)")
    indicators = analysis["indicators"]
    attachments = analysis.get("attachments", [])
    i1, i2, i3, i4, i5 = st.columns(5)
    i1.metric("URLs", len(indicators["urls"]))
    i2.metric("Domains", len(indicators["domains"]))
    i3.metric("IPv4", len(indicators["ipv4"]))
    i4.metric("Email addresses", len(indicators["email_addresses"]))
    i5.metric("Attachments", len(attachments))
    if indicators["urls"]:
        st.write("**URLs**")
        st.dataframe(pd.DataFrame({"URL": indicators["urls"]}), use_container_width=True, hide_index=True)
    if indicators["domains"]:
        st.write("**Domains**")
        st.dataframe(pd.DataFrame({"Domain": indicators["domains"]}), use_container_width=True, hide_index=True)
    if indicators["ipv4"]:
        st.write("**IPv4 addresses**")
        st.dataframe(pd.DataFrame({"IPv4": indicators["ipv4"]}), use_container_width=True, hide_index=True)
    if indicators["email_addresses"]:
        st.write("**Email addresses found in body**")
        st.dataframe(pd.DataFrame({"Email": indicators["email_addresses"]}), use_container_width=True, hide_index=True)
    if attachments:
        st.write("**Attachments**")
        st.dataframe(pd.DataFrame(attachments), use_container_width=True, hide_index=True)
    if not any([indicators["urls"], indicators["domains"], indicators["ipv4"], indicators["email_addresses"], attachments]):
        st.info("No URLs, IPs, email addresses or attachments were found in this email.")

    st.subheader("7. Why the model decided this - top TF-IDF features")
    top = analysis.get("top_features", [])
    if top:
        feat_df = pd.DataFrame(top, columns=["Feature", "Contribution"])
        st.dataframe(feat_df, use_container_width=True, hide_index=True)
        st.bar_chart(feat_df.set_index("Feature"))
    else:
        st.info("No decisive TF-IDF features were found for this email.")

    st.subheader("8. Analysis timeline")
    steps = [
        "Email ingested and parsed",
        "Headers extracted and Received chain parsed",
        "Indicators extracted (URLs, domains, IPs, addresses)",
        "Authentication heuristics checked",
        "Keyword analysis completed",
        "TF-IDF vectorisation and model inference",
        "Threat score computed and verdict assigned",
    ]
    for i, step in enumerate(steps, start=1):
        st.write(f"{i}. {step}")

    st.subheader("9. Analyst actions (visual only)")
    a1, a2, a3 = st.columns(3)
    if a1.button("Mark as phishing", key="soc_mark_phishing"):
        st.session_state["soc_marked"] = "phishing"
        st.success("Marked as phishing (recorded locally in this session only).")
    if a2.button("Add to blocklist", key="soc_blocklist"):
        domains = indicators["domains"]
        st.session_state["soc_blocked"] = domains
        st.success(f"Added {len(domains)} domain(s) to the session blocklist (visual only, no external call).")
    if st.session_state.get("soc_marked"):
        st.write(f"Marked: {st.session_state['soc_marked']}")
    if st.session_state.get("soc_blocked"):
        st.write(f"Session blocklist: {', '.join(st.session_state['soc_blocked']) or 'empty'}")

    report = {
        "verdict": analysis["model_label"],
        "spam_probability": analysis["spam_probability"],
        "threat_score": analysis["threat_score"],
        "risk_level": analysis["risk_level"],
        "source": analysis.get("source", ""),
        "analysed_at": analysis.get("analysed_at", ""),
        "headers": headers,
        "authentication": {k: str(v) for k, v in auth.items()},
        "indicators": indicators,
        "attachments": attachments,
        "keyword_counts": {k: v["total"] for k, v in keyword_counts.items()},
        "top_features": top,
    }
    st.download_button(
        "Export report (JSON)",
        data=json.dumps(report, indent=2).encode("utf-8"),
        file_name="soc_investigation_report.json",
        mime="application/json",
        key="soc_export_json",
    )
    ioc_rows = [{"type": "url", "value": v} for v in indicators["urls"]]
    ioc_rows += [{"type": "domain", "value": v} for v in indicators["domains"]]
    ioc_rows += [{"type": "ipv4", "value": v} for v in indicators["ipv4"]]
    st.download_button(
        "Export IOCs (CSV)",
        data=pd.DataFrame(ioc_rows).to_csv(index=False).encode("utf-8") if ioc_rows else b"type,value\n",
        file_name="soc_iocs.csv",
        mime="text/csv",
        key="soc_export_csv",
    )

    with st.expander("Raw email (full headers + body)", expanded=False):
        st.code(analysis.get("raw_text", ""), language="text")


def page_single_prediction() -> None:
    st.header("Single Email Prediction")
    st.write("Paste an email subject and body. The model returns Spam or Ham, "
             "a spam probability, and the words that most influenced the decision.")
    artifacts = get_artifacts()
    if artifacts is None:
        st.warning("No trained model found. Run `python -m src.train` first, "
                   "then restart this dashboard.")
        return

    subject = st.text_input("Subject", placeholder="e.g. Congratulations, you have won $1,000,000")
    body = st.text_area("Body", height=180,
                        placeholder="Paste the full email body here...")
    threshold = st.slider("Spam threshold", 0.0, 1.0, 0.5, 0.05,
                          help="Emails with a spam probability at or above this value are labelled Spam.")

    if st.button("Classify Email", type="primary"):
        text = f"Subject: {subject}\n{body}".strip()
        if not text or text == "Subject:":
            st.warning("Please enter a subject or a body first.")
            return
        result = predict_text(text)
        proba = result["spam_probability"]
        label = "spam" if proba >= threshold else "ham"
        if label == "spam":
            st.error(f"**Prediction: SPAM** — spam probability {proba:.2%}")
        else:
            st.success(f"**Prediction: HAM** — spam probability {proba:.2%}")
        st.progress(min(max(proba, 0.0), 1.0))
        st.metric("Spam probability", f"{proba:.2%}")
        st.metric("Model label (threshold 0.5)", result["label"].upper())
        if result["top_features"]:
            st.subheader("Top features pushing towards spam")
            feat_df = pd.DataFrame(
                result["top_features"], columns=["Feature", "Contribution"]
            )
            st.dataframe(feat_df, use_container_width=True)
            st.bar_chart(feat_df.set_index("Feature"))


def page_batch_prediction() -> None:
    st.header("Batch Prediction")
    st.write("Upload a CSV with a `text` column, or `subject` and `body` columns. "
             "Download the file with `prediction` and `spam_probability` added.")
    artifacts = get_artifacts()
    if artifacts is None:
        st.warning("No trained model found. Run `python -m src.train` first.")
        return
    uploaded = st.file_uploader("Upload a CSV file", type=["csv"])
    if uploaded is None:
        st.info("No file uploaded yet. You can try the bundled sample from data/sample.csv.")
        return
    try:
        df = pd.read_csv(uploaded)
    except Exception as exc:
        st.error(f"Could not read the CSV file: {exc}")
        return
    st.write(f"Loaded {len(df)} rows.")
    st.dataframe(df.head(), use_container_width=True)
    if st.button("Run Batch Prediction", type="primary"):
        try:
            out = predict_batch(df)
        except Exception as exc:
            st.error(f"Prediction failed: {exc}")
            return
        st.success("Batch prediction complete.")
        st.dataframe(out.head(20), use_container_width=True)
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Predicted spam", int((out["prediction"] == "spam").sum()))
        with col2:
            st.metric("Predicted ham", int((out["prediction"] == "ham").sum()))
        st.download_button(
            "Download predictions (CSV)",
            data=out.to_csv(index=False).encode("utf-8"),
            file_name="predictions.csv",
            mime="text/csv",
        )


def page_performance() -> None:
    st.header("Model Performance")
    metrics = load_metrics()
    info = load_model_info()
    if metrics is None:
        st.warning("No metrics found. Run `python -m src.train` first.")
        return
    if info:
        st.write(f"Best model: **{info.get('best_model', 'unknown')}** "
                 f"— best parameters: `{info.get('best_params', {})}`")
        cv = info.get("cv_results", {})
        if cv:
            cv_df = pd.DataFrame.from_dict(cv, orient="index")
            st.subheader("Cross-validation (5-fold F1, training set)")
            st.dataframe(cv_df, use_container_width=True)
    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("Accuracy", f"{metrics['accuracy']:.4f}")
    col2.metric("Precision", f"{metrics['precision']:.4f}")
    col3.metric("Recall", f"{metrics['recall']:.4f}")
    col4.metric("F1 Score", f"{metrics['f1']:.4f}")
    col5.metric("ROC-AUC", f"{metrics['roc_auc']:.4f}")
    st.write(f"Test set size: {metrics.get('n_test', 'unknown')} emails.")
    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Confusion Matrix")
        if CONFUSION_MATRIX_PATH.exists():
            st.image(str(CONFUSION_MATRIX_PATH), width="stretch")
        else:
            st.info("Confusion matrix plot not found. Run training first.")
    with col_b:
        st.subheader("ROC Curve")
        if ROC_CURVE_PATH.exists():
            st.image(str(ROC_CURVE_PATH), width="stretch")
        else:
            st.info("ROC curve plot not found. Run training first.")


def page_exploration() -> None:
    st.header("Dataset Exploration")
    df = load_exploration_data()
    if df is None:
        st.warning("Dataset not found. Run `python -m data.download_data` first.")
        return
    st.write(f"Loaded **{len(df)}** emails.")
    counts = df["label"].value_counts()
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Ham emails", int(counts.get("ham", 0)))
    with col2:
        st.metric("Spam emails", int(counts.get("spam", 0)))
    st.subheader("Class distribution")
    st.bar_chart(counts)

    df = df.copy()
    df["char_length"] = df["text"].str.len()
    df["word_count"] = df["clean_text"].str.split().str.len()
    st.subheader("Email length by class")
    st.dataframe(
        df.groupby("label")[["char_length", "word_count"]].describe().round(1),
        use_container_width=True,
    )

    st.subheader("Most common words")
    from collections import Counter

    for label in ("spam", "ham"):
        words = " ".join(df.loc[df["label"] == label, "clean_text"]).split()
        common = Counter(words).most_common(15)
        common_df = pd.DataFrame(common, columns=["Word", "Count"])
        st.write(f"**{label.capitalize()}**")
        st.dataframe(common_df, use_container_width=True)

    try:
        from wordcloud import WordCloud

        st.subheader("Word clouds")
        col_a, col_b = st.columns(2)
        for col, label in ((col_a, "spam"), (col_b, "ham")):
            text = " ".join(df.loc[df["label"] == label, "clean_text"])
            wc = WordCloud(width=600, height=300, background_color="white").generate(text)
            fig, ax = plt.subplots(figsize=(6, 3))
            ax.imshow(wc, interpolation="bilinear")
            ax.axis("off")
            ax.set_title(label.capitalize())
            with col:
                st.pyplot(fig)
    except Exception:
        st.info("WordCloud is not available in this environment.")


def main() -> None:
    st.markdown(SOC_DARK_CSS, unsafe_allow_html=True)
    st.sidebar.title("SOC Console")
    st.sidebar.write("SIEM-style email threat investigation.")
    st.sidebar.write("TF-IDF + Linear SVM spam detection.")
    if MODEL_PATH.exists():
        st.sidebar.success("Trained model loaded.")
    else:
        st.sidebar.warning("No trained model found yet.")
    info = load_model_info()
    if info:
        st.sidebar.write(f"Best model: {info.get('best_model', 'unknown')}")
    default_page = "SOC Investigation"
    try:
        page_param = st.query_params.get("page", "")
        if page_param in PAGE_KEYS:
            default_page = PAGE_KEYS[page_param]
        elif page_param in PAGES:
            default_page = page_param
    except Exception:
        pass
    page = st.sidebar.radio(
        "Navigate",
        PAGES,
        index=PAGES.index(default_page),
    )
    if page == "SOC Investigation":
        page_soc_investigation()
    elif page == "Single Prediction":
        page_single_prediction()
    elif page == "Batch Prediction":
        page_batch_prediction()
    elif page == "Model Performance":
        page_performance()
    else:
        page_exploration()


if __name__ == "__main__":
    main()
