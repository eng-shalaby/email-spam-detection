"""SIEM-style email investigation helpers.

Pure, offline analysis of a single email: header parsing, indicator
extraction (URLs, domains, IPv4 addresses, email addresses,
attachments), heuristic authentication checks, suspicious-keyword
scoring and a 0-100 threat score.

All authentication checks are heuristics based only on the headers
present in the message. No DNS lookup and no network call is made;
this is stated in the UI wherever the results are shown.
"""

from __future__ import annotations

import base64
import html as html_lib
import re
from collections import Counter
from email import policy
from email.message import Message
from email.parser import BytesParser
from email.utils import getaddresses, parseaddr
from pathlib import Path
from urllib.parse import urlparse

URL_RE = re.compile(r"https?://[^\s<>'\"()]+|www\.[^\s<>'\"()]+", re.IGNORECASE)
IPV4_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
DOMAIN_RE = re.compile(r"\b(?:[a-z0-9-]+\.)+[a-z]{2,}\b", re.IGNORECASE)

KEYWORD_CATEGORIES: dict[str, list[str]] = {
    "urgency": [
        "urgent", "immediately", "act now", "limited time", "expires",
        "expire", "hurry", "alert", "warning", "account suspended",
        "verify now", "action required", "final notice",
    ],
    "prize": [
        "prize", "won", "winner", "congratulations", "claim",
        "lottery", "free", "reward", "gift card", "million",
    ],
    "credential": [
        "password", "login", "verify your account", "reset",
        "credentials", "sign in", "confirm your identity",
        "security code", "one-time password",
    ],
    "payment": [
        "payment", "bank", "credit card", "invoice", "wire transfer",
        "bitcoin", "pay now", "billing", "payment due", "refund",
    ],
}


def _decode_header_value(value: object) -> str:
    """Return a header value as plain text."""
    if value is None:
        return ""
    return str(value).strip()


def parse_email_bytes(raw: bytes) -> Message:
    """Parse raw RFC 822 bytes into an email Message."""
    return BytesParser(policy=policy.default).parsebytes(raw)


def parse_email_text(raw_text: str) -> Message:
    """Parse raw email text into an email Message."""
    return parse_email_bytes(raw_text.encode("utf-8", errors="replace"))


def extract_body(msg: Message) -> tuple[str, str]:
    """Return (plain-text body, html body) from a message.

    Prefers text/plain parts; falls back to the first decodable part.
    """
    plain_parts: list[str] = []
    html_parts: list[str] = []
    if msg.is_multipart():
        for part in msg.walk():
            content_type = part.get_content_type()
            try:
                payload = part.get_payload(decode=True)
            except Exception:
                payload = None
            if payload is None:
                continue
            try:
                text = payload.decode(part.get_content_charset() or "utf-8", errors="replace")
            except Exception:
                continue
            if content_type == "text/plain":
                plain_parts.append(text)
            elif content_type == "text/html":
                html_parts.append(text)
    else:
        try:
            payload = msg.get_payload(decode=True)
        except Exception:
            payload = None
        if payload is not None:
            try:
                text = payload.decode(msg.get_content_charset() or "utf-8", errors="replace")
            except Exception:
                text = ""
            if msg.get_content_type() == "text/html":
                html_parts.append(text)
            else:
                plain_parts.append(text)
        elif isinstance(msg.get_payload(), str):
            plain_parts.append(str(msg.get_payload()))
    return "\n".join(plain_parts).strip(), "\n".join(html_parts).strip()


def extract_headers(msg: Message) -> dict[str, str]:
    """Extract the main investigation headers as a dict."""
    headers: dict[str, str] = {}
    for name in (
        "From", "To", "Cc", "Subject", "Date", "Message-ID",
        "Return-Path", "Reply-To", "Received", "Authentication-Results",
        "X-Mailer", "Content-Type", "MIME-Version",
    ):
        headers[name] = _decode_header_value(msg.get(name))
    return headers


def parse_received_hops(msg: Message) -> list[str]:
    """Return the Received chain, most recent hop first."""
    raw = msg.get_all("Received", [])
    hops: list[str] = []
    for hop in raw:
        text = str(hop).replace("\n", " ").replace("\r", " ")
        text = re.sub(r"\s+", " ", text).strip()
        if text:
            hops.append(text)
    return hops


def extract_indicators(text: str) -> dict[str, list[str]]:
    """Extract URLs, domains, IPv4 addresses and email addresses."""
    urls = sorted(set(URL_RE.findall(text or "")))
    domains: set[str] = set()
    for url in urls:
        candidate = url if url.lower().startswith("http") else "http://" + url
        host = urlparse(candidate).hostname or ""
        if host:
            domains.add(host.lower())
    ips = sorted({ip for ip in IPV4_RE.findall(text or "") if _valid_ipv4(ip)})
    emails = sorted(set(EMAIL_RE.findall(text or "")))
    return {
        "urls": urls,
        "domains": sorted(domains),
        "ipv4": ips,
        "email_addresses": emails,
    }


def _valid_ipv4(ip: str) -> bool:
    parts = ip.split(".")
    if len(parts) != 4:
        return False
    try:
        return all(0 <= int(p) <= 255 for p in parts)
    except ValueError:
        return False


def extract_attachments(msg: Message) -> list[dict[str, object]]:
    """List attachments with filename and size in bytes."""
    attachments: list[dict[str, object]] = []
    if not msg.is_multipart():
        return attachments
    for part in msg.walk():
        filename = part.get_filename()
        if not filename:
            continue
        try:
            payload = part.get_payload(decode=True) or b""
            size = len(payload)
        except Exception:
            size = 0
        attachments.append({
            "filename": filename,
            "content_type": part.get_content_type(),
            "size_bytes": size,
        })
    return attachments


def _domain_of(address: str) -> str:
    _, addr = parseaddr(address)
    if "@" in addr:
        return addr.rsplit("@", 1)[1].lower()
    return ""


def check_authentication(msg: Message) -> dict[str, object]:
    """Heuristic SPF / DKIM / DMARC and spoofing checks.

    Uses only headers present in the message. No DNS lookup is made.
    Returns a dict with per-mechanism status strings and flags.
    """
    auth_results = _decode_header_value(msg.get("Authentication-Results"))
    lower = auth_results.lower()
    result: dict[str, object] = {
        "authentication_results": auth_results,
        "spf": "not present",
        "dkim": "not present",
        "dmarc": "not present",
        "note": "Heuristic only: based on headers in this message. No DNS lookup was made.",
    }
    for mechanism in ("spf", "dkim", "dmarc"):
        match = re.search(rf"\b{mechanism}=(\w+)", lower)
        if match:
            result[mechanism] = match.group(1)
        elif mechanism in lower:
            result[mechanism] = "present (result unclear)"
    from_header = _decode_header_value(msg.get("From"))
    reply_to = _decode_header_value(msg.get("Reply-To"))
    from_domain = _domain_of(from_header)
    reply_domain = _domain_of(reply_to) if reply_to else ""
    result["from_domain"] = from_domain
    result["reply_to_domain"] = reply_domain
    result["reply_to_mismatch"] = bool(
        reply_to and from_domain and reply_domain and reply_domain != from_domain
    )
    display_name, addr = parseaddr(from_header)
    result["display_name"] = display_name
    result["from_address"] = addr
    result["display_name_spoofing"] = bool(
        display_name and addr and display_name.lower() not in addr.lower()
        and any(token in display_name.lower() for token in (
            "bank", "support", "security", "microsoft", "google", "apple",
            "paypal", "amazon", "admin", "service",
        ))
    )
    return result


def count_keywords(text: str) -> dict[str, dict[str, int]]:
    """Count suspicious keywords per category and return matched terms."""
    lowered = (text or "").lower()
    out: dict[str, dict[str, int]] = {}
    for category, terms in KEYWORD_CATEGORIES.items():
        hits: dict[str, int] = {}
        for term in terms:
            count = lowered.count(term)
            if count:
                hits[term] = count
        out[category] = {
            "total": int(sum(hits.values())),
            "terms": hits,
        }
    return out


def highlight_keywords(text: str) -> str:
    """Return HTML with suspicious keywords wrapped in a highlight span."""
    escaped = html_lib.escape(text or "")
    terms: list[str] = []
    for category_terms in KEYWORD_CATEGORIES.values():
        terms.extend(category_terms)
    terms = sorted(set(terms), key=len, reverse=True)
    if not terms:
        return escaped
    pattern = re.compile(
        "(" + "|".join(re.escape(term) for term in terms) + ")",
        re.IGNORECASE,
    )
    return pattern.sub(
        r'<span style="background-color:#7f1d1d;color:#fecaca;'
        r'padding:0 3px;border-radius:3px;">\1</span>',
        escaped,
    )


def compute_threat_score(
    spam_probability: float,
    indicators: dict[str, list[str]],
    auth: dict[str, object],
    keyword_counts: dict[str, dict[str, int]],
    attachment_count: int,
) -> tuple[int, str]:
    """Compute a 0-100 threat score and a risk level.

    Score = 60 percent model probability plus indicator points.
    The model never decides the score alone: authentication failures,
    domain mismatches, indicators and keyword hits all add points.
    """
    score = float(spam_probability) * 60.0
    score += min(len(indicators.get("urls", [])) * 5, 15)
    score += min(len(indicators.get("ipv4", [])) * 8, 16)
    score += min(len(indicators.get("domains", [])) * 2, 10)
    if auth.get("reply_to_mismatch"):
        score += 15
    if auth.get("display_name_spoofing"):
        score += 10
    for mechanism in ("spf", "dkim", "dmarc"):
        if auth.get(mechanism) in ("fail", "softfail", "none"):
            score += 3
    if auth.get("spf") == "not present" and auth.get("dkim") == "not present":
        score += 5
    keyword_total = sum(v.get("total", 0) for v in keyword_counts.values())
    score += min(keyword_total * 2, 12)
    score += min(attachment_count * 5, 10)
    clamped = int(max(0, min(100, round(score))))
    if clamped >= 75:
        level = "Critical"
    elif clamped >= 50:
        level = "High"
    elif clamped >= 25:
        level = "Medium"
    else:
        level = "Low"
    return clamped, level


def analyse_email(
    raw_text: str,
    spam_probability: float,
    model_label: str,
    top_features: list[tuple[str, float]],
) -> dict[str, object]:
    """Run the full SIEM-style analysis for one email text.

    ``raw_text`` is the full RFC 822 text when available, otherwise
    ``Subject: ...`` plus body. Model outputs are passed in so this
    module stays independent of the model loader.
    """
    try:
        msg = parse_email_text(raw_text)
        headers = extract_headers(msg)
        body_plain, _ = extract_body(msg)
        attachments = extract_attachments(msg)
        hops = parse_received_hops(msg)
        auth = check_authentication(msg)
        source_text = body_plain or raw_text
    except Exception:
        headers = {name: "" for name in (
            "From", "To", "Cc", "Subject", "Date", "Message-ID",
            "Return-Path", "Reply-To", "Received", "Authentication-Results",
            "X-Mailer", "Content-Type", "MIME-Version",
        )}
        body_plain = raw_text
        attachments = []
        hops = []
        auth = {
            "authentication_results": "",
            "spf": "not present",
            "dkim": "not present",
            "dmarc": "not present",
            "from_domain": "",
            "reply_to_domain": "",
            "reply_to_mismatch": False,
            "display_name": "",
            "from_address": "",
            "display_name_spoofing": False,
            "note": "Heuristic only: based on headers in this message. No DNS lookup was made.",
        }
        source_text = raw_text
    indicators = extract_indicators(source_text + "\n" + str(headers.get("From", "")))
    keyword_counts = count_keywords(source_text)
    threat_score, risk_level = compute_threat_score(
        spam_probability, indicators, auth, keyword_counts, len(attachments),
    )
    return {
        "headers": headers,
        "received_hops": hops,
        "body": source_text,
        "body_highlighted_html": highlight_keywords(source_text),
        "indicators": indicators,
        "attachments": attachments,
        "authentication": auth,
        "keyword_counts": keyword_counts,
        "spam_probability": float(spam_probability),
        "model_label": model_label,
        "top_features": top_features,
        "threat_score": threat_score,
        "risk_level": risk_level,
    }


def load_sample_eml(path: str | Path) -> str:
    """Read a sample .eml file as text."""
    return Path(path).read_text(encoding="utf-8", errors="replace")


__all__ = [
    "KEYWORD_CATEGORIES",
    "analyse_email",
    "check_authentication",
    "compute_threat_score",
    "count_keywords",
    "extract_attachments",
    "extract_body",
    "extract_headers",
    "extract_indicators",
    "highlight_keywords",
    "load_sample_eml",
    "parse_email_bytes",
    "parse_email_text",
    "parse_received_hops",
]
