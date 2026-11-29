"""Unit tests for SIEM-style email analysis helpers."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.email_analysis import (
    analyse_email,
    check_authentication,
    compute_threat_score,
    count_keywords,
    extract_indicators,
    extract_headers,
    parse_email_text,
)

SPAM_TEXT = """From: "PayPal Security" <security@paypa1-secure.com>
To: user@example.com
Reply-To: claims@prize-verify.net
Subject: Congratulations! You have won $1,000,000
Authentication-Results: spf=fail; dkim=none; dmarc=fail

Congratulations! You have won a prize. Claim it now at http://claim-prize-now.example.com/verify or call 185.220.101.47. Act now, urgent, verify your password.
"""

HAM_TEXT = """From: Sarah Johnson <sarah.johnson@company.com>
To: user@example.com
Reply-To: Sarah Johnson <sarah.johnson@company.com>
Subject: Team meeting on Thursday
Authentication-Results: spf=pass; dkim=pass; dmarc=pass

Hi, please join the team meeting on Thursday at 10:00 to review the quarterly results.
"""


def test_parse_headers() -> None:
    msg = parse_email_text(SPAM_TEXT)
    headers = extract_headers(msg)
    assert headers["Subject"].startswith("Congratulations")
    assert "paypa1-secure.com" in headers["From"]


def test_extract_indicators() -> None:
    indicators = extract_indicators(SPAM_TEXT)
    assert "http://claim-prize-now.example.com/verify" in indicators["urls"]
    assert "claim-prize-now.example.com" in indicators["domains"]
    assert "185.220.101.47" in indicators["ipv4"]


def test_authentication_heuristics() -> None:
    msg = parse_email_text(SPAM_TEXT)
    auth = check_authentication(msg)
    assert auth["spf"] == "fail"
    assert auth["reply_to_mismatch"] is True
    ham_msg = parse_email_text(HAM_TEXT)
    ham_auth = check_authentication(ham_msg)
    assert ham_auth["spf"] == "pass"
    assert ham_auth["reply_to_mismatch"] is False


def test_keyword_counts() -> None:
    counts = count_keywords(SPAM_TEXT)
    assert counts["prize"]["total"] >= 2
    assert counts["urgency"]["total"] >= 1
    assert counts["credential"]["total"] >= 1


def test_threat_score_ordering() -> None:
    indicators = extract_indicators(SPAM_TEXT)
    auth = check_authentication(parse_email_text(SPAM_TEXT))
    keywords = count_keywords(SPAM_TEXT)
    spam_score, spam_level = compute_threat_score(0.99, indicators, auth, keywords, 0)
    ham_indicators = extract_indicators(HAM_TEXT)
    ham_auth = check_authentication(parse_email_text(HAM_TEXT))
    ham_keywords = count_keywords(HAM_TEXT)
    ham_score, ham_level = compute_threat_score(0.01, ham_indicators, ham_auth, ham_keywords, 0)
    assert spam_score > ham_score
    assert spam_level in ("High", "Critical")
    assert ham_level == "Low"
    assert 0 <= spam_score <= 100
    assert 0 <= ham_score <= 100


def test_analyse_email_structure() -> None:
    result = analyse_email(SPAM_TEXT, 0.99, "spam", [("prize", 0.25)])
    assert result["threat_score"] >= 75
    assert result["risk_level"] == "Critical"
    assert result["model_label"] == "spam"
    assert len(result["indicators"]["urls"]) >= 1
    assert "body" in result
    assert "headers" in result
