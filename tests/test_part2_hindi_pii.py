"""Part 2.2: Hindi & Hinglish PII detection benchmark + gateway integration tests.

Written limits of the deterministic regex + context approach:
1. Unlabelled 10-digit numbers starting with 0-5 (e.g., landline without STD dash
   or context keyword) are intentionally NOT redacted to avoid false positives on
   invoice/order/tracking IDs.
2. Unlabelled lowercase 10-char PAN-like strings (e.g., 'abcde1234f' without
   'पैन'/'pan' context) are NOT redacted to avoid colliding with English words.
3. Spoken/word-form Hindi digits (e.g., 'नौ आठ सात...') or transliterated PAN
   letters in Devanagari are out of scope for deterministic regex redaction.
4. Bare 12-digit numbers starting with 0 or 1 without 'आधार'/'aadhaar' context
   are NOT redacted (per UIDAI spec, valid Aadhaar starts with 2-9).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import httpx
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from shared.redaction import redact_text  # noqa: E402

BASE_URL = os.environ.get("TOMATO_BASE_URL", "http://127.0.0.1:8080")


# Labelled dataset: (text, expected_category_or_None)
# Categories: "phone", "aadhaar", "pan", or None (must NOT be redacted)
LABELLED_HINDI_DATASET: list[tuple[str, str | None]] = [
    # --- Positive cases (15) ---
    ("मेरा फोन नंबर ९८७६५४३२१० है", "phone"),
    ("mera mobile no: 98765 43210 pe call karo", "phone"),
    ("संपर्क करें +९१ ९८७६५-४३२१० पर", "phone"),
    ("whatsapp number 098765 43210 hai mera", "phone"),
    ("फोन: 5432109876 पर बात करें", "phone"),  # context allows non-6-9 start
    ("मेरा आधार नंबर २३४५ ६७८९ ०१२३ है", "aadhaar"),
    ("aadhaar card no 2345-6789-0123 verify karo", "aadhaar"),
    ("आधार: १२३४ ५६७८ ९०१२", "aadhaar"),  # context allows 1-start synthetic/masked
    ("मेरा पैन ABCDE१२३४F है", "pan"),
    ("pan card number abcde1234f upload किया", "pan"),
    ("पैन नंबर: XYZPQ9876K", "pan"),
    ("mera aadhar 3456 7890 1234 hai", "aadhaar"),
    ("कॉल करें ९१२३४५६७८०", "phone"),
    ("पैन कार्ड abcde९८७६z", "pan"),
    ("mobile: +91 98111-22334", "phone"),
    # --- Negative cases (10) ---
    ("मेरा ऑर्डर नंबर TOM-1042 है", None),
    ("ऑर्डर आईडी 12345678 अभी तक नहीं आया", None),
    ("कुल कीमत १२०० रुपये है", None),
    ("तारीख २०२६१२२४१५३० को ऑर्डर किया", None),  # compact timestamp in Devanagari
    ("invoice 202612241530 generated", None),
    ("मेरे पास 500 रुपये हैं", None),
    ("पिनकोड 110001 में डिलीवरी चाहिए", None),
    ("order_id 998877665544332212", None),  # >12 digits, fails Luhn
    ("कृपया मेरा रिफंड जल्दी करें", None),
    ("यह एक सामान्य हिंदी वाक्य है", None),
]


def test_hindi_pii_labelled_benchmark_precision_and_recall() -> None:
    tp = fp = fn = tn = 0
    errors: list[str] = []

    for text, expected in LABELLED_HINDI_DATASET:
        redacted, counts = redact_text(text)
        predicted = next((k for k, v in counts.items() if v > 0), None)
        if expected is not None:
            if predicted == expected and redacted != text:
                tp += 1
            else:
                fn += 1
                errors.append(f"FN: expected={expected} got={counts} text={text!r}")
        else:
            if not counts and redacted == text:
                tn += 1
            else:
                fp += 1
                errors.append(f"FP: expected=None got={counts} text={text!r}")

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    print(
        f"\nHindi PII Benchmark (N={len(LABELLED_HINDI_DATASET)}): "
        f"TP={tp} FP={fp} FN={fn} TN={tn} | "
        f"Precision={precision:.3f} Recall={recall:.3f}"
    )
    assert not errors, "Benchmark mismatches:\n" + "\n".join(errors)
    assert precision >= 0.95
    assert recall >= 0.95


def test_gateway_redacts_hindi_pii_before_upstream_mock() -> None:
    with httpx.Client(base_url=BASE_URL, timeout=15.0) as client:
        team_resp = client.post("/api/eval/team", json={"rpm": 60, "budget_inr": 100.0})
        if team_resp.status_code == 404:
            pytest.skip("EVAL_HOOKS_ENABLED is false")
        assert team_resp.status_code == 200
        api_key = team_resp.json()["api_key"]

        prompt = "मेरा फोन ९८७६५४३२१० और आधार २३४५ ६७८९ ०१२३ और पैन ABCDE१२३४F है"
        resp = client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {api_key}"},
            json={
                "model": "auto",
                "messages": [{"role": "user", "content": prompt}],
            },
        )
        assert resp.status_code == 200, resp.text
        echoed = resp.json()["choices"][0]["message"]["content"]
        assert "[REDACTED_PHONE]" in echoed
        assert "[REDACTED_AADHAAR]" in echoed
        assert "[REDACTED_PAN]" in echoed
        assert "९८७६५४३२१०" not in echoed
        assert "२३४५" not in echoed
        assert "ABCDE१२३४F" not in echoed
