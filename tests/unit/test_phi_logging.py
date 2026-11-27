"""Unit tests proving 100% Zero-PHI scrubbing across keys, patterns, and tracebacks."""

from __future__ import annotations

import unittest
from typing import Any

from anamnesis.observability.context import bind_correlation_context, get_request_id
from anamnesis.security.phi_logging import (
    REDACTED_KEY_PLACEHOLDER,
    scrub_event_dict,
    scrub_phi_text,
)


class TestZeroPhiFirewall(unittest.TestCase):
    def test_drops_all_blocklisted_clinical_and_secret_keys_recursively(self) -> None:
        event: dict[str, Any] = {
            "event": "nlp.segment_received",
            "text": "My right knee aches going down stairs",
            "words": [{"word": "knee", "start": 1.2}],
            "nested": {
                "transcript": "Patient Ahmad complained of knee pain",
                "surface": "right knee pain",
                "audio": b"\x00\x01\x02\x03",
                "Authorization": "Bearer super-secret-jwt",
                "safe_count": 4,
            },
        }
        cleaned = scrub_event_dict(None, "info", event)
        self.assertEqual(cleaned["text"], REDACTED_KEY_PLACEHOLDER)
        self.assertEqual(cleaned["words"], REDACTED_KEY_PLACEHOLDER)
        self.assertEqual(cleaned["nested"]["transcript"], REDACTED_KEY_PLACEHOLDER)
        self.assertEqual(cleaned["nested"]["surface"], REDACTED_KEY_PLACEHOLDER)
        self.assertEqual(cleaned["nested"]["audio"], REDACTED_KEY_PLACEHOLDER)
        self.assertEqual(cleaned["nested"]["Authorization"], REDACTED_KEY_PLACEHOLDER)
        self.assertEqual(cleaned["nested"]["safe_count"], 4)

    def test_scrubs_pakistani_cnic_phones_mrn_email_and_jwt_in_strings(self) -> None:
        raw = (
            "Lookup failed for CNIC 35202-1234567-1, cnic: 4210176543219, "
            "phone +92 300 1234567 and 0321-7654321, MRN-994821, "
            "email patient.ahmad@example.pk, header Bearer eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxIn0.sig"
        )
        scrubbed = scrub_phi_text(raw)
        self.assertNotIn("35202-1234567-1", scrubbed)
        self.assertNotIn("4210176543219", scrubbed)
        self.assertNotIn("300 1234567", scrubbed)
        self.assertNotIn("0321-7654321", scrubbed)
        self.assertNotIn("994821", scrubbed)
        self.assertNotIn("patient.ahmad@example.pk", scrubbed)
        self.assertNotIn("eyJhbGciOiJIUzI1NiJ9", scrubbed)
        self.assertIn("[REDACTED_CNIC]", scrubbed)
        self.assertIn("[REDACTED_PHONE]", scrubbed)
        self.assertIn("[REDACTED_MRN]", scrubbed)
        self.assertIn("[REDACTED_EMAIL]", scrubbed)
        self.assertIn("[REDACTED_TOKEN]", scrubbed)

    def test_synthetic_cnic_inside_exception_traceback_is_100_percent_scrubbed(self) -> None:
        synthetic_cnic = "35202-9876543-1"
        synthetic_phone = "+92-333-5556677"
        event: dict[str, Any] = {"event": "db.constraint_error"}
        try:
            msg = f"Duplicate patient CNIC {synthetic_cnic} on mobile {synthetic_phone}"
            raise RuntimeError(msg)
        except RuntimeError as exc:
            event["exc_info"] = exc
            cleaned = scrub_event_dict(None, "error", event)

        serialized_exc = str(cleaned.get("exception", ""))
        self.assertIn("RuntimeError", serialized_exc)
        self.assertNotIn(synthetic_cnic, serialized_exc)
        self.assertNotIn("9876543", serialized_exc)
        self.assertNotIn(synthetic_phone, serialized_exc)
        self.assertIn("[REDACTED_CNIC]", serialized_exc)
        self.assertIn("[REDACTED_PHONE]", serialized_exc)

    def test_correlation_context_sanitizes_malicious_sql_comment_headers(self) -> None:
        with bind_correlation_context(request_id="req-abc-123"):
            self.assertEqual(get_request_id(), "req-abc-123")
            with bind_correlation_context(request_id="bad */ DROP TABLE users; /*"):
                nested_id = get_request_id()
                self.assertIsNotNone(nested_id)
                assert nested_id is not None
                self.assertNotIn("*/", nested_id)
                self.assertNotIn("DROP", nested_id)
            self.assertEqual(get_request_id(), "req-abc-123")
        self.assertIsNone(get_request_id())


if __name__ == "__main__":
    unittest.main()
