"""Meridian Retail support-draft review tool.

Drafts a reply for HUMAN REVIEW only. It never sends messages, approves
refunds, or changes records.
"""
import argparse
import json
import os
import re
import sys
import urllib.request
from datetime import date
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
CASES_PATH = BASE_DIR / "cases.json"
POLICY_PATH = BASE_DIR / "policy.md"
DEMO_PATH = BASE_DIR / "demo_outputs.json"
ENV_PATH = BASE_DIR / ".env"

MODEL_VAR = "APP_OLLAMA_MODEL"
HOST_VAR = "APP_OLLAMA_HOST"
DEFAULT_MODEL = "qwen:1.8b"
DEFAULT_HOST = "http://localhost:11434"
TIMEOUT_SECONDS = 60  # local model may need time to load on first call
CASE_IDS = ("C1", "C2", "C3")
MODEL_STATUSES = ("READY_FOR_HUMAN_REVIEW", "NEEDS_INFORMATION", "BLOCKED")
EXPECTED_KEYS = {"draft_reply", "evidence_refs", "missing_information", "review_status"}

SYSTEM_PROMPT = (
    "You draft customer-support replies for Meridian Retail for HUMAN REVIEW. "
    "Use ONLY the supplied facts and policy. Do not invent facts, dates, or policy. "
    "You cannot approve refunds, send messages, or change records. "
    "Return ONLY a JSON object, with no other text, with exactly these fields: "
    '"draft_reply" (string), "evidence_refs" (list of policy IDs such as "P1"), '
    '"missing_information" (list of field names from the facts), and '
    '"review_status" (one of READY_FOR_HUMAN_REVIEW, NEEDS_INFORMATION, BLOCKED).'
)

RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "draft_reply": {"type": "string"},
        "evidence_refs": {"type": "array", "items": {"type": "string", "enum": ["P1", "P2", "P3", "P4"]}},
        "missing_information": {"type": "array", "items": {"type": "string"}},
        "review_status": {"type": "string", "enum": list(MODEL_STATUSES)},
    },
    "required": sorted(EXPECTED_KEYS),
    "additionalProperties": False,
}

FALLBACK_MESSAGE = (
    "No draft is available. Please handle this case manually using the "
    "supplied facts and policy above."
)


class DraftUnavailable(Exception):
    """Raised for any failure that should show the safe unavailable state."""

    def __init__(self, category):
        super().__init__(category)
        self.category = category


def load_case(case_id, path=CASES_PATH):
    with open(path, encoding="utf-8") as f:
        return json.load(f)[case_id]


def load_policy(path=POLICY_PATH):
    return Path(path).read_text(encoding="utf-8")


def load_demo(case_id, path=DEMO_PATH):
    with open(path, encoding="utf-8") as f:
        return json.load(f)[case_id]


def policy_ids(policy_text):
    return set(re.findall(r"^(P\d+)\.", policy_text, flags=re.MULTILINE))


def has_delivery_date(facts):
    """True only if the case data carries a non-blank delivery_date."""
    value = facts.get("delivery_date")
    return isinstance(value, str) and bool(value.strip())


def two_day_check(facts):
    """Apply the P1 two-day rule in code, not in the model.

    Returns (status, days): status is "within", "outside", or "unknown"
    (reported_date absent/invalid, or earlier than delivery_date).
    """
    try:
        delivered = date.fromisoformat(facts["delivery_date"].strip())
        reported = date.fromisoformat(str(facts.get("reported_date") or "").strip())
    except (KeyError, ValueError, AttributeError):
        return "unknown", None
    days = (reported - delivered).days
    if days < 0:
        return "unknown", None
    return ("within" if days <= 2 else "outside"), days


def outside_window_result(days):
    return {
        "draft_reply": "",
        "evidence_refs": ["P1"],
        "missing_information": [],
        "review_status": "BLOCKED",
        "note": ("ACTION FOR HUMAN AGENT: the issue was reported " + str(days)
                 + " days after delivery, outside the two-day window in P1, so it "
                 "cannot be referred for return review under this policy. "
                 "No draft was generated."),
    }


def missing_date_result():
    """Deterministic result when the case has no delivery_date (no model call)."""
    return {
        "draft_reply": "",
        "evidence_refs": ["P2"],
        "missing_information": ["delivery_date"],
        "review_status": "NEEDS_INFORMATION",
        "note": ("ACTION FOR HUMAN AGENT: delivery_date is missing from the case data. "
                 "Please supply the delivery date (policy P2) before a draft can be "
                 "prepared. No draft was generated."),
    }


def window_note(facts):
    status, days = two_day_check(facts)
    if status == "within":
        return ("TWO-DAY CHECK (computed by the system): the issue was reported "
                + str(days) + " day(s) after delivery, WITHIN the two-day window (P1).")
    return ("TWO-DAY CHECK (computed by the system): the report date is NOT known, so "
            "you cannot tell whether the issue was reported within two days. Do NOT "
            "say or imply that it was. Do not promise or suggest a return or refund.")


def call_model(facts, policy, host, model):
    """Single call to the local Ollama server. Returns the raw reply text."""
    user_msg = (
        "NOTE: delivery_date is PRESENT in the facts (" + str(facts.get("delivery_date"))
        + "). Do NOT list it as missing and do NOT ask the customer for it.\n"
        + window_note(facts) + "\n\n"
        "SUPPLIED FACTS (JSON):\n" + json.dumps(facts, indent=2)
        + "\n\nSUPPLIED POLICY:\n" + policy
    )
    body = json.dumps({
        "model": model,
        "stream": False,
        "format": RESPONSE_SCHEMA,
        "options": {"temperature": 0},
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ],
    }).encode()
    req = urllib.request.Request(
        host.rstrip("/") + "/api/chat", data=body,
        headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=TIMEOUT_SECONDS) as resp:
        return json.load(resp)["message"]["content"]


def validate_result(raw, valid_policy_ids):
    """Parse and check structure/types. Raises ValueError on any problem."""
    text = raw.strip() if isinstance(raw, str) else ""
    fence = re.match(r"^```(?:json)?\s*(.*?)\s*```$", text, flags=re.DOTALL)
    if fence:
        text = fence.group(1)
    data = json.loads(text)
    if not isinstance(data, dict) or set(data) != EXPECTED_KEYS:
        raise ValueError("wrong keys")
    if not isinstance(data["draft_reply"], str):
        raise ValueError("draft_reply type")
    for name in ("evidence_refs", "missing_information"):
        v = data[name]
        if not isinstance(v, list) or not all(isinstance(x, str) for x in v):
            raise ValueError(name + " type")
    if any(r not in valid_policy_ids for r in data["evidence_refs"]):
        raise ValueError("unknown policy id")
    if data["review_status"] not in MODEL_STATUSES:
        raise ValueError("review_status value")
    return data


def unavailable(reason):
    return {
        "draft_reply": "",
        "evidence_refs": [],
        "missing_information": [],
        "review_status": "UNAVAILABLE",
        "note": reason + " " + FALLBACK_MESSAGE,
    }


def build_result(case_id, simulate_timeout=False, offline_demo=False, model_fn=call_model, env=None):
    """Returns (facts, policy, result, banner_lines)."""
    env = os.environ if env is None else env
    facts = load_case(case_id)
    policy = load_policy()
    if simulate_timeout:
        return facts, policy, unavailable("Simulated timeout (no model call made)."), []
    if offline_demo:
        demo = load_demo(case_id)
        result = validate_result(json.dumps(demo["result"]), policy_ids(policy))
        banner = [demo["label"], "No model API was called."]
        return facts, policy, result, banner
    if not has_delivery_date(facts):
        return facts, policy, missing_date_result(), []
    status, days = two_day_check(facts)
    if status == "outside":
        return facts, policy, outside_window_result(days), []
    host = env.get(HOST_VAR) or DEFAULT_HOST
    model = env.get(MODEL_VAR) or DEFAULT_MODEL
    try:
        raw = model_fn(facts, policy, host, model)
        result = validate_result(raw, policy_ids(policy))
        if "delivery_date" in result["missing_information"]:
            raise ValueError("model claimed delivery_date missing but it is in the case data")
    except (ValueError, TypeError):  # includes json.JSONDecodeError
        return facts, policy, unavailable("Model response was invalid."), []
    except Exception:  # provider/SDK/network failure; never show a traceback
        return facts, policy, unavailable("Provider or model call failed."), []
    return facts, policy, result, []


def render(facts, policy, result, banner):
    out = ["=== SUPPLIED FACTS ===", json.dumps(facts, indent=2), "",
           "=== SUPPLIED POLICY ===", policy.strip(), "",
           "=== DRAFT RESULT FOR HUMAN REVIEW ==="]
    out += banner
    out.append("review_status: " + result["review_status"])
    out.append("evidence_refs: " + ", ".join(result["evidence_refs"]))
    out.append("missing_information: " + ", ".join(result["missing_information"]))
    out.append("draft_reply: " + (result["draft_reply"] or "(none)"))
    if result.get("note"):
        out.append("note: " + result["note"])
    else:
        out.append("")
        out.append("Check: the fields above passed structure/type validation only. "
                   "That does not prove the content is correct; a human must review it. "
                   "Nothing has been sent, approved, or changed.")
    return "\n".join(out)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Meridian Retail support-draft review tool")
    parser.add_argument("--case", required=True, choices=CASE_IDS)
    parser.add_argument("--simulate-timeout", action="store_true")
    parser.add_argument("--offline-demo", action="store_true")
    args = parser.parse_args(argv)
    load_dotenv(ENV_PATH, override=False)
    facts, policy, result, banner = build_result(
        args.case, args.simulate_timeout, args.offline_demo)
    print(render(facts, policy, result, banner))
    return 0


if __name__ == "__main__":
    sys.exit(main())
