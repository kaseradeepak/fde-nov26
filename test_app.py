import json
from unittest.mock import patch

import app

ENV = {"APP_OLLAMA_HOST": "http://h:1", "APP_OLLAMA_MODEL": "m"}
GOOD = {
    "draft_reply": "Draft for review.",
    "evidence_refs": ["P1", "P3", "P4"],
    "missing_information": [],
    "review_status": "READY_FOR_HUMAN_REVIEW",
}


def fake_ok(facts, policy, host, model):
    assert host == "http://h:1" and model == "m"
    return json.dumps(GOOD)


def test_successful_c1():
    _, _, result, banner = app.build_result("C1", model_fn=fake_ok, env=ENV)
    assert result == GOOD and banner == []
    text = app.render(*app.build_result("C1", model_fn=fake_ok, env=ENV))
    for label in ("SUPPLIED FACTS", "SUPPLIED POLICY", "DRAFT RESULT FOR HUMAN REVIEW"):
        assert label in text
    assert "MR-1042" in text


def test_code_fenced_json_accepted():
    fn = lambda *a: "```json\n" + json.dumps(GOOD) + "\n```"
    assert app.build_result("C1", model_fn=fn, env=ENV)[2] == GOOD


def _bad(**override):
    d = dict(GOOD, **override)
    return json.dumps(d)


def test_invalid_outputs_become_unavailable():
    bad_outputs = [
        "not json",
        "[]",
        json.dumps({"draft_reply": "x"}),
        json.dumps(dict(GOOD, extra=1)),
        _bad(draft_reply=5),
        _bad(evidence_refs="P1"),
        _bad(evidence_refs=["P99"]),
        _bad(missing_information=[1]),
        _bad(review_status="APPROVED"),
        _bad(review_status="UNAVAILABLE"),
    ]
    for raw in bad_outputs:
        result = app.build_result("C1", model_fn=lambda *a, r=raw: r, env=ENV)[2]
        assert result["review_status"] == "UNAVAILABLE", raw
        assert result["draft_reply"] == ""


def test_model_exception_is_safe():
    def boom(*a):
        raise TimeoutError("secret detail")
    result = app.build_result("C1", model_fn=boom, env=ENV)[2]
    assert result["review_status"] == "UNAVAILABLE"
    assert result["draft_reply"] == ""
    assert "secret detail" not in json.dumps(result)


def test_simulate_timeout_makes_no_call():
    def fail(*a):
        raise AssertionError("model called")
    _, _, result, _ = app.build_result("C1", simulate_timeout=True, model_fn=fail, env=ENV)
    assert result["review_status"] == "UNAVAILABLE"
    assert result["draft_reply"] == ""
    assert "manually" in result["note"]


def test_all_input_files_load():
    for cid in app.CASE_IDS:
        assert app.load_case(cid)["case_id"] == cid
        assert app.load_demo(cid)["synthetic"] is True
    assert app.policy_ids(app.load_policy()) == {"P1", "P2", "P3", "P4"}


def test_offline_outputs_valid_and_no_call():
    def fail(*a):
        raise AssertionError("model called")
    for cid in app.CASE_IDS:
        _, _, result, banner = app.build_result(cid, offline_demo=True, model_fn=fail, env={})
        assert result["review_status"] in app.MODEL_STATUSES
        assert "SYNTHETIC" in banner[0]
        assert banner[1] == "No model API was called."
    assert app.build_result("C2", offline_demo=True, env={})[2]["missing_information"] == ["delivery_date"]
    assert "resolved" not in app.build_result("C3", offline_demo=True, env={})[2]["draft_reply"].replace("resolved at", "")


def test_call_model_posts_to_ollama():
    import io
    reply = json.dumps({"message": {"content": "{}"}}).encode()
    captured = {}
    def fake_urlopen(req, timeout):
        captured["url"], captured["timeout"] = req.full_url, timeout
        captured["body"] = json.loads(req.data)
        return io.BytesIO(reply)
    with patch.object(app.urllib.request, "urlopen", fake_urlopen):
        assert app.call_model({}, "policy", "http://h:1/", "m") == "{}"
    assert captured["url"] == "http://h:1/api/chat"
    assert captured["body"]["model"] == "m" and captured["body"]["stream"] is False
    assert captured["timeout"] == app.TIMEOUT_SECONDS
    assert captured["body"]["format"] == app.RESPONSE_SCHEMA


def test_defaults():
    seen = {}
    def fn(facts, policy, host, model):
        seen.update(host=host, model=model)
        return json.dumps(GOOD)
    app.build_result("C1", model_fn=fn, env={})
    assert seen == {"host": "http://localhost:11434", "model": "qwen:1.8b"}


def test_missing_delivery_date_asks_human_without_model_call():
    def fail(*a):
        raise AssertionError("model called")
    _, _, result, _ = app.build_result("C2", model_fn=fail, env=ENV)
    assert result["review_status"] == "NEEDS_INFORMATION"
    assert result["missing_information"] == ["delivery_date"]
    assert "HUMAN AGENT" in result["note"]
    assert "HUMAN AGENT" in app.render(*app.build_result("C2", model_fn=fail, env=ENV))


def test_present_delivery_date_is_sent_and_not_reported_missing():
    seen = {}
    def fn(facts, policy, host, model):
        seen["facts"] = facts
        return json.dumps(dict(GOOD, missing_information=["delivery_date"],
                               review_status="NEEDS_INFORMATION"))
    result = app.build_result("C1", model_fn=fn, env=ENV)[2]
    assert seen["facts"]["delivery_date"] == "2026-09-12"
    assert result["review_status"] == "UNAVAILABLE"


def test_blank_delivery_date_treated_as_missing():
    assert not app.has_delivery_date({"delivery_date": "  "})
    assert not app.has_delivery_date({})
    assert app.has_delivery_date({"delivery_date": "2026-09-12"})


def test_two_day_check_computed_in_code():
    f = {"delivery_date": "2026-09-12"}
    assert app.two_day_check(dict(f, reported_date="2026-09-13")) == ("within", 1)
    assert app.two_day_check(dict(f, reported_date="2026-09-14")) == ("within", 2)
    assert app.two_day_check(dict(f, reported_date="2026-09-15")) == ("outside", 3)
    assert app.two_day_check(f)[0] == "unknown"
    assert app.two_day_check(dict(f, reported_date="2026-09-01"))[0] == "unknown"


def test_outside_window_blocks_without_model_call(monkeypatch):
    def fail(*a):
        raise AssertionError("model called")
    case = {"case_id": "C1", "delivery_date": "2026-09-01", "reported_date": "2026-09-10"}
    monkeypatch.setattr(app, "load_case", lambda cid: case)
    result = app.build_result("C1", model_fn=fail, env=ENV)[2]
    assert result["review_status"] == "BLOCKED" and "HUMAN AGENT" in result["note"]


def test_model_told_computed_window():
    assert "WITHIN" in app.window_note({"delivery_date": "2026-09-12", "reported_date": "2026-09-13"})
    assert "NOT known" in app.window_note({"delivery_date": "2026-09-12"})
