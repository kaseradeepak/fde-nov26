from unittest.mock import patch

import setup_env


def test_writes_model_and_host(tmp_path):
    env = tmp_path / ".env"
    with patch("builtins.input", side_effect=["custom-model", "http://h:1"]):
        assert setup_env.main(env) == 0
    text = env.read_text()
    assert "APP_OLLAMA_MODEL=custom-model" in text
    assert "APP_OLLAMA_HOST=http://h:1" in text


def test_defaults(tmp_path):
    env = tmp_path / ".env"
    with patch("builtins.input", return_value=""):
        setup_env.main(env)
    text = env.read_text()
    assert "APP_OLLAMA_MODEL=qwen:1.8b" in text
    assert "APP_OLLAMA_HOST=http://localhost:11434" in text


def test_no_overwrite_without_confirmation(tmp_path):
    env = tmp_path / ".env"
    env.write_text("keep")
    with patch("builtins.input", return_value="n"):
        assert setup_env.main(env) == 1
    assert env.read_text() == "keep"
