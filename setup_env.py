"""Write a project-only .env with the local Ollama model and host."""
import os
from pathlib import Path

DEFAULT_MODEL = "qwen:1.8b"
DEFAULT_HOST = "http://localhost:11434"
DEFAULT_ENV_PATH = Path(__file__).resolve().parent / ".env"


def main(env_path=None):
    env_path = Path(env_path or DEFAULT_ENV_PATH)
    if env_path.exists():
        if input(f"{env_path.name} exists. Overwrite? [y/N]: ").strip().lower() != "y":
            print("Cancelled; nothing written.")
            return 1
    model = input(f"Ollama model [{DEFAULT_MODEL}]: ").strip() or DEFAULT_MODEL
    host = input(f"Ollama host [{DEFAULT_HOST}]: ").strip() or DEFAULT_HOST
    content = f"APP_OLLAMA_MODEL={model}\nAPP_OLLAMA_HOST={host}\n"
    fd = os.open(env_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(content)
    os.chmod(env_path, 0o600)
    print(f"Wrote {env_path.name}. Model: {model}, host: {host}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
