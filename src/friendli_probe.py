import os
from typing import Any

from openai import OpenAI

try:
    from .utils import detect_friendli_mode
except ImportError:
    from utils import detect_friendli_mode

try:
    from dotenv import load_dotenv
except ImportError:
    def load_dotenv(*_args: Any, **_kwargs: Any) -> bool:
        return False


def _extract_error(exc: Exception) -> tuple[int | None, str]:
    status = getattr(exc, "status_code", None)
    response = getattr(exc, "response", None)
    if status is None and response is not None:
        status = getattr(response, "status_code", None)
    message = str(exc).replace("\n", " ").strip()
    return status, message[:200]


def _chat_probe(client: OpenAI, model: str) -> None:
    client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": "ping"}],
        max_tokens=5,
        temperature=0,
    )


def probe_friendli() -> int:
    load_dotenv()

    base_url = os.getenv("FRIENDLI_BASE_URL", "https://api.friendli.ai/dedicated/v1").strip()
    model = os.getenv("FRIENDLI_MODEL", "depemikqp6eh783").strip()
    token = os.getenv("FRIENDLI_TOKEN", "").strip()
    token_present = bool(token)
    mode = detect_friendli_mode(base_url)

    print(f"mode={mode}")
    print(f"base_url={base_url}")
    print(f"model={model}")
    print(f"token_present={token_present}")

    client = OpenAI(base_url=base_url, api_key=token)

    models_list_supported = False
    models_list_error: tuple[int | None, str] | None = None
    try:
        client.models.list()
        models_list_supported = True
    except Exception as exc:
        models_list_error = _extract_error(exc)

    verify_primary_model_ok = False
    primary_error: tuple[int | None, str] | None = None
    try:
        _chat_probe(client, model)
        verify_primary_model_ok = True
    except Exception as exc:
        primary_error = _extract_error(exc)
        status = primary_error[0]
        if status == 404:
            print("Configured endpoint id not found or deleted; update FRIENDLI_MODEL to the current endpoint id from Friendli UI.")
        elif status is not None and 500 <= status < 600:
            print("Endpoint may be sleeping/warming; retry or increase cooldown.")
        elif "timeout" in primary_error[1].lower():
            print("Endpoint may be sleeping/warming; retry or increase cooldown.")

    serverless_fallback_model = "meta-llama-3.1-8b-instruct"
    serverless_fallback_ok = False
    serverless_fallback_error: tuple[int | None, str] | None = None
    if not verify_primary_model_ok:
        fallback_client = OpenAI(base_url="https://api.friendli.ai/serverless/v1", api_key=token)
        try:
            _chat_probe(fallback_client, serverless_fallback_model)
            serverless_fallback_ok = True
        except Exception as exc:
            serverless_fallback_error = _extract_error(exc)

    print(f"models.list_supported={models_list_supported}")
    print(f"verify_primary_model_ok={verify_primary_model_ok}")
    if not verify_primary_model_ok:
        print("serverless_fallback_diagnostic_only=True")
        print(f"serverless_fallback_model={serverless_fallback_model}")
        print(f"serverless_fallback_chat_ok={serverless_fallback_ok}")

    if models_list_error:
        print(f"models.list_error_status={models_list_error[0]}")
        print(f"models.list_error={models_list_error[1]}")
    if primary_error:
        print(f"primary_error_status={primary_error[0]}")
        print(f"primary_error={primary_error[1]}")
    if serverless_fallback_error:
        print(f"serverless_fallback_error_status={serverless_fallback_error[0]}")
        print(f"serverless_fallback_error={serverless_fallback_error[1]}")

    if verify_primary_model_ok:
        return 0
    if mode != "dedicated" and serverless_fallback_ok:
        return 2
    return 1


if __name__ == "__main__":
    raise SystemExit(probe_friendli())
