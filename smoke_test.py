import os

try:
    from dotenv import load_dotenv

    load_dotenv()
except Exception:
    pass

from src.preflight import assert_torch_healthy, get_env_report


def main() -> None:
    env = get_env_report()
    print(f"python_version={env.get('python_version')}")
    print(f"platform={env.get('platform')}")
    print(f"torch_version={env.get('torch_version')}")
    print(f"torchvision_version={env.get('torchvision_version')}")
    print(f"cuda_version={env.get('cuda_version')}")
    print(f"cuda_available={env.get('cuda_available')}")
    print(f"gpu_count={env.get('gpu_count')}")
    print(f"gpu_name={env.get('gpu_name')}")
    print(f"friendli_token_set={bool(os.getenv('FRIENDLI_TOKEN'))}")
    try:
        assert_torch_healthy(raise_on_fail=True)
        print("torchvision_ops_healthy=True")
    except RuntimeError as exc:
        print("torchvision_ops_healthy=False")
        print(f"preflight_error={exc}")
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
