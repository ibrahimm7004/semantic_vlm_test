import os

try:
    from dotenv import load_dotenv

    load_dotenv()
except Exception:
    pass


def main() -> None:
    import torch

    print(f"torch_version={torch.__version__}")
    cuda_available = torch.cuda.is_available()
    print(f"cuda_available={cuda_available}")
    if cuda_available:
        print(f"cuda_device={torch.cuda.get_device_name(0)}")
    else:
        print("cuda_device=None")
    print(f"friendli_token_set={bool(os.getenv('FRIENDLI_TOKEN'))}")


if __name__ == "__main__":
    main()
