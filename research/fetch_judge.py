"""Download and verify the exact GGUF used in the zero-shot comparison."""
import argparse
import hashlib
import subprocess
from pathlib import Path


DIGEST = "aabd4debf0c8f08881923f2c25fc0fdeed24435271c2b3e92c4af36704040dbc"
URL = f"https://registry.ollama.ai/v2/library/deepseek-r1/blobs/sha256:{DIGEST}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    target = args.out.with_suffix(".part")
    downloading = not args.out.exists()
    if downloading:
        subprocess.run(["curl", "-fLsS", "--retry", "3", "--retry-all-errors",
                        "-C", "-", URL, "-o", str(target)], check=True)
    with (target if downloading else args.out).open("rb") as file:
        actual = hashlib.file_digest(file, "sha256").hexdigest()
    if actual != DIGEST:
        raise ValueError(f"GGUF SHA-256 mismatch: {actual}")
    if downloading:
        target.replace(args.out)


if __name__ == "__main__":
    main()
