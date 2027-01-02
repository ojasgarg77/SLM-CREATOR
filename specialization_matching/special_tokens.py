import json
import os
import subprocess
import sys
from pathlib import Path

RUST_DIR=Path(__file__).resolve().parent.parent/"tokenizer_core"

def ask_for_tokens():
    return [
        "[cite]",
        "<|endoftext|>",
        "[title]",
        "[abstract]",
        "[body]",
        "[section]",
        "[eq]",
        "[proof]",
    ]

def identify_os()->str:
    binary_name="tokenizer_core.exe" if sys.platform=="win32" else "tokenizer_core"
    return RUST_DIR/"target"/"release"/binary_name

def main():
    tokenizer_binary=identify_os()
    if not tokenizer_binary.exists():
        raise FileNotFoundError(
            f"Binary file not found at {RUST_DIR}. Run `cargo build --release` in {RUST_DIR} first."
        )

    if sys.platform !="win32" and os.path.exists(tokenizer_binary):
        os.chmod(tokenizer_binary,0o755)
    
    special_tokens=ask_for_tokens()
    payload=json.dumps(special_tokens)+"\n"
    
    subprocess.run(
        [str(tokenizer_binary)],
        input=payload,
        text=True,
        check=True,
    )

if __name__=="__main__":
    main()