import os
import shutil
import subprocess
import sys
from pathlib import Path

BASE_DIR=Path(__file__).resolve().parent
ROOT_DIR=BASE_DIR.parents[1]

def get_python()->str:
    venv_dir=ROOT_DIR/".venv"
    if os.name=="nt":
        venv_py=venv_dir/"Scripts"/"python.exe"
    else:
        venv_py=venv_dir/"bin"/"python"
    return str(venv_py) if venv_py.exists() else sys.executable

def install_dependencies():
    req_file=BASE_DIR/"requirements.txt"
    if not req_file.exists():
        print("[ERROR] requirements.txt not found in api_use.")
        sys.exit(1)

    py_exec=get_python()
    uv_bin=shutil.which("uv")
    print("[1/2] Installing api_use dependencies...")

    if uv_bin:
        subprocess.run([uv_bin,"pip","install","--python",py_exec,"-r",str(req_file)],check=True)
    else:
        subprocess.run([py_exec,"-m","pip","install","-r",str(req_file)],check=True)

def create_env_file():
    env_file=BASE_DIR/".env"
    print("[2/2] Setting up .env file...")

    if env_file.exists():
        print(".env already exists, skipping creation.")
        return

    openrouter_key=input("Enter OPENROUTER_API_KEY (press Enter to leave blank): ").strip()
    nvidia_key=input("Enter NVIDIA_API_KEY (press Enter to leave blank): ").strip()

    content=(
        f"OPENROUTER_API_KEY={openrouter_key}\n"
        f"NVIDIA_API_KEY={nvidia_key}\n"
    )
    env_file.write_text(content,encoding="utf-8")
    print(f"Created {env_file}")

def main():
    print("=== API_USE Setup ===")
    install_dependencies()
    create_env_file()
    print("=== Setup Complete! ===")

if __name__=="__main__":
    try:
        main()
    except subprocess.CalledProcessError as e:
        print(f"[ERROR] Setup failed at command: {' '.join(e.cmd)}")
        sys.exit(e.returncode)
