import os
import shutil
import subprocess
import sys
from pathlib import Path


ROOT=Path(__file__).resolve().parent


def run(cmd:list[str],cwd:Path=ROOT):
    print(f"> {' '.join(cmd)}")
    subprocess.run(cmd,cwd=cwd,check=True)

def has_msvc()->bool:
    if shutil.which("link.exe") is not None:
        return True

    vswhere_paths=[
        Path(os.environ.get("ProgramFiles(x86)",r"C:\Program Files (x86)"))/"Microsoft Visual Studio"/"Installer"/"vswhere.exe",
        Path(os.environ.get("ProgramFiles",r"C:\Program Files"))/"Microsoft Visual Studio"/"Installer"/"vswhere.exe",
    ]

    for vswhere in vswhere_paths:
        if vswhere.exists():
            res=subprocess.run(
                [
                    str(vswhere),
                    "-latest",
                    "-products",
                    "*",
                    "-requires",
                    "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
                    "-property",
                    "installationPath",
                ],
                capture_output=True,
                text=True,
            )
            if res.returncode==0 and res.stdout.strip():
                return True
    return False

def ensure_windows_toolchain():
    if os.name!="nt" or has_msvc():
        return

    if shutil.which("rustup") is None:
        print("[ERROR] rustup was not found in PATH.")
        sys.exit(1)

    target="stable-x86_64-pc-windows-gnu"

    active=subprocess.run(["rustup","show","active-toolchain"],capture_output=True,text=True)
    if active.returncode==0 and target in active.stdout:
        return

    print("[INFO] MSVC not found. Switching Rust toolchain to GNU...")
    run(["rustup","toolchain","install",target])
    run(["rustup","default",target])

def main():
    print("=== SLM-CREATOR Environment Setup ===")

    if shutil.which("cargo") is None:
        print("[ERROR] Rust/Cargo was not found in PATH.")
        print("Install Rust from https://rustup.rs and re-run this setup.")
        sys.exit(1)

    ensure_windows_toolchain()

    venv_dir=ROOT/".venv"

    if not venv_dir.exists():
        print("[1/4] Creating Python virtual environment (.venv)...")
        run([sys.executable,"-m","venv",str(venv_dir)])

    else:
        print("[1/4] Virtual environment (.venv) already exists.")

    if os.name=="nt":
        venv_python=venv_dir/"Scripts"/"python.exe"
        venv_uv=venv_dir/"Scripts"/"uv.exe"
    else:
        venv_python=venv_dir/"bin"/"python"
        venv_uv=venv_dir/"bin"/"uv"

    print("[2/4] Installing Python dependencies...")
    req_file=ROOT /"requirements.txt"
    if not req_file.exists():
        print("[ERROR] requirements.txt not found in project root.")
        sys.exit(1)

    if not venv_uv.exists():
        run([str(venv_python),"-m","pip","install","--upgrade","pip","uv"])

    run(
        [
            str(venv_uv),
            "pip",
            "install",
            "--python",
            str(venv_python),
            "-r",
            str(req_file),
        ]
    )
    print("[3/4] Installing PyTorch...")
    run(
        [
            str(venv_uv),
            "pip",
            "install",
            "--python",
            str(venv_python),
            "--torch-backend=auto",
            "torch",
        ]
    )    
    print("[4/4] Building Rust crates (sizer_core & tokenizer_core)...")

    for crate in ["sizer_core","tokenizer_core"]:
        crate_dir=ROOT/crate

        if not (crate_dir/"Cargo.toml").exists():
            print(f"[ERROR] Missing Rust crate: {crate} (Cargo.toml not found).")
            sys.exit(1)
            
        print(f"Building {crate}...")
        run(["cargo","build","--release"],cwd=crate_dir)

    print("=== Setup Complete! ===")
    if os.name=="nt":
        print(r"Activate environment: .venv\Scripts\activate")
    else:
        print("Activate environment: source .venv/bin/activate")

if __name__=="__main__":
    try:
        main()
    except subprocess.CalledProcessError as e:
        print(f"[ERROR] Setup failed at command: {' '.join(e.cmd)}")
        sys.exit(e.returncode)
