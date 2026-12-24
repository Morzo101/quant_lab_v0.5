#!/usr/bin/env python3
"""Prepara el entorno virtual local de Quant Lab sin borrar el anterior."""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
IMPORTS = "import numpy, pandas, matplotlib, yfinance, scipy, statsmodels, arch, sklearn"


def environment_python(venv: Path) -> Path:
    return venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def environment_ready(venv: Path) -> bool:
    python = environment_python(venv)
    if not python.is_file():
        return False
    try:
        return subprocess.run([str(python), "-c", IMPORTS], capture_output=True,
                              timeout=60, check=False).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def activation_matches(venv: Path) -> bool:
    script = venv / ("Scripts/activate.bat" if os.name == "nt" else "bin/activate")
    try:
        return str(venv) in script.read_text(encoding="utf-8")
    except OSError:
        return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--venv", type=Path, default=ROOT / ".venv")
    args = parser.parse_args()
    venv = args.venv.expanduser().absolute()
    if venv.exists() and not (venv / "pyvenv.cfg").is_file():
        print(f"No se modificará {venv} porque no parece un entorno virtual.", file=sys.stderr)
        return 1
    try:
        if venv.exists() and not (environment_ready(venv) and activation_matches(venv)):
            backup = venv.with_name(venv.name + ".backup-" + datetime.now().strftime("%Y%m%d-%H%M%S-%f"))
            venv.rename(backup)
            print(f"Entorno anterior conservado en {backup}", flush=True)
        if not venv.exists():
            base_python = getattr(sys, "_base_executable", sys.executable)
            subprocess.run([base_python, "-m", "venv", str(venv)], check=True)
        python = environment_python(venv)
        subprocess.run([str(python), "-m", "pip", "install", "-r", str(ROOT / "requirements.txt")],
                       check=True)
        if not environment_ready(venv):
            print("No se pudieron importar todas las dependencias.", file=sys.stderr)
            return 1
        print(f"Entorno preparado. Ejecuta {python} {ROOT / 'main.py'}")
        return 0
    except (OSError, subprocess.CalledProcessError) as exc:
        print(f"No se pudo preparar el entorno. Revisa el error anterior. {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
