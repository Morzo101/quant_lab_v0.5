#!/usr/bin/env python3
"""Punto de entrada principal de Quant Lab."""
import os
import sys
from pathlib import Path

from setup_env import IMPORTS, environment_python

ROOT = Path(__file__).resolve().parent


def prepare_runtime() -> bool:
    """Usa el entorno del proyecto y detecta dependencias antes de abrir el menú."""
    import subprocess

    venv = ROOT / ".venv"
    python = environment_python(venv)
    if python.is_file() and Path(sys.prefix).resolve() != venv.resolve():
        try:
            os.execv(str(python), [str(python), str(ROOT / "main.py"), *sys.argv[1:]])
        except OSError as exc:
            print(f"No se pudo iniciar el entorno local: {exc}")
            print("Desde la carpeta del proyecto ejecuta: python3 setup_env.py")
            return False
    try:
        result = subprocess.run([sys.executable, "-c", IMPORTS], capture_output=True,
                                text=True, timeout=60, check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        print(f"No se pudieron comprobar las dependencias: {exc}")
        return False
    if result.returncode:
        print("Faltan dependencias o el entorno de Python no funciona correctamente.")
        print(result.stderr.strip().splitlines()[-1] if result.stderr.strip() else "")
        print("Desde la carpeta del proyecto ejecuta")
        print("  python3 setup_env.py")
        print("Después inicia con")
        print("  .venv/bin/python main.py")
        return False
    return True


def main() -> int:
    if prepare_runtime():
        from menu import main as run_menu
        run_menu()
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
