"""
run.py — Cross-platform launcher for ILI-AutoEval.

Usage:
    python run.py          (Windows, Linux, macOS)
    python3 run.py         (macOS / Linux)

No network access required. Pure desktop app (Tkinter + SQLite).
Works on restricted PCs where web-based tools (Streamlit, FastAPI) are blocked.
"""

from __future__ import annotations

import importlib.util
import os
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).parent.resolve()
APP  = ROOT / 'app.py'

# ── Ensure the project root is on sys.path ───────────────────────────
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _missing_packages() -> list[str]:
    """Return pip install names of packages whose module spec cannot be found."""
    checks = [
        ('pandas',      'pandas'),
        ('numpy',       'numpy'),
        ('sklearn',     'scikit-learn'),
        ('xgboost',     'xgboost'),
        ('shap',        'shap'),
        ('statsmodels', 'statsmodels'),
        ('cleanlab',    'cleanlab'),
        ('scipy',       'scipy'),
        ('matplotlib',  'matplotlib'),
    ]
    return [pip for mod, pip in checks if importlib.util.find_spec(mod) is None]


def _xgboost_loads() -> bool:
    try:
        import xgboost  # noqa: F401
        return True
    except Exception:
        return False


def _sklearn_libomp_dir() -> str | None:
    """Find libomp.dylib bundled inside scikit-learn (macOS only)."""
    try:
        import sklearn
        d = pathlib.Path(sklearn.__file__).parent / '.dylibs'
        if (d / 'libomp.dylib').exists():
            return str(d)
    except Exception:
        pass
    return None


def _launch_direct() -> None:
    """Import and run app.py in this process (works when env is already correct)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location('__main__', str(APP))
    mod  = importlib.util.module_from_spec(spec)
    mod.__file__ = str(APP)
    spec.loader.exec_module(mod)


def main() -> None:
    os.chdir(ROOT)  # ensure relative paths that still exist work as expected

    # ── Check required packages are installed ────────────────────────
    missing = _missing_packages()
    if missing:
        print("ERROR: The following packages are not installed:\n")
        for pkg in missing:
            print(f"  {pkg}")
        print(
            "\nInstall them with:\n"
            f"  {sys.executable} -m pip install " + " ".join(missing) + "\n"
            "\nIf the machine has no internet access, install from wheels:\n"
            "  1. On a connected machine: pip download -r requirements.txt -d wheels/\n"
            "  2. Copy the wheels/ folder to this machine\n"
            f"  3. {sys.executable} -m pip install --no-index --find-links=wheels/ -r requirements.txt\n"
        )
        sys.exit(1)

    # ── Windows / Linux: launch directly ────────────────────────────
    if sys.platform != 'darwin':
        _launch_direct()
        return

    # ── macOS: check if xgboost loads as-is ─────────────────────────
    if _xgboost_loads():
        _launch_direct()
        return

    # ── macOS fallback: use sklearn's bundled libomp ─────────────────
    # DYLD_LIBRARY_PATH must be set before the dynamic linker runs,
    # so we re-launch as a subprocess with the environment variable set.
    libomp_dir = _sklearn_libomp_dir()
    if libomp_dir is None:
        print(
            "\nERROR: XGBoost cannot load libomp.dylib on this Mac.\n"
            "Fix options:\n"
            "  1. brew install libomp          (if Homebrew is available)\n"
            "  2. conda install -c conda-forge xgboost\n"
            "  3. pip install scikit-learn     (provides a bundled libomp)\n"
        )
        sys.exit(1)

    env = os.environ.copy()
    existing = env.get('DYLD_LIBRARY_PATH', '')
    env['DYLD_LIBRARY_PATH'] = f"{libomp_dir}:{existing}" if existing else libomp_dir

    result = subprocess.run(
        [sys.executable, str(APP)],
        env=env,
        cwd=str(ROOT),
    )
    sys.exit(result.returncode)


if __name__ == '__main__':
    main()
