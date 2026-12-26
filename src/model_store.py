"""Save and load the final model together with its settings and data version."""
import hashlib, json, platform, subprocess, sys
from datetime import date
from pathlib import Path
import joblib

ROOT = Path(__file__).resolve().parents[1]
DATA_FILES = ["candidates.csv", "roles.csv", "applications.csv"]


def data_version(data_dir):
    """sha256 of each data file plus one combined short id (the 'data version')."""
    hashes = {f: hashlib.sha256((Path(data_dir) / f).read_bytes().replace(b"\r\n", b"\n")).hexdigest() for f in DATA_FILES}  # CRLF-safe
    combined = hashlib.sha256("".join(hashes[f] for f in DATA_FILES).encode()).hexdigest()[:12]
    return {"id": combined, "files": hashes}


def _git_commit():
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True,
                              text=True, check=True).stdout.strip()
    except Exception:
        return "unknown"


def save_model(model, settings, metrics, data_dir, out_dir, name="hybrid_v1", extra=None):
    import numpy, pandas, sklearn
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, out / f"{name}.joblib")
    meta = {"model_file": f"{name}.joblib", "saved_on": date.today().isoformat(),
            "model_class": type(model).__name__, "settings": settings,
            "training_cutoff": "applications before 2026-07-01 (train split)",
            "data_version": data_version(data_dir), "metrics": metrics,
            "versions": {"python": platform.python_version(), "pandas": pandas.__version__,
                         "numpy": numpy.__version__, "scikit-learn": sklearn.__version__,
                         "joblib": joblib.__version__},
            "git_commit": _git_commit()}
    if extra:
        meta.update(extra)
    (out / f"{name}_meta.json").write_text(json.dumps(meta, indent=2))
    return meta


def load_model(model_dir=None, name="hybrid_v1"):
    d = Path(model_dir) if model_dir else ROOT / "models"
    sys.path.insert(0, str(ROOT / "src"))             # needed to unpickle the Hybrid class
    return joblib.load(d / f"{name}.joblib"), json.loads((d / f"{name}_meta.json").read_text())
