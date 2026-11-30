"""Run in the existing Colab notebook after the compilation-limit failure."""

import hashlib
import json
import os
from pathlib import Path
import urllib.request
import uuid
import zipfile

REVISION = "71d732452788888af37ade94d13fed12a02f5c62"
PATCH_SHA256 = {
    "src/backends.py": "f0550280014517ff5aea1ea7bbc3b38841e4b2334dd9fca02739ce470db0bd7b",
    "src/debug_step4.py": "fd9175f629a1f71c359861f95279e7ec0bdd33a18d52364ca49f9ecdda6472f5",
    "tests/test_evalkit.py": "594e60b457745c05450be8b63d7a7a18871edd56c65412deed66380a423cf0b1",
    "tests/test_debug_recovery.py": "33d55fa79c7bb3356afb11a743b115b38a59ec982a3dd551cc7d5cfd44b5fe3e"
}

required = ["ROOT", "PYTHON", "output_dir", "run_logged", "STATUS", "save_status"]
if not all(name in globals() for name in required):
    raise RuntimeError("Run this recovery cell inside the existing notebook session, with its files still present.")
failed_output = Path(output_dir)
if not failed_output.is_dir() or not failed_output.resolve().is_relative_to((ROOT / "results").resolve()):
    raise RuntimeError("The original debug output directory is unavailable.")
if not os.environ.get("HF_TOKEN"):
    raise RuntimeError("HF_TOKEN is missing. Restore the notebook token environment before recovery.")

tag = uuid.uuid4().hex[:8]
support = ROOT / "results" / ("recovery_context_" + tag)
support.mkdir(parents=True, exist_ok=False)
manifest = json.loads((ROOT / "bundle_manifest.json").read_text())
(support / "original_bundle_manifest.json").write_text(json.dumps(manifest, indent=2))
for relative, expected in PATCH_SHA256.items():
    path = ROOT / relative
    if path.exists():
        backup = support / "original_source" / relative
        backup.parent.mkdir(parents=True, exist_ok=True)
        backup.write_bytes(path.read_bytes())
    url = f"https://raw.githubusercontent.com/daudibrahimhasan/inferred-knowledge/{REVISION}/{relative}"
    with urllib.request.urlopen(url, timeout=60) as response:
        content = response.read()
    if hashlib.sha256(content).hexdigest() != expected:
        raise ValueError(f"Recovery download checksum mismatch for {relative}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    manifest[relative] = {"sha256": expected, "bytes": len(content)}
    print("Updated", relative)
(ROOT / "bundle_manifest.json").write_text(json.dumps(manifest, indent=2))
(support / "recovery_patch.json").write_text(json.dumps({"revision": REVISION, "sha256": PATCH_SHA256}, indent=2))

STATUS["stage"] = "testing_recovery"
save_status()
result = run_logged([str(PYTHON), "-m", "pytest", "tests", "-q"], "unit_tests_recovery.log")
if result == 0:
    output_dir = ROOT / "results" / (failed_output.name + "_recovery_" + tag)
    environment = os.environ.copy()
    environment.update(WANDB_MODE="disabled", HF_HUB_DISABLE_PROGRESS_BARS="1",
                       TOKENIZERS_PARALLELISM="false", PYTHONUNBUFFERED="1")
    STATUS["stage"] = "running_debug_recovery"
    save_status()
    result = run_logged([str(PYTHON), "-u", "src/debug_step4.py", "--config", "configs/debug_step4.json",
                         "--output-dir", str(output_dir), "--resume-from", str(failed_output)],
                        "debug_console.log", env=environment)
    STATUS.update(stage="debug_finished" if result == 0 else "debug_failed", model_run_finished=result == 0,
                  return_code=result, output_directory=str(output_dir.relative_to(ROOT)))
    report = output_dir / "debug_report.md"
    if report.exists():
        print(report.read_text())
else:
    STATUS.update(stage="recovery_tests_failed", model_run_finished=False, return_code=result)
save_status()

from google.colab import files

archive_path = Path("/content") / ("step4_debug_recovery_" + tag + ".zip")
included = []
for folder in ["results", "src", "configs"]:
    included.extend(path for path in (ROOT / folder).rglob("*")
                    if path.is_file() and "__pycache__" not in path.parts)
for relative in ["gate.md", "bundle_manifest.json", "notebook_status.json", "gpu.txt",
                 "data/functions_v2/audit.json", "data/functions_v2/MANIFEST.md"]:
    if (ROOT / relative).is_file():
        included.append(ROOT / relative)
included.extend(ROOT.glob("*.log"))
with zipfile.ZipFile(archive_path, "w", zipfile.ZIP_DEFLATED) as archive:
    for path in sorted(set(included)):
        assert "held_out" not in path.relative_to(ROOT).parts
        archive.write(path, path.relative_to(ROOT).as_posix())
print("Run status:", STATUS["stage"])
print("Download", archive_path.name, "and send it back for review.")
files.download(str(archive_path))
