"""Verify a real quantized Adam8bit parameter update before the fitting run."""

import json
import io
from pathlib import Path
import sys


def probe():
    import bitsandbytes as bnb
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("Select the free T4 GPU runtime before running the notebook")
    parameter = torch.nn.Parameter(torch.ones(128, 128, device="cuda", dtype=torch.float32))
    original = parameter.detach().clone()
    optimizer = bnb.optim.Adam8bit([parameter], lr=0.002, weight_decay=0.0)
    parameter.grad = torch.full_like(parameter, 0.1)
    optimizer.step()
    torch.cuda.synchronize()
    state = optimizer.state[parameter]
    delta = float((parameter - original).abs().max())
    if not bool(torch.isfinite(parameter).all()) or delta <= 0:
        raise RuntimeError("Adam8bit did not make a finite parameter update")
    if state["state1"].dtype != torch.uint8 or state["state2"].dtype != torch.uint8:
        raise RuntimeError("Adam8bit moments were not stored as uint8")
    # Exercise the same CPU-loaded optimizer restore path used after runtime loss.
    buffer = io.BytesIO()
    torch.save(optimizer.state_dict(), buffer)
    buffer.seek(0)
    resumed = torch.nn.Parameter(parameter.detach().clone())
    resumed_optimizer = bnb.optim.Adam8bit([resumed], lr=0.002, weight_decay=0.0)
    resumed_optimizer.load_state_dict(torch.load(buffer, map_location="cpu", weights_only=False))
    for value, opt in [(parameter, optimizer), (resumed, resumed_optimizer)]:
        value.grad = torch.full_like(value, -0.07)
        opt.step()
    torch.cuda.synchronize()
    if not torch.equal(parameter, resumed):
        raise RuntimeError("Adam8bit restored update differs from uninterrupted update")
    return {"status": "PASS", "bitsandbytes": bnb.__version__, "torch": torch.__version__,
            "optimizer_resume_exact": True,
            "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0),
            "compute_capability": list(torch.cuda.get_device_capability(0)),
            "parameter_max_change": delta, "moment_dtypes": [str(state[key].dtype) for key in ["state1", "state2"]]}


if __name__ == "__main__":
    path = Path(sys.argv[1])
    try:
        result = probe()
    except Exception as error:
        path.write_text(json.dumps({"status": "FAILED", "error_type": type(error).__name__, "error": str(error)}, indent=2))
        raise
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
