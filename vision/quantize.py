"""Model-size and quantization utilities.

Important: torch.ao.quantization.quantize_dynamic quantizes the Linear layer
here; it does not make Conv2d weights fully INT8. Results are therefore labelled
"dynamic INT8 (Linear)" unless a future embedded export is verified.
"""
import os
import torch
import torch.nn as nn


def quantize_model(model):
    return torch.ao.quantization.quantize_dynamic(model, {nn.Linear}, dtype=torch.qint8)


def model_size_kb(model):
    # Quantized PyTorch modules may expose torch.dtype / packed-parameter
    # metadata in state_dict(), so serialise the state dict directly rather
    # than assuming every value is a tensor.
    tmp = "/tmp/model_size_tmp.pt"
    torch.save(model.state_dict(), tmp)
    size = os.path.getsize(tmp) / 1024.0
    os.remove(tmp)
    return size


def estimate_macs(model, input_shape=(1, 3, 96, 96)):
    macs = 0
    hooks = []
    with torch.no_grad():
        def conv_hook(module, inp, out):
            if isinstance(module, nn.Conv2d):
                out_h, out_w = out.shape[-2:]
                kernel = module.kernel_size[0] * module.kernel_size[1]
                macs_nonlocal[0] += out_h * out_w * module.out_channels * kernel * (module.in_channels // module.groups)
        def linear_hook(module, inp, out):
            macs_nonlocal[0] += module.in_features * module.out_features
        macs_nonlocal = [0]
        for m in model.modules():
            if isinstance(m, nn.Conv2d): hooks.append(m.register_forward_hook(conv_hook))
            elif isinstance(m, nn.Linear): hooks.append(m.register_forward_hook(linear_hook))
        model.eval()(torch.zeros(*input_shape))
        for h in hooks: h.remove()
    return int(macs_nonlocal[0])


def benchmark_cpu(model, repeats=100, warmup=20, input_shape=(1, 3, 96, 96)):
    """Desktop reference benchmark, not an ESP32 measurement."""
    import time
    model = model.cpu().eval()
    x = torch.randn(*input_shape)
    with torch.no_grad():
        for _ in range(warmup): model(x)
        times = []
        for _ in range(repeats):
            t0 = time.perf_counter(); model(x); times.append((time.perf_counter() - t0) * 1000)
    arr = torch.tensor(times)
    return {"mean_ms": float(arr.mean()), "median_ms": float(arr.median()),
            "p95_ms": float(torch.quantile(arr, 0.95)), "repeats": repeats}


def quantize_static_fx(model, calibration_X, max_samples=256, backend="x86"):
    """Post-training static INT8 reference quantization for Conv/Linear on CPU.

    This is an evaluation/export artifact, not proof of embedded deployment.
    The calibration set must be drawn from the training split only.
    """
    from copy import deepcopy
    from torch.ao.quantization.quantize_fx import prepare_fx, convert_fx
    from torch.ao.quantization import get_default_qconfig_mapping

    q = deepcopy(model).cpu().eval()
    qconfig = get_default_qconfig_mapping(backend)
    example = torch.tensor(calibration_X[:1], dtype=torch.float32).permute(0, 3, 1, 2) / 255.0
    prepared = prepare_fx(q, qconfig, example)
    xs = torch.tensor(calibration_X[:max_samples], dtype=torch.float32).permute(0, 3, 1, 2) / 255.0
    with torch.no_grad():
        for start in range(0, len(xs), 32):
            prepared(xs[start:start + 32])
    return convert_fx(prepared).eval()
