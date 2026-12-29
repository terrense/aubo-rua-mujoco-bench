"""Standalone CUDA launch latency diagnostic. Run under the external timing lock.

No Kit, policy, physics, or score. WSL and native Windows share the host driver.
CUDA events measure a stream interval, including any gaps between submissions.
"""
import argparse
from contextlib import ExitStack
import ctypes as C
import hashlib
import json
import math
import os
import platform
import sys
import time


PTX = b""".version 7.0
.target sm_70
.address_size 64
.visible .entry noop() { ret; }
"""
I, U, H, P = C.c_int, C.c_uint, C.c_void_p, C.POINTER
UUID = C.c_ubyte * 16
ABI = {
    "cuInit": (U,),
    "cuDriverGetVersion": (P(I),),
    "cuDeviceGet": (P(I), I),
    "cuDeviceGetName": (P(C.c_char), I, I),
    "cuDeviceGetUuid_v2": (P(UUID), I),
    "cuCtxCreate_v2": (P(H), U, I),
    "cuCtxDestroy_v2": (H,),
    "cuModuleLoadData": (P(H), H),
    "cuModuleGetFunction": (P(H), H, C.c_char_p),
    "cuModuleUnload": (H,),
    "cuStreamCreate": (P(H), U),
    "cuStreamSynchronize": (H,),
    "cuStreamDestroy_v2": (H,),
    "cuEventCreate": (P(H), U),
    "cuEventRecord": (H, H),
    "cuEventElapsedTime": (P(C.c_float), H, H),
    "cuEventDestroy_v2": (H,),
    "cuLaunchKernel": (H, U, U, U, U, U, U, U, H, P(H), P(H)),
}


def checked(code, func, args):
    if code:
        raise RuntimeError(f"{func.__name__} returned CUDA error {code}")
    return code


def driver():
    if sys.platform == "win32":
        lib = C.WinDLL("nvcuda.dll")
    else:
        lib = C.CDLL("libcuda.so.1")
    for name, signature in ABI.items():
        func = getattr(lib, name)
        func.argtypes = signature
        func.restype = I
        func.errcheck = checked
    return lib


def summary(values):
    """Linear empirical quantiles. Inputs are microseconds per operation."""
    values = sorted(values)
    if not values or not all(math.isfinite(x) and x >= 0 for x in values):
        raise ValueError("invalid latency sample")

    def percentile(p):
        x = p * (len(values) - 1)
        i = int(x)
        return round(values[i] + (x - i) * (values[math.ceil(x)] - values[i]), 6)

    return dict(n=len(values), p50=percentile(.5), p95=percentile(.95))


def measure(api, device=0, samples=500, batch=64, warmup=40):
    if device < 0 or min(samples, batch, warmup) < 1:
        raise ValueError("invalid device or sample count")
    api.cuInit(0)
    version, gpu, uid, name = I(), I(), UUID(), C.create_string_buffer(256)
    api.cuDriverGetVersion(C.byref(version))
    api.cuDeviceGet(C.byref(gpu), device)
    api.cuDeviceGetUuid_v2(C.byref(uid), gpu)
    api.cuDeviceGetName(name, len(name), gpu)
    timings = {k: [] for k in ("empty_sync", "launch_sync", "batch_submit",
                                "batch_sync", "batch_event")}
    with ExitStack() as stack:
        ctx, module, kernel, stream, start, stop = (H() for _ in range(6))
        api.cuCtxCreate_v2(C.byref(ctx), 0, gpu)
        stack.callback(api.cuCtxDestroy_v2, ctx)
        image = C.create_string_buffer(PTX)
        api.cuModuleLoadData(C.byref(module), image)
        stack.callback(api.cuModuleUnload, module)
        api.cuModuleGetFunction(C.byref(kernel), module, b"noop")
        api.cuStreamCreate(C.byref(stream), 1)  # CU_STREAM_NON_BLOCKING
        stack.callback(api.cuStreamDestroy_v2, stream)
        for event in (start, stop):
            api.cuEventCreate(C.byref(event), 0)
            stack.callback(api.cuEventDestroy_v2, event)
        sync, launch = api.cuStreamSynchronize, api.cuLaunchKernel
        stack.callback(sync, stream)  # drain even if a launch or timer fails
        args = (kernel, 1, 1, 1, 1, 1, 1, 0, stream, None, None)
        clock = time.perf_counter_ns
        ms = C.c_float()
        for i in range(-warmup, samples):
            a = clock()
            sync(stream)
            b = clock()
            launch(*args)
            sync(stream)
            c = clock()
            # Keep event packets out of host-only measurements.
            for _ in range(batch):
                launch(*args)
            d = clock()
            sync(stream)
            e = clock()
            api.cuEventRecord(start, stream)
            for _ in range(batch):
                launch(*args)
            api.cuEventRecord(stop, stream)
            sync(stream)
            api.cuEventElapsedTime(C.byref(ms), start, stop)
            if i >= 0:
                timings["empty_sync"].append((b - a) / 1000)
                timings["launch_sync"].append((c - b) / 1000)
                timings["batch_submit"].append((d - c) / (1000 * batch))
                timings["batch_sync"].append((e - c) / (1000 * batch))
                timings["batch_event"].append(ms.value * 1000 / batch)
    release = platform.release()
    return dict(scope="diagnostic_only", platform=platform.system(), release=release,
                wsl="microsoft" in release.lower(), python=platform.python_version(),
                driver_api_version=version.value, device=device,
                gpu_name=name.value.decode("utf-8"), gpu_uuid_sha256=hashlib.sha256(bytes(uid)).hexdigest(),
                ptx_sha256=hashlib.sha256(PTX).hexdigest(), batch=batch, warmup=warmup,
                cuda_launch_blocking=os.getenv("CUDA_LAUNCH_BLOCKING") == "1",
                unit="us_per_operation", timings={k: summary(v) for k, v in timings.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--samples", type=int, default=500)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--warmup", type=int, default=40)
    args = parser.parse_args()
    try:
        result = measure(driver(), **vars(args))
    except (AttributeError, OSError, RuntimeError, ValueError) as exc:
        parser.exit(2, f"CUDA probe failed: {exc}\n")
    print(json.dumps(result, allow_nan=False, sort_keys=True))


if __name__ == "__main__":
    main()
