"""Generic torch_npu shim over CANN camodel libruntime.so (import or pytest plugin).

Allows running PyTorch / Triton-Ascend workloads on the Ascend960
(dav_9201) CA-model simulator without an Ascend960-enabled torch_npu wheel.

Usage:
  - Pytest:     python -m pytest -sv -p camodel_npu_plugin <test_file.py>
  - Standalone: import camodel_npu_plugin  # before importing torch_npu

Environment variables:
  - CAMODEL_ALLOW_TEARDOWN=1: Disable os._exit() in pytest_unconfigure so native
    C++ teardown behavior (including dav_9201 teardown SIGSEGV) can be inspected.
"""

from __future__ import annotations

import ctypes
import os
import sys
import types
import torch


class _FakeDevice:
    def __init__(self, dev_type: str = "npu", index: int | None = 0):
        self.type = dev_type
        self.index = 0 if index is None else int(index)

    def __repr__(self) -> str:
        return f"device(type='{self.type}', index={self.index})"

    def __str__(self) -> str:
        return f"{self.type}:{self.index}"

    def __eq__(self, other) -> bool:
        if isinstance(other, _FakeDevice):
            return self.type == other.type and self.index == other.index
        return False

    def __hash__(self) -> int:
        return hash((self.type, self.index))


class _CamodelStorage:
    def __init__(self, ptr: int, nbytes: int, device: _FakeDevice):
        self._ptr = int(ptr)
        self._nbytes = int(nbytes)
        self.device = device

    def data_ptr(self) -> int:
        return self._ptr

    def nbytes(self) -> int:
        return self._nbytes


class _CamodelRuntime:
    RT_MEMORY_HBM = 2
    RT_MEMCPY_HOST_TO_DEVICE = 1
    RT_MEMCPY_DEVICE_TO_HOST = 2

    def __init__(self):
        self._initialized = False
        self.rt = None
        self.stream = None
        self._allocs: list[ctypes.c_void_p] = []

    def ensure_init(self) -> None:
        if self._initialized:
            return
        self.rt = ctypes.CDLL("libruntime.so", mode=ctypes.RTLD_GLOBAL)

        self.rt.rtSetDevice.argtypes = [ctypes.c_int32]
        self.rt.rtSetDevice.restype = ctypes.c_int
        self.rt.rtMalloc.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_uint64,
            ctypes.c_uint32,
            ctypes.c_uint16,
        ]
        self.rt.rtMalloc.restype = ctypes.c_int
        self.rt.rtFree.argtypes = [ctypes.c_void_p]
        self.rt.rtFree.restype = ctypes.c_int
        self.rt.rtMemcpy.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_int,
        ]
        self.rt.rtMemcpy.restype = ctypes.c_int
        self.rt.rtStreamCreate.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_int32]
        self.rt.rtStreamCreate.restype = ctypes.c_int
        self.rt.rtStreamSynchronize.argtypes = [ctypes.c_void_p]
        self.rt.rtStreamSynchronize.restype = ctypes.c_int

        rc = self.rt.rtSetDevice(0)
        if rc != 0:
            raise RuntimeError(f"rtSetDevice(0) failed: {rc}")
        self.stream = ctypes.c_void_p()
        rc = self.rt.rtStreamCreate(ctypes.byref(self.stream), 0)
        if rc != 0:
            raise RuntimeError(f"rtStreamCreate failed: {rc}")
        self._initialized = True

    def synchronize(self) -> None:
        if not self._initialized:
            return
        rc = self.rt.rtStreamSynchronize(self.stream)
        if rc != 0:
            raise RuntimeError(f"rtStreamSynchronize failed: {rc}")

    def upload(self, cpu_tensor: torch.Tensor) -> ctypes.c_void_p:
        self.ensure_init()
        t = cpu_tensor.detach().cpu().contiguous()
        nbytes = max(1, t.numel() * t.element_size())
        dev = ctypes.c_void_p()
        rc = self.rt.rtMalloc(ctypes.byref(dev), nbytes, self.RT_MEMORY_HBM, 0)
        if rc != 0:
            raise RuntimeError(f"rtMalloc({nbytes}) failed: {rc}")
        if t.numel() > 0:
            rc = self.rt.rtMemcpy(
                dev,
                t.numel() * t.element_size(),
                ctypes.c_void_p(t.data_ptr()),
                t.numel() * t.element_size(),
                self.RT_MEMCPY_HOST_TO_DEVICE,
            )
            if rc != 0:
                raise RuntimeError(f"rtMemcpy H2D failed: {rc}")
        self._allocs.append(dev)
        return dev

    def download(self, dev: ctypes.c_void_p, shape, dtype: torch.dtype) -> torch.Tensor:
        self.synchronize()
        out = torch.empty(shape, dtype=dtype, device="cpu")
        nbytes = out.numel() * out.element_size()
        if nbytes > 0:
            rc = self.rt.rtMemcpy(
                ctypes.c_void_p(out.data_ptr()),
                nbytes,
                dev,
                nbytes,
                self.RT_MEMCPY_DEVICE_TO_HOST,
            )
            if rc != 0:
                raise RuntimeError(f"rtMemcpy D2H failed: {rc}")
        return out


_RUNTIME = _CamodelRuntime()


class _CamodelNpuTensor:
    """Device-backed tensor wrapper compatible with Triton / PyTorch NPU launchers."""

    def __init__(self, dev_ptr: ctypes.c_void_p, shape, dtype: torch.dtype, strides=None):
        self._dev_ptr = dev_ptr
        self._shape = torch.Size(shape)
        self._dtype = dtype
        if strides is None:
            st = []
            acc = 1
            for d in reversed(self._shape):
                st.append(acc)
                acc *= d
            self._strides = tuple(reversed(st))
        else:
            self._strides = tuple(strides)
        self.device = _FakeDevice("npu", 0)

    @property
    def shape(self) -> torch.Size:
        return self._shape

    @property
    def dtype(self) -> torch.dtype:
        return self._dtype

    @property
    def ndim(self) -> int:
        return len(self._shape)

    def size(self, dim=None):
        return self._shape if dim is None else self._shape[dim]

    def numel(self) -> int:
        n = 1
        for d in self._shape:
            n *= d
        return n

    def element_size(self) -> int:
        return torch.empty((), dtype=self._dtype).element_size()

    def stride(self, dim=None):
        return self._strides if dim is None else self._strides[dim]

    def is_contiguous(self) -> bool:
        return True

    def data_ptr(self) -> int:
        return int(self._dev_ptr.value)

    def untyped_storage(self) -> _CamodelStorage:
        return _CamodelStorage(
            self.data_ptr(), self.numel() * self.element_size(), self.device
        )

    def contiguous(self) -> _CamodelNpuTensor:
        return self

    def detach(self) -> _CamodelNpuTensor:
        return self

    def clone(self) -> _CamodelNpuTensor:
        cpu_t = self.cpu()
        return _CamodelNpuTensor(_RUNTIME.upload(cpu_t), cpu_t.shape, cpu_t.dtype)

    def reshape(self, *shape) -> _CamodelNpuTensor:
        if len(shape) == 1 and isinstance(shape[0], (tuple, list, torch.Size)):
            shape = tuple(shape[0])
        resolved = torch.empty(self._shape, device="meta").reshape(shape).shape
        return _CamodelNpuTensor(self._dev_ptr, resolved, self._dtype)

    view = reshape

    def cpu(self) -> torch.Tensor:
        return _RUNTIME.download(self._dev_ptr, self._shape, self._dtype)

    def to(self, *args, **kwargs):
        dev = kwargs.get("device", args[0] if args else None)
        dtype = kwargs.get("dtype")
        if isinstance(dev, torch.dtype) and dtype is None:
            dtype = dev
            dev = None
        if dev == "cpu" or getattr(dev, "type", None) == "cpu":
            t = self.cpu()
            return t.to(dtype=dtype) if dtype is not None else t
        if dtype is not None and dtype != self._dtype:
            return self.cpu().to(dtype=dtype)
        return self

    def float(self) -> torch.Tensor:
        return self.cpu().float()

    def half(self) -> torch.Tensor:
        return self.cpu().half()

    def bfloat16(self) -> torch.Tensor:
        return self.cpu().bfloat16()

    def double(self) -> torch.Tensor:
        return self.cpu().double()

    def int(self) -> torch.Tensor:
        return self.cpu().int()

    def long(self) -> torch.Tensor:
        return self.cpu().long()

    def bool(self) -> torch.Tensor:
        return self.cpu().bool()

    def abs(self) -> torch.Tensor:
        return self.cpu().abs()

    def all(self, *args, **kwargs):
        return self.cpu().all(*args, **kwargs)

    def any(self, *args, **kwargs):
        return self.cpu().any(*args, **kwargs)

    def item(self):
        return self.cpu().item()

    def __sub__(self, other):
        other_t = other.cpu() if isinstance(other, _CamodelNpuTensor) else other
        return self.cpu() - other_t

    def __rsub__(self, other):
        other_t = other.cpu() if isinstance(other, _CamodelNpuTensor) else other
        return other_t - self.cpu()

    def __add__(self, other):
        other_t = other.cpu() if isinstance(other, _CamodelNpuTensor) else other
        return self.cpu() + other_t

    def __mul__(self, other):
        other_t = other.cpu() if isinstance(other, _CamodelNpuTensor) else other
        return self.cpu() * other_t

    def __truediv__(self, other):
        other_t = other.cpu() if isinstance(other, _CamodelNpuTensor) else other
        return self.cpu() / other_t

    @classmethod
    def __torch_function__(cls, func, types_, args=(), kwargs=None):
        def _unwrap(x):
            if isinstance(x, _CamodelNpuTensor):
                return x.cpu()
            if isinstance(x, tuple):
                return tuple(_unwrap(v) for v in x)
            if isinstance(x, list):
                return [_unwrap(v) for v in x]
            if isinstance(x, dict):
                return {k: _unwrap(v) for k, v in x.items()}
            return x

        new_args = _unwrap(args)
        new_kwargs = _unwrap(kwargs or {})
        return func(*new_args, **new_kwargs)


def _is_npu_device(dev) -> bool:
    if isinstance(dev, _FakeDevice):
        return dev.type == "npu"
    if isinstance(dev, str):
        return dev == "npu" or dev.startswith("npu:")
    return False


def _install_shim() -> None:
    if getattr(torch, "_camodel_npu_shimmed", False):
        return

    torch_npu_mod = types.ModuleType("torch_npu")
    c_mod = types.ModuleType("torch_npu._C")

    def _get_raw_stream(device=0):
        _RUNTIME.ensure_init()
        return int(_RUNTIME.stream.value)

    c_mod._npu_getCurrentRawStream = _get_raw_stream
    torch_npu_mod._C = c_mod

    npu_ns = types.SimpleNamespace(
        current_device=lambda: (_RUNTIME.ensure_init() or 0),
        set_device=lambda idx: _RUNTIME.ensure_init(),
        synchronize=lambda device=None: _RUNTIME.synchronize(),
        is_available=lambda: True,
        device_count=lambda: 1,
    )
    torch.npu = npu_ns
    torch_npu_mod.npu = npu_ns
    sys.modules["torch_npu"] = torch_npu_mod
    sys.modules["torch_npu._C"] = c_mod

    _orig_device = torch.device

    def _patched_device(dev, index=None):
        if isinstance(dev, _FakeDevice):
            return dev
        if isinstance(dev, str) and (dev == "npu" or dev.startswith("npu:")):
            if ":" in dev and index is None:
                index = int(dev.split(":", 1)[1])
            return _FakeDevice("npu", 0 if index is None else index)
        return _orig_device(dev) if index is None else _orig_device(dev, index)

    torch.device = _patched_device

    _orig_tensor_to = torch.Tensor.to

    def _patched_tensor_to(self, *args, **kwargs):
        dev = kwargs.get("device", args[0] if args else None)
        if _is_npu_device(dev):
            cpu_t = self
            dtype = kwargs.get("dtype")
            if dtype is not None:
                cpu_t = cpu_t.to(dtype=dtype)
            dev_ptr = _RUNTIME.upload(cpu_t)
            return _CamodelNpuTensor(dev_ptr, cpu_t.shape, cpu_t.dtype)
        return _orig_tensor_to(self, *args, **kwargs)

    torch.Tensor.to = _patched_tensor_to

    _orig_full_like = torch.full_like
    _orig_empty_like = torch.empty_like
    _orig_zeros_like = torch.zeros_like
    _orig_ones_like = torch.ones_like
    _orig_full = torch.full
    _orig_empty = torch.empty
    _orig_zeros = torch.zeros
    _orig_ones = torch.ones

    def _patched_full_like(inp, fill_value, **kwargs):
        if isinstance(inp, _CamodelNpuTensor) or _is_npu_device(kwargs.get("device")):
            dtype = kwargs.get("dtype", inp.dtype)
            cpu_t = _orig_full(inp.shape, fill_value, dtype=dtype, device="cpu")
            return _CamodelNpuTensor(_RUNTIME.upload(cpu_t), cpu_t.shape, cpu_t.dtype)
        return _orig_full_like(inp, fill_value, **kwargs)

    def _patched_empty_like(inp, **kwargs):
        if isinstance(inp, _CamodelNpuTensor) or _is_npu_device(kwargs.get("device")):
            dtype = kwargs.get("dtype", inp.dtype)
            cpu_t = _orig_empty(inp.shape, dtype=dtype, device="cpu")
            return _CamodelNpuTensor(_RUNTIME.upload(cpu_t), cpu_t.shape, cpu_t.dtype)
        return _orig_empty_like(inp, **kwargs)

    def _patched_zeros_like(inp, **kwargs):
        if isinstance(inp, _CamodelNpuTensor) or _is_npu_device(kwargs.get("device")):
            dtype = kwargs.get("dtype", inp.dtype)
            cpu_t = _orig_zeros(inp.shape, dtype=dtype, device="cpu")
            return _CamodelNpuTensor(_RUNTIME.upload(cpu_t), cpu_t.shape, cpu_t.dtype)
        return _orig_zeros_like(inp, **kwargs)

    def _patched_ones_like(inp, **kwargs):
        if isinstance(inp, _CamodelNpuTensor) or _is_npu_device(kwargs.get("device")):
            dtype = kwargs.get("dtype", inp.dtype)
            cpu_t = _orig_ones(inp.shape, dtype=dtype, device="cpu")
            return _CamodelNpuTensor(_RUNTIME.upload(cpu_t), cpu_t.shape, cpu_t.dtype)
        return _orig_ones_like(inp, **kwargs)

    def _patched_full(size, fill_value, **kwargs):
        if _is_npu_device(kwargs.get("device")):
            kw = dict(kwargs)
            kw["device"] = "cpu"
            cpu_t = _orig_full(size, fill_value, **kw)
            return _CamodelNpuTensor(_RUNTIME.upload(cpu_t), cpu_t.shape, cpu_t.dtype)
        return _orig_full(size, fill_value, **kwargs)

    def _patched_empty(*args, **kwargs):
        if _is_npu_device(kwargs.get("device")):
            kw = dict(kwargs)
            kw["device"] = "cpu"
            cpu_t = _orig_empty(*args, **kw)
            return _CamodelNpuTensor(_RUNTIME.upload(cpu_t), cpu_t.shape, cpu_t.dtype)
        return _orig_empty(*args, **kwargs)

    def _patched_zeros(*args, **kwargs):
        if _is_npu_device(kwargs.get("device")):
            kw = dict(kwargs)
            kw["device"] = "cpu"
            cpu_t = _orig_zeros(*args, **kw)
            return _CamodelNpuTensor(_RUNTIME.upload(cpu_t), cpu_t.shape, cpu_t.dtype)
        return _orig_zeros(*args, **kwargs)

    def _patched_ones(*args, **kwargs):
        if _is_npu_device(kwargs.get("device")):
            kw = dict(kwargs)
            kw["device"] = "cpu"
            cpu_t = _orig_ones(*args, **kw)
            return _CamodelNpuTensor(_RUNTIME.upload(cpu_t), cpu_t.shape, cpu_t.dtype)
        return _orig_ones(*args, **kwargs)

    torch.full_like = _patched_full_like
    torch.empty_like = _patched_empty_like
    torch.zeros_like = _patched_zeros_like
    torch.ones_like = _patched_ones_like
    torch.full = _patched_full
    torch.empty = _patched_empty
    torch.zeros = _patched_zeros
    torch.ones = _patched_ones

    torch._camodel_npu_shimmed = True


_install_shim()

_LAST_EXITSTATUS = 0


def pytest_runtest_setup(item):
    # Optional hook: only activates when a test suite imports a `golden` helper module.
    golden_mod = sys.modules.get("golden")
    if golden_mod is not None and not getattr(golden_mod, "_camodel_patched", False):
        def _patched_map(value, fn):
            if isinstance(value, (torch.Tensor, _CamodelNpuTensor)):
                return fn(value)
            if isinstance(value, dict):
                return {k: _patched_map(v, fn) for k, v in value.items()}
            if isinstance(value, tuple):
                return tuple(_patched_map(v, fn) for v in value)
            if isinstance(value, list):
                return [_patched_map(v, fn) for v in value]
            return value

        golden_mod._map = _patched_map
        golden_mod._camodel_patched = True


def pytest_sessionfinish(session, exitstatus):
    global _LAST_EXITSTATUS
    _LAST_EXITSTATUS = int(exitstatus)


def pytest_unconfigure(config):
    if _RUNTIME._initialized and os.environ.get("CAMODEL_ALLOW_TEARDOWN") != "1":
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(_LAST_EXITSTATUS)
