"""
Triton neural network GloVe inference & 10-epoch training (from pycuda/glove_nn_pycuda.py
and numpy/glove_nn.py) using PyCUDA + cuBLAS (via ctypes) + NumPy — no PyTorch or scikit-cuda.

Best practices applied:
1. Fused kernels on memory-bound paths, dense GEMM left on cuBLAS:
   - mask_batch_kernel: GPU-side random slot masking with zero per-batch HtoD copies.
   - fused_embed_linear_sigmoid_kernel: GPU embedding gather + Linear(N*D -> H)
     + bias + tl.sigmoid (+ optional emb save for backward) in one kernel.
   - fused_bias_softmax_ce_kernel (V <= 4096): single-pass register softmax +
     bias + masked CE loss (+ optional d_logits for training) in one kernel.
   - fused_bias_softmax_ce_online_kernel (V > 4096): tiled online-softmax fallback.
   - sigmoid_bwd_inplace_kernel, sum_cols_kernel, embedding_bwd_kernel, sgd_momentum_kernel:
     GPU backward pass and SGD+momentum updates paired with cuBLAS gradient GEMMs.
2. @triton.autotune + @triton.heuristics:
   - Tunes tile sizes, num_warps, and num_stages per GPU/shape using a pure
     PyCUDA event benchmarker (no torch.cuda dependency).
   - Stack order keeps @triton.heuristics inner so EVEN_M/EVEN_N/EVEN_D/EVEN_V
     can inspect autotuned BLOCK_* sizes and elide boundary masks.
   - Uses reset_to_zero=["loss_acc_ptr"] on kernels using tl.atomic_add.
3. Minimal global memory traffic & launch overhead:
   - Scalar target logit lookup (L1 hit) instead of a full-row reduction.
   - Direct tl.atomic_add into one epoch accumulator (no per-batch losses.sum()).
   - Uniform scalar branch skips unmasked slots entirely when store_probs=False
     (using structured `if` instead of dynamic early return).
   - Optional fast base-2 exponential (--fast-exp) using tl.math.exp2.
   - Pre-allocated GPU buffers across batches, optional CUDA Graph capture/replay
     via the CUDA Driver API (--cuda-graph, multi-batch chunking via --graph-steps)
     for both inference and training, and PyCUDA event micro-benchmarking (--do-bench).
4. Built-in numerical verification (--verify) for forward, backward gradients, and SGD updates.

Setup (Linux / Google Colab / Windows):
    pip install numpy pycuda triton   # or triton-windows on Windows

Quick test without downloading data.pk / partially_trained.pk:
    python triton/glove_nn_triton.py --synthetic --verify --do-bench
    python triton/glove_nn_triton.py --synthetic --verify --cuda-graph --tf32 --fast-exp --no-store-probs
    python triton/glove_nn_triton.py --train --synthetic --verify --cuda-graph --no-store-probs
"""

import argparse
import atexit
import contextlib
import ctypes
import glob
import inspect
import os
import pickle
import site
import sys
import time

import numpy as np
import pycuda.driver as cuda
import pycuda.gpuarray as gpuarray
from pycuda.tools import DeviceMemoryPool
import triton
import triton.language as tl

TRAIN_CONFIG = {
    "batch_size": 100,
    "w_init": 0.01,
    "hidden_dim": 128,
    "embedding_dim": 16,
    "learning_rate": 0.1,
    "momentum": 0.9,
    "epochs": 10,
}

def lr_scheduler(base_lr: float, epoch: int, drop: float = 0.5, epoch_drop: int = 5) -> float:
    return base_lr * (drop ** (epoch // epoch_drop))

SYNTHETIC_CONFIG = {
    "num_samples": 375_000,
    "vocab_size": 251,
    "context_length": 4,
    "batch_size": TRAIN_CONFIG["batch_size"],
    "hidden_dim": TRAIN_CONFIG["hidden_dim"],
    "embedding_dim": TRAIN_CONFIG["embedding_dim"],
}

SINGLE_PASS_MAX_V = 4096

_NP_TO_TRITON_DTYPE = {
    np.dtype(np.float32): tl.float32,
    np.dtype(np.int32): tl.int32,
    np.dtype(np.int64): tl.int64,
    np.dtype(np.bool_): tl.int1,
}

_CUDA_CTX = None
_CUDA_CTX_IS_PRIMARY = False
_DEV_POOL: DeviceMemoryPool | None = None
_CUBLAS_HANDLE = None
_CUBLAS_TF32_STATE: bool | None = None
_CURRENT_STREAM: cuda.Stream | None = None
_BENCH_CACHE_BUF: gpuarray.GPUArray | None = None
_CLEANUP_REGISTERED = False


def _sync_current_stream() -> None:
    if _CURRENT_STREAM is not None:
        _CURRENT_STREAM.synchronize()
    else:
        cuda.Context.synchronize()


@contextlib.contextmanager
def cuda_stream_scope(stream: cuda.Stream | None):
    """Routes Triton kernel launches, PyCUDA events, and cuBLAS calls to `stream`."""
    global _CURRENT_STREAM
    _, cublas_handle = ensure_cuda()
    cublas_api = _get_cublas_api()
    prev_stream = _CURRENT_STREAM
    prev_handle = 0 if prev_stream is None else prev_stream.handle
    target_handle = 0 if stream is None else stream.handle

    driver_active = triton.runtime.driver.active
    orig_get_stream = driver_active.get_current_stream
    _CURRENT_STREAM = stream
    driver_active.get_current_stream = lambda _device=0, h=target_handle: h
    cublas_api.set_stream(cublas_handle, target_handle)
    try:
        yield
    finally:
        cublas_api.set_stream(cublas_handle, prev_handle)
        driver_active.get_current_stream = orig_get_stream
        _CURRENT_STREAM = prev_stream


def _load_cublas_lib() -> ctypes.CDLL:
    """Loads cuBLAS shared library across Colab/Linux/Windows without scikit-cuda."""
    search_dirs: list[str] = []
    for root in filter(None, (os.environ.get("CUDA_PATH"), os.environ.get("CUDA_HOME"))):
        search_dirs.extend([os.path.join(root, "bin"), os.path.join(root, "lib64"), os.path.join(root, "lib")])
    site_dirs: list[str] = []
    if hasattr(site, "getsitepackages"):
        site_dirs.extend(site.getsitepackages())
    if hasattr(site, "getusersitepackages"):
        site_dirs.append(site.getusersitepackages())
    for sdir in site_dirs:
        sub = "bin" if sys.platform == "win32" else "lib"
        search_dirs.append(os.path.join(sdir, "nvidia", "cublas", sub))

    if sys.platform == "win32":
        names = ("cublas64_12.dll", "cublas64_11.dll", "cublas64_10.dll")
        for name in names:
            try:
                return ctypes.CDLL(name)
            except OSError:
                pass
        for folder in search_dirs:
            if not os.path.isdir(folder):
                continue
            for name in names:
                path = os.path.join(folder, name)
                if os.path.exists(path):
                    if hasattr(os, "add_dll_directory"):
                        os.add_dll_directory(folder)
                    return ctypes.CDLL(path)
    else:
        names = (
            "libcublas.so.12",
            "libcublas.so.11",
            "libcublas.so",
            "/usr/local/cuda/lib64/libcublas.so",
        )
        for name in names:
            try:
                return ctypes.CDLL(name)
            except OSError:
                pass
        for folder in search_dirs:
            if not os.path.isdir(folder):
                continue
            for lt in sorted(glob.glob(os.path.join(folder, "libcublasLt.so*"))):
                try:
                    ctypes.CDLL(lt, mode=ctypes.RTLD_GLOBAL)
                except OSError:
                    pass
            for candidate in sorted(glob.glob(os.path.join(folder, "libcublas.so*"))):
                try:
                    return ctypes.CDLL(candidate)
                except OSError:
                    pass

    try:
        from skcuda import cublas as _sk_cublas
        return _sk_cublas._libcublas
    except Exception as exc:
        raise RuntimeError(
            "Could not load cuBLAS (libcublas.so / cublas64_*.dll). "
            "Ensure CUDA Toolkit or nvidia-cublas is installed."
        ) from exc


class _CublasAPI:
    """Minimal ctypes wrapper over cuBLAS C APIs (replaces scikit-cuda)."""

    def __init__(self):
        lib = _load_cublas_lib()
        self._lib = lib

        self._create = getattr(lib, "cublasCreate_v2", None) or lib.cublasCreate
        self._create.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
        self._create.restype = ctypes.c_int

        self._destroy = getattr(lib, "cublasDestroy_v2", None) or lib.cublasDestroy
        self._destroy.argtypes = [ctypes.c_void_p]
        self._destroy.restype = ctypes.c_int

        self._set_stream = getattr(lib, "cublasSetStream_v2", None) or lib.cublasSetStream
        self._set_stream.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        self._set_stream.restype = ctypes.c_int

        self._sgemm = getattr(lib, "cublasSgemm_v2", None) or lib.cublasSgemm
        self._sgemm.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_void_p,
            ctypes.c_int,
        ]
        self._sgemm.restype = ctypes.c_int

        self._set_math_mode = getattr(lib, "cublasSetMathMode", None)
        if self._set_math_mode is not None:
            self._set_math_mode.argtypes = [ctypes.c_void_p, ctypes.c_int]
            self._set_math_mode.restype = ctypes.c_int

        self._get_status_name = getattr(lib, "cublasGetStatusName", None)
        if self._get_status_name is not None:
            self._get_status_name.argtypes = [ctypes.c_int]
            self._get_status_name.restype = ctypes.c_char_p

        self._alpha = ctypes.c_float(1.0)
        self._beta = ctypes.c_float(0.0)
        self._alpha_ptr = ctypes.byref(self._alpha)
        self._beta_ptr = ctypes.byref(self._beta)

    def check(self, status: int, op: str) -> None:
        if status == 0:
            return
        detail = f"code {status}"
        if self._get_status_name is not None:
            raw = self._get_status_name(status)
            if raw:
                detail = f"{raw.decode('ascii', errors='replace')} ({status})"
        raise RuntimeError(f"{op} failed: {detail}")

    def create(self) -> ctypes.c_void_p:
        handle = ctypes.c_void_p()
        self.check(self._create(ctypes.byref(handle)), "cublasCreate")
        return handle

    def destroy(self, handle: ctypes.c_void_p) -> None:
        self._destroy(handle)

    def set_stream(self, handle: ctypes.c_void_p, stream_handle: int) -> None:
        self.check(self._set_stream(handle, ctypes.c_void_p(stream_handle)), "cublasSetStream")

    def set_math_mode(self, handle: ctypes.c_void_p, mode: int) -> None:
        if self._set_math_mode is None:
            return
        self.check(self._set_math_mode(handle, mode), "cublasSetMathMode")

    def gemm(
        self,
        handle: ctypes.c_void_p,
        transa_cm: int,
        transb_cm: int,
        m: int,
        n: int,
        k: int,
        a_ptr: int,
        lda: int,
        b_ptr: int,
        ldb: int,
        c_ptr: int,
        ldc: int,
    ) -> None:
        status = self._sgemm(
            handle,
            transa_cm,
            transb_cm,
            m,
            n,
            k,
            self._alpha_ptr,
            a_ptr,
            lda,
            b_ptr,
            ldb,
            self._beta_ptr,
            c_ptr,
            ldc,
        )
        self.check(status, "cublasSgemm")


_CUBLAS_API: _CublasAPI | None = None


def _get_cublas_api() -> _CublasAPI:
    global _CUBLAS_API
    if _CUBLAS_API is None:
        _CUBLAS_API = _CublasAPI()
    return _CUBLAS_API


class _CudaGraphAPI:
    """Minimal ctypes wrapper over CUDA Driver graph capture/launch APIs."""

    def __init__(self):
        if sys.platform == "win32":
            lib = ctypes.CDLL("nvcuda.dll")
        else:
            try:
                lib = ctypes.CDLL("libcuda.so.1")
            except OSError:
                lib = ctypes.CDLL("libcuda.so")
        self._lib = lib

        self._get_err_name = getattr(lib, "cuGetErrorName", None)
        if self._get_err_name is not None:
            self._get_err_name.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_char_p)]
            self._get_err_name.restype = ctypes.c_int

        if hasattr(lib, "cuStreamBeginCapture_v2"):
            self._begin_capture = lib.cuStreamBeginCapture_v2
            self._begin_capture.argtypes = [ctypes.c_void_p, ctypes.c_uint]
            self._begin_capture.restype = ctypes.c_int
            self._begin_takes_mode = True
        else:
            self._begin_capture = lib.cuStreamBeginCapture
            self._begin_capture.argtypes = [ctypes.c_void_p]
            self._begin_capture.restype = ctypes.c_int
            self._begin_takes_mode = False

        self._end_capture = lib.cuStreamEndCapture
        self._end_capture.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
        self._end_capture.restype = ctypes.c_int

        if hasattr(lib, "cuGraphInstantiateWithFlags"):
            self._instantiate = lib.cuGraphInstantiateWithFlags
            self._instantiate.argtypes = [
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.c_void_p,
                ctypes.c_ulonglong,
            ]
            self._instantiate.restype = ctypes.c_int
            self._instantiate_mode = "flags"
        else:
            fn = getattr(lib, "cuGraphInstantiate_v2", None) or lib.cuGraphInstantiate
            self._instantiate = fn
            self._instantiate.argtypes = [
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_size_t,
            ]
            self._instantiate.restype = ctypes.c_int
            self._instantiate_mode = "legacy"

        self.launch = lib.cuGraphLaunch
        self.launch.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        self.launch.restype = ctypes.c_int

        self._exec_destroy = lib.cuGraphExecDestroy
        self._exec_destroy.argtypes = [ctypes.c_void_p]
        self._exec_destroy.restype = ctypes.c_int

        self._graph_destroy = lib.cuGraphDestroy
        self._graph_destroy.argtypes = [ctypes.c_void_p]
        self._graph_destroy.restype = ctypes.c_int

    def check(self, status: int, op: str) -> None:
        if status == 0:
            return
        name = f"code {status}"
        if self._get_err_name is not None:
            c_name = ctypes.c_char_p()
            if self._get_err_name(status, ctypes.byref(c_name)) == 0 and c_name.value:
                name = f"{c_name.value.decode('ascii', errors='replace')} ({status})"
        raise RuntimeError(f"{op} failed: {name}")

    def begin_capture(self, stream_handle: int, mode: int = 0) -> None:
        if self._begin_takes_mode:
            status = self._begin_capture(stream_handle, mode)
        else:
            status = self._begin_capture(stream_handle)
        self.check(status, "cuStreamBeginCapture")

    def end_capture(self, stream_handle: int) -> ctypes.c_void_p:
        graph = ctypes.c_void_p()
        self.check(self._end_capture(stream_handle, ctypes.byref(graph)), "cuStreamEndCapture")
        return graph

    def instantiate(self, graph: ctypes.c_void_p) -> ctypes.c_void_p:
        graph_exec = ctypes.c_void_p()
        if self._instantiate_mode == "flags":
            status = self._instantiate(ctypes.byref(graph_exec), graph, 0)
        else:
            status = self._instantiate(ctypes.byref(graph_exec), graph, None, None, 0)
        self.check(status, "cuGraphInstantiate")
        return graph_exec

    def destroy_graph(self, graph: ctypes.c_void_p | None) -> None:
        if graph and graph.value:
            self._graph_destroy(graph)

    def destroy_exec(self, graph_exec: ctypes.c_void_p | None) -> None:
        if graph_exec and graph_exec.value:
            self._exec_destroy(graph_exec)


_CUDA_GRAPH_API: _CudaGraphAPI | None = None


def _get_cuda_graph_api() -> _CudaGraphAPI:
    global _CUDA_GRAPH_API
    if _CUDA_GRAPH_API is None:
        _CUDA_GRAPH_API = _CudaGraphAPI()
    return _CUDA_GRAPH_API


def ensure_cuda() -> tuple[DeviceMemoryPool, ctypes.c_void_p]:
    """Lazily initializes a primary CUDA context, PyCUDA pool, and cuBLAS handle."""
    global _CUDA_CTX, _CUDA_CTX_IS_PRIMARY, _DEV_POOL, _CUBLAS_HANDLE, _CLEANUP_REGISTERED
    if _DEV_POOL is not None and _CUBLAS_HANDLE is not None:
        return _DEV_POOL, _CUBLAS_HANDLE

    cuda.init()
    dev = cuda.Device(0)
    if hasattr(dev, "retain_primary_context"):
        _CUDA_CTX = dev.retain_primary_context()
        _CUDA_CTX.push()
        _CUDA_CTX_IS_PRIMARY = True
    else:
        _CUDA_CTX = dev.make_context()
        _CUDA_CTX_IS_PRIMARY = False

    _DEV_POOL = DeviceMemoryPool()
    _CUBLAS_HANDLE = _get_cublas_api().create()

    if not _AUTOTUNE_DO_BENCH_KW:
        # Older Triton lacks `do_bench=` on @triton.autotune and falls back to
        # driver.active.get_benchmarker(), which imports torch by default.
        try:
            triton.runtime.driver.active.get_benchmarker = lambda: pycuda_do_bench
        except Exception:
            pass

    if not _CLEANUP_REGISTERED:
        atexit.register(cleanup_cuda)
        _CLEANUP_REGISTERED = True

    return _DEV_POOL, _CUBLAS_HANDLE


def cleanup_cuda() -> None:
    """Releases cached buffers, cuBLAS handle, memory pool, and CUDA context."""
    global _CUDA_CTX, _CUDA_CTX_IS_PRIMARY, _DEV_POOL, _CUBLAS_HANDLE, _CUBLAS_TF32_STATE, _BENCH_CACHE_BUF
    _BENCH_CACHE_BUF = None
    _CUBLAS_TF32_STATE = None
    if _CUBLAS_HANDLE is not None:
        try:
            _get_cublas_api().destroy(_CUBLAS_HANDLE)
        except Exception:
            pass
        _CUBLAS_HANDLE = None
    if _DEV_POOL is not None:
        try:
            _DEV_POOL.stop_holding()
        except Exception:
            pass
        _DEV_POOL = None
    if _CUDA_CTX is not None:
        try:
            _CUDA_CTX.pop()
            if not _CUDA_CTX_IS_PRIMARY:
                _CUDA_CTX.detach()
        except Exception:
            pass
        _CUDA_CTX = None
        _CUDA_CTX_IS_PRIMARY = False


class DeviceArray:
    """Thin Triton-compatible wrapper over a PyCUDA GPUArray.

    Exposes `.data_ptr()`, `.dtype` (as a Triton `tl.dtype`), `.stride()`,
    `.zero_()`, and `.clone()` so Triton's JIT launcher and Autotuner operate
    directly on PyCUDA allocations without PyTorch.
    """

    def __init__(self, array: gpuarray.GPUArray):
        if array.dtype not in _NP_TO_TRITON_DTYPE:
            raise TypeError(f"Unsupported dtype for Triton wrapper: {array.dtype}")
        self.gpu = array
        self.np_dtype = array.dtype
        self.dtype = _NP_TO_TRITON_DTYPE[array.dtype]

    @property
    def shape(self) -> tuple[int, ...]:
        return self.gpu.shape

    @property
    def size(self) -> int:
        return self.gpu.size

    def data_ptr(self) -> int:
        return int(self.gpu.ptr)

    def stride(self, dim: int | None = None):
        itemsize = self.np_dtype.itemsize
        strides = tuple(s // itemsize for s in self.gpu.strides)
        return strides if dim is None else strides[dim]

    def view(self, *shape: int) -> "DeviceArray":
        return DeviceArray(self.gpu.reshape(shape))

    def zero_(self) -> "DeviceArray":
        if self.gpu.size == 0:
            return self
        if self.np_dtype.itemsize == 4 and self.gpu.flags.c_contiguous:
            cuda.memset_d32_async(self.gpu.ptr, 0, self.gpu.size, stream=_CURRENT_STREAM)
        else:
            self.gpu.fill(self.np_dtype.type(0))
        return self

    def clone(self) -> "DeviceArray":
        return DeviceArray(self.gpu.copy())

    def get(self) -> np.ndarray:
        return self.gpu.get()

    def item(self) -> float | int:
        return self.gpu.get().item()


def _as_device_array(x: "DeviceArray | gpuarray.GPUArray") -> DeviceArray:
    if isinstance(x, DeviceArray):
        return x
    if isinstance(x, gpuarray.GPUArray):
        return DeviceArray(x)
    raise TypeError(f"Expected DeviceArray or pycuda.gpuarray.GPUArray, got {type(x).__name__}")


def empty_device(shape: tuple[int, ...], dtype) -> DeviceArray:
    pool, _ = ensure_cuda()
    return DeviceArray(gpuarray.empty(shape, dtype=np.dtype(dtype), allocator=pool.allocate))


def zeros_device(shape: tuple[int, ...], dtype) -> DeviceArray:
    arr = empty_device(shape, dtype)
    arr.zero_()
    return arr


def to_device(host_array: np.ndarray, dtype=None) -> DeviceArray:
    pool, _ = ensure_cuda()
    target_dtype = host_array.dtype if dtype is None else np.dtype(dtype)
    contiguous = np.ascontiguousarray(host_array, dtype=target_dtype)
    return DeviceArray(gpuarray.to_gpu(contiguous, allocator=pool.allocate))


def pycuda_do_bench(
    fn,
    warmup: float = 25,
    rep: float = 100,
    quantiles: tuple[float, ...] | list[float] | None = None,
    return_mode: str = "mean",
):
    """CUDA-event micro-benchmarker using PyCUDA (drop-in for triton.testing.do_bench)."""
    global _BENCH_CACHE_BUF
    pool, _ = ensure_cuda()
    if _BENCH_CACHE_BUF is None:
        _BENCH_CACHE_BUF = gpuarray.empty(
            (8 * 1024 * 1024,), dtype=np.int32, allocator=pool.allocate
        )

    fn()
    _sync_current_stream()

    start_est = cuda.Event()
    end_est = cuda.Event()
    start_est.record(_CURRENT_STREAM)
    fn()
    end_est.record(_CURRENT_STREAM)
    end_est.synchronize()
    estimate_ms = max(start_est.time_till(end_est), 1e-3)

    n_warmup = min(max(1, int(warmup / estimate_ms)), 10_000)
    n_repeat = min(max(1, int(rep / estimate_ms)), 10_000)

    start_events = [cuda.Event() for _ in range(n_repeat)]
    end_events = [cuda.Event() for _ in range(n_repeat)]

    for _ in range(n_warmup):
        cuda.memset_d32_async(_BENCH_CACHE_BUF.ptr, 0, _BENCH_CACHE_BUF.size, stream=_CURRENT_STREAM)
        fn()

    for i in range(n_repeat):
        cuda.memset_d32_async(_BENCH_CACHE_BUF.ptr, 0, _BENCH_CACHE_BUF.size, stream=_CURRENT_STREAM)
        start_events[i].record(_CURRENT_STREAM)
        fn()
        end_events[i].record(_CURRENT_STREAM)

    _sync_current_stream()
    times = np.array(
        [s.time_till(e) for s, e in zip(start_events, end_events)],
        dtype=np.float64,
    )

    if quantiles is not None:
        ret = np.quantile(times, quantiles).tolist()
        return ret[0] if len(ret) == 1 else ret

    reducers = {
        "min": np.min,
        "max": np.max,
        "mean": np.mean,
        "median": np.median,
    }
    if return_mode not in reducers:
        raise ValueError(f"Unsupported return_mode: {return_mode}")
    return float(reducers[return_mode](times))


_AUTOTUNE_DO_BENCH_KW = (
    {"do_bench": pycuda_do_bench}
    if "do_bench" in inspect.signature(triton.autotune).parameters
    else {}
)


def _set_cublas_tf32(handle: ctypes.c_void_p, enable: bool) -> None:
    """Enables or disables TF32 math mode in cuBLAS when supported."""
    global _CUBLAS_TF32_STATE
    if _CUBLAS_TF32_STATE is enable:
        return
    _CUBLAS_TF32_STATE = enable

    mode = 7 if enable else 0  # CUBLAS_TF32_TENSOR_OP_MATH : CUBLAS_DEFAULT_MATH
    try:
        _get_cublas_api().set_math_mode(handle, mode)
    except Exception:
        pass


def cublas_matmul(
    a: DeviceArray,
    b: DeviceArray,
    out: DeviceArray,
    trans_a: bool = False,
    trans_b: bool = False,
    use_tf32: bool = False,
) -> None:
    """Computes out = op(a) @ op(b) for contiguous float32 2D arrays via cuBLAS."""
    _, handle = ensure_cuda()
    _set_cublas_tf32(handle, use_tf32)
    rows_a, cols_a = a.shape
    rows_b, cols_b = b.shape
    m, k_a = (cols_a, rows_a) if trans_a else (rows_a, cols_a)
    k_b, n = (cols_b, rows_b) if trans_b else (rows_b, cols_b)
    assert k_a == k_b and out.shape == (m, n), (
        f"Shape mismatch: op({a.shape}, T={trans_a}) @ op({b.shape}, T={trans_b}) -> {out.shape}"
    )
    # Row-major C(m, n) = op(A) @ op(B) equals column-major C^T(n, m) = op(B)^T @ op(A)^T.
    _get_cublas_api().gemm(
        handle,
        1 if trans_b else 0,
        1 if trans_a else 0,
        n,
        m,
        k_a,
        int(b.gpu.ptr),
        cols_b,
        int(a.gpu.ptr),
        cols_a,
        int(out.gpu.ptr),
        n,
    )


@triton.jit
def _exp_shifted(x, shift, FAST_EXP: tl.constexpr):
    diff = x - shift
    if FAST_EXP:
        out = tl.math.exp2(diff * 1.4426950408889634)
    else:
        out = tl.exp(diff)
    return out


@triton.jit
def _accumulate_target_ce(
    logits_row,
    bias_row,
    loss_acc_ptr,
    target_id,
    row_max,
    denom,
    stride_lv,
    stride_bv,
    EPS: tl.constexpr,
    FAST_EXP: tl.constexpr,
):
    """Loads the single target logit/bias from L1 and atomically accumulates CE."""
    t_logit = tl.load(logits_row + target_id * stride_lv)
    t_bias = tl.load(bias_row + target_id * stride_bv)
    t_prob = _exp_shifted(t_logit + t_bias, row_max, FAST_EXP) / denom
    ce = -tl.log(t_prob + EPS)
    tl.atomic_add(loss_acc_ptr, ce)


@triton.jit
def _mask_batch_impl(
    data_ptr,  # (M, N) int32
    input_masked_ptr,  # (B, N) int32
    target_masked_ptr,  # (B, N) int32
    mask_idx_ptr,  # (B,) int32 (used when SAVE_MASK_IDX=True)
    row_offset,
    seed,
    B,
    stride_db,
    stride_dn,
    stride_ib,
    stride_in,
    stride_tb,
    stride_tn,
    N: tl.constexpr,
    BLOCK_B: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SAVE_MASK_IDX: tl.constexpr,
):
    pid_b = tl.program_id(0)
    offs_b = pid_b * BLOCK_B + tl.arange(0, BLOCK_B)
    offs_n = tl.arange(0, BLOCK_N)
    mask_b = offs_b < B
    mask = mask_b[:, None] & (offs_n[None, :] < N)

    row_ids = row_offset + offs_b
    vals = tl.load(
        data_ptr + row_ids[:, None].to(tl.int64) * stride_db + offs_n[None, :] * stride_dn,
        mask=mask,
        other=0,
    )
    mask_idx = (tl.randint(seed, row_ids) & 0x7FFFFFFF) % N
    if SAVE_MASK_IDX:
        tl.store(mask_idx_ptr + offs_b, mask_idx, mask=mask_b)
    is_target = offs_n[None, :] == mask_idx[:, None]

    tl.store(
        input_masked_ptr + offs_b[:, None] * stride_ib + offs_n[None, :] * stride_in,
        tl.where(is_target, 0, vals),
        mask=mask,
    )
    tl.store(
        target_masked_ptr + offs_b[:, None] * stride_tb + offs_n[None, :] * stride_tn,
        tl.where(is_target, vals, 0),
        mask=mask,
    )


@triton.jit
def mask_batch_kernel(
    data_ptr,  # (M, N) int32
    input_masked_ptr,  # (B, N) int32
    target_masked_ptr,  # (B, N) int32
    mask_idx_ptr,  # (B,) int32
    row_offset,
    seed,
    B,
    stride_db,
    stride_dn,
    stride_ib,
    stride_in,
    stride_tb,
    stride_tn,
    N: tl.constexpr,
    BLOCK_B: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SAVE_MASK_IDX: tl.constexpr,
):
    """Samples one masked slot per row and splits a batch on GPU."""
    _mask_batch_impl(
        data_ptr,
        input_masked_ptr,
        target_masked_ptr,
        mask_idx_ptr,
        row_offset,
        seed,
        B,
        stride_db,
        stride_dn,
        stride_ib,
        stride_in,
        stride_tb,
        stride_tn,
        N=N,
        BLOCK_B=BLOCK_B,
        BLOCK_N=BLOCK_N,
        SAVE_MASK_IDX=SAVE_MASK_IDX,
    )


@triton.jit
def mask_batch_graph_kernel(
    data_ptr,  # (M, N) int32
    state_ptr,  # (2,) int32: [row_offset, seed]
    input_masked_ptr,  # (B, N) int32
    target_masked_ptr,  # (B, N) int32
    mask_idx_ptr,  # (B,) int32
    B,
    stride_db,
    stride_dn,
    stride_ib,
    stride_in,
    stride_tb,
    stride_tn,
    N: tl.constexpr,
    BLOCK_B: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SAVE_MASK_IDX: tl.constexpr,
):
    """CUDA-Graph-friendly masking kernel reading [row_offset, seed] from GPU memory."""
    row_offset = tl.load(state_ptr)
    seed = tl.load(state_ptr + 1)
    _mask_batch_impl(
        data_ptr,
        input_masked_ptr,
        target_masked_ptr,
        mask_idx_ptr,
        row_offset,
        seed,
        B,
        stride_db,
        stride_dn,
        stride_ib,
        stride_in,
        stride_tb,
        stride_tn,
        N=N,
        BLOCK_B=BLOCK_B,
        BLOCK_N=BLOCK_N,
        SAVE_MASK_IDX=SAVE_MASK_IDX,
    )


@triton.jit
def advance_batch_state_kernel(state_ptr, step):
    """Advances row_offset in state_ptr[0] by step between captured batch steps."""
    row_offset = tl.load(state_ptr)
    tl.store(state_ptr, row_offset + step)


# Decorator order matters: triton.autotune (outer) injects BLOCK_M/BLOCK_N before
# triton.heuristics (inner) computes EVEN_M/EVEN_N. Keep heuristic outputs out of `key`.
@triton.autotune(
    configs=[
        triton.Config({"BLOCK_M": 16, "BLOCK_N": 32}, num_warps=2, num_stages=2),
        triton.Config({"BLOCK_M": 16, "BLOCK_N": 64}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_M": 32, "BLOCK_N": 32}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_M": 32, "BLOCK_N": 64}, num_warps=4, num_stages=3),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 64}, num_warps=4, num_stages=3),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 128}, num_warps=8, num_stages=3),
    ],
    key=["B", "H", "N", "D", "USE_TF32", "SAVE_EMB"],
    **_AUTOTUNE_DO_BENCH_KW,
)
@triton.heuristics(
    {
        "EVEN_M": lambda args: args["B"] % args["BLOCK_M"] == 0,
        "EVEN_N": lambda args: args["H"] % args["BLOCK_N"] == 0,
        "EVEN_D": lambda args: args["D"] % args["BLOCK_D"] == 0,
    }
)
@triton.jit
def fused_embed_linear_sigmoid_kernel(
    ids_ptr,  # (B, N) int32
    emb_ptr,  # (V, D) float32
    w1_ptr,  # (H, N * D) float32
    b1_ptr,  # (H,) float32
    out_ptr,  # (B, H) float32
    out_emb_ptr,  # (B, N * D) float32 (used when SAVE_EMB=True)
    B,
    H,
    stride_ib,
    stride_in,
    stride_ev,
    stride_ed,
    stride_w1h,
    stride_w1k,
    stride_ob,
    stride_oh,
    stride_oeb,
    stride_oek,
    N: tl.constexpr,
    D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    USE_TF32: tl.constexpr,
    SAVE_EMB: tl.constexpr,
    EVEN_M: tl.constexpr,
    EVEN_N: tl.constexpr,
    EVEN_D: tl.constexpr,
):
    """Fuses embedding gather + Linear(N*D -> H) + bias + sigmoid."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < B
    mask_n = offs_n < H

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for c in tl.static_range(0, N):
        if EVEN_M:
            word_ids = tl.load(ids_ptr + offs_m * stride_ib + c * stride_in)
        else:
            word_ids = tl.load(
                ids_ptr + offs_m * stride_ib + c * stride_in,
                mask=mask_m,
                other=0,
            )

        for d_start in tl.static_range(0, D, BLOCK_D):
            offs_d = d_start + tl.arange(0, BLOCK_D)
            mask_d = offs_d < D

            emb_ptrs = (
                emb_ptr
                + word_ids[:, None] * stride_ev
                + offs_d[None, :] * stride_ed
            )
            if EVEN_M and EVEN_D:
                emb_tile = tl.load(emb_ptrs)
            elif EVEN_M:
                emb_tile = tl.load(emb_ptrs, mask=mask_d[None, :], other=0.0)
            elif EVEN_D:
                emb_tile = tl.load(emb_ptrs, mask=mask_m[:, None], other=0.0)
            else:
                emb_tile = tl.load(
                    emb_ptrs, mask=mask_m[:, None] & mask_d[None, :], other=0.0
                )

            k_offs = c * D + offs_d
            if SAVE_EMB and pid_n == 0:
                out_emb_ptrs = (
                    out_emb_ptr
                    + offs_m[:, None] * stride_oeb
                    + k_offs[None, :] * stride_oek
                )
                if EVEN_M and EVEN_D:
                    tl.store(out_emb_ptrs, emb_tile)
                elif EVEN_M:
                    tl.store(out_emb_ptrs, emb_tile, mask=mask_d[None, :])
                elif EVEN_D:
                    tl.store(out_emb_ptrs, emb_tile, mask=mask_m[:, None])
                else:
                    tl.store(
                        out_emb_ptrs, emb_tile, mask=mask_m[:, None] & mask_d[None, :]
                    )
            # Load (BLOCK_N, BLOCK_D) coalesced along K, then transpose for dot.
            w1_ptrs = (
                w1_ptr
                + offs_n[:, None] * stride_w1h
                + k_offs[None, :] * stride_w1k
            )
            if EVEN_N and EVEN_D:
                w1_t = tl.load(w1_ptrs)
            elif EVEN_N:
                w1_t = tl.load(w1_ptrs, mask=mask_d[None, :], other=0.0)
            elif EVEN_D:
                w1_t = tl.load(w1_ptrs, mask=mask_n[:, None], other=0.0)
            else:
                w1_t = tl.load(
                    w1_ptrs, mask=mask_n[:, None] & mask_d[None, :], other=0.0
                )

            if USE_TF32:
                acc = tl.dot(emb_tile, tl.trans(w1_t), acc=acc, input_precision="tf32")
            else:
                acc = tl.dot(emb_tile, tl.trans(w1_t), acc=acc, input_precision="ieee")

    if EVEN_N:
        bias = tl.load(b1_ptr + offs_n)
    else:
        bias = tl.load(b1_ptr + offs_n, mask=mask_n, other=0.0)
    out = tl.sigmoid(acc + bias[None, :])

    out_ptrs = out_ptr + offs_m[:, None] * stride_ob + offs_n[None, :] * stride_oh
    if EVEN_M and EVEN_N:
        tl.store(out_ptrs, out)
    elif EVEN_M:
        tl.store(out_ptrs, out, mask=mask_n[None, :])
    elif EVEN_N:
        tl.store(out_ptrs, out, mask=mask_m[:, None])
    else:
        tl.store(out_ptrs, out, mask=mask_m[:, None] & mask_n[None, :])


@triton.jit
def _zero_d_logits_row(
    d_logits_ptr,
    b,
    n,
    V,
    stride_dlb,
    stride_dln,
    stride_dlv,
    BLOCK_V: tl.constexpr,
    EVEN_V: tl.constexpr,
):
    d_row = d_logits_ptr + b * stride_dlb + n * stride_dln
    zeros_v = tl.zeros((BLOCK_V,), dtype=tl.float32)
    for start in range(0, V, BLOCK_V):
        offs_v = start + tl.arange(0, BLOCK_V)
        if EVEN_V:
            tl.store(d_row + offs_v * stride_dlv, zeros_v)
        else:
            tl.store(d_row + offs_v * stride_dlv, zeros_v, mask=offs_v < V)


@triton.jit
def _single_pass_softmax_ce_row(
    logits_ptr,
    bias_ptr,
    probs_ptr,
    d_logits_ptr,
    loss_acc_ptr,
    inv_batch_size,
    b,
    n,
    target_id,
    is_valid_target,
    is_masked_slot,
    V,
    stride_lb,
    stride_ln,
    stride_lv,
    stride_bn,
    stride_bv,
    stride_pb,
    stride_pn,
    stride_pv,
    stride_dlb,
    stride_dln,
    stride_dlv,
    EPS: tl.constexpr,
    BLOCK_V: tl.constexpr,
    STORE_PROBS: tl.constexpr,
    STORE_DLOGITS: tl.constexpr,
    FAST_EXP: tl.constexpr,
    EVEN_V: tl.constexpr,
):
    offs_v = tl.arange(0, BLOCK_V)
    mask_v = offs_v < V
    logits_row = logits_ptr + b * stride_lb + n * stride_ln
    bias_row = bias_ptr + n * stride_bn

    if EVEN_V:
        logits = tl.load(logits_row + offs_v * stride_lv)
        bias = tl.load(bias_row + offs_v * stride_bv)
        x = logits + bias
    else:
        logits = tl.load(logits_row + offs_v * stride_lv, mask=mask_v, other=-float("inf"))
        bias = tl.load(bias_row + offs_v * stride_bv, mask=mask_v, other=0.0)
        x = tl.where(mask_v, logits + bias, -float("inf"))

    row_max = tl.max(x, axis=0)
    numerator = _exp_shifted(x, row_max, FAST_EXP)
    denom = tl.sum(numerator, axis=0)

    if STORE_PROBS or STORE_DLOGITS:
        probs = numerator / denom
        if STORE_PROBS:
            probs_row = probs_ptr + b * stride_pb + n * stride_pn
            if EVEN_V:
                tl.store(probs_row + offs_v * stride_pv, probs)
            else:
                tl.store(probs_row + offs_v * stride_pv, probs, mask=mask_v)
        if STORE_DLOGITS:
            d_row = d_logits_ptr + b * stride_dlb + n * stride_dln
            if is_masked_slot:
                is_tgt = (offs_v == target_id) & (target_id > 0)
                d_logits = (probs - tl.where(is_tgt, 1.0, 0.0)) * inv_batch_size
            else:
                d_logits = tl.zeros((BLOCK_V,), dtype=tl.float32)
            if EVEN_V:
                tl.store(d_row + offs_v * stride_dlv, d_logits)
            else:
                tl.store(d_row + offs_v * stride_dlv, d_logits, mask=mask_v)

    if is_valid_target:
        _accumulate_target_ce(
            logits_row,
            bias_row,
            loss_acc_ptr,
            target_id,
            row_max,
            denom,
            stride_lv,
            stride_bv,
            EPS,
            FAST_EXP,
        )


@triton.jit
def _online_softmax_ce_row(
    logits_ptr,
    bias_ptr,
    probs_ptr,
    d_logits_ptr,
    loss_acc_ptr,
    inv_batch_size,
    b,
    n,
    target_id,
    is_valid_target,
    is_masked_slot,
    V,
    stride_lb,
    stride_ln,
    stride_lv,
    stride_bn,
    stride_bv,
    stride_pb,
    stride_pn,
    stride_pv,
    stride_dlb,
    stride_dln,
    stride_dlv,
    EPS: tl.constexpr,
    BLOCK_V: tl.constexpr,
    STORE_PROBS: tl.constexpr,
    STORE_DLOGITS: tl.constexpr,
    FAST_EXP: tl.constexpr,
    EVEN_V: tl.constexpr,
):
    logits_row = logits_ptr + b * stride_lb + n * stride_ln
    bias_row = bias_ptr + n * stride_bn

    row_max = -float("inf")
    denom = 0.0
    for start in range(0, V, BLOCK_V):
        offs_v = start + tl.arange(0, BLOCK_V)
        if EVEN_V:
            logits = tl.load(logits_row + offs_v * stride_lv)
            bias = tl.load(bias_row + offs_v * stride_bv)
            x = logits + bias
        else:
            mask_v = offs_v < V
            logits = tl.load(
                logits_row + offs_v * stride_lv, mask=mask_v, other=-float("inf")
            )
            bias = tl.load(bias_row + offs_v * stride_bv, mask=mask_v, other=0.0)
            x = tl.where(mask_v, logits + bias, -float("inf"))

        tile_max = tl.max(x, axis=0)
        new_max = tl.maximum(row_max, tile_max)
        alpha = _exp_shifted(row_max, new_max, FAST_EXP)
        p = _exp_shifted(x, new_max, FAST_EXP)
        denom = denom * alpha + tl.sum(p, axis=0)
        row_max = new_max

    if STORE_PROBS or STORE_DLOGITS:
        probs_row = probs_ptr + b * stride_pb + n * stride_pn
        d_row = d_logits_ptr + b * stride_dlb + n * stride_dln
        for start in range(0, V, BLOCK_V):
            offs_v = start + tl.arange(0, BLOCK_V)
            if EVEN_V:
                logits = tl.load(logits_row + offs_v * stride_lv)
                bias = tl.load(bias_row + offs_v * stride_bv)
                probs = _exp_shifted(logits + bias, row_max, FAST_EXP) / denom
                if STORE_PROBS:
                    tl.store(probs_row + offs_v * stride_pv, probs)
                if STORE_DLOGITS:
                    if is_masked_slot:
                        is_tgt = (offs_v == target_id) & (target_id > 0)
                        d_logits = (probs - tl.where(is_tgt, 1.0, 0.0)) * inv_batch_size
                    else:
                        d_logits = tl.zeros((BLOCK_V,), dtype=tl.float32)
                    tl.store(d_row + offs_v * stride_dlv, d_logits)
            else:
                mask_v = offs_v < V
                logits = tl.load(
                    logits_row + offs_v * stride_lv, mask=mask_v, other=-float("inf")
                )
                bias = tl.load(bias_row + offs_v * stride_bv, mask=mask_v, other=0.0)
                probs = _exp_shifted(logits + bias, row_max, FAST_EXP) / denom
                if STORE_PROBS:
                    tl.store(probs_row + offs_v * stride_pv, probs, mask=mask_v)
                if STORE_DLOGITS:
                    if is_masked_slot:
                        is_tgt = (offs_v == target_id) & (target_id > 0)
                        d_logits = (probs - tl.where(is_tgt, 1.0, 0.0)) * inv_batch_size
                    else:
                        d_logits = tl.zeros((BLOCK_V,), dtype=tl.float32)
                    tl.store(d_row + offs_v * stride_dlv, d_logits, mask=mask_v)

    if is_valid_target:
        _accumulate_target_ce(
            logits_row,
            bias_row,
            loss_acc_ptr,
            target_id,
            row_max,
            denom,
            stride_lv,
            stride_bv,
            EPS,
            FAST_EXP,
        )


@triton.autotune(
    configs=[
        triton.Config({}, num_warps=1, num_stages=2),
        triton.Config({}, num_warps=2, num_stages=2),
        triton.Config({}, num_warps=4, num_stages=2),
        triton.Config({}, num_warps=8, num_stages=2),
    ],
    key=["V", "STORE_PROBS", "STORE_DLOGITS", "FAST_EXP"],
    reset_to_zero=["loss_acc_ptr"],
    **_AUTOTUNE_DO_BENCH_KW,
)
@triton.heuristics(
    {
        "EVEN_V": lambda args: args["V"] == args["BLOCK_V"],
    }
)
@triton.jit
def fused_bias_softmax_ce_kernel(
    logits_ptr,  # (B, N, V) float32
    bias_ptr,  # (N, V) float32
    targets_ptr,  # (B, N) int32 (0 means unmasked / ignored)
    mask_idx_ptr,  # (B,) int32 (used when STORE_DLOGITS=True)
    probs_ptr,  # (B, N, V) float32 (used only when STORE_PROBS=True)
    d_logits_ptr,  # (B, N, V) float32 (used only when STORE_DLOGITS=True)
    loss_acc_ptr,  # 1-element scalar float32 accumulator
    inv_batch_size,
    V,
    stride_lb,
    stride_ln,
    stride_lv,
    stride_bn,
    stride_bv,
    stride_tb,
    stride_tn,
    stride_pb,
    stride_pn,
    stride_pv,
    stride_dlb,
    stride_dln,
    stride_dlv,
    EPS: tl.constexpr,
    BLOCK_V: tl.constexpr,
    STORE_PROBS: tl.constexpr,
    STORE_DLOGITS: tl.constexpr,
    FAST_EXP: tl.constexpr,
    EVEN_V: tl.constexpr,
):
    """Single-pass bias + per-context softmax + masked CE loss (+ optional d_logits) for V <= 4096."""
    b = tl.program_id(0)
    n = tl.program_id(1)

    target_id = tl.load(targets_ptr + b * stride_tb + n * stride_tn).to(tl.int32)
    is_valid_target = (target_id > 0) & (target_id < V)
    if STORE_DLOGITS:
        mask_slot = tl.load(mask_idx_ptr + b).to(tl.int32)
        is_masked_slot = n == mask_slot
    else:
        is_masked_slot = False

    if STORE_PROBS:
        _single_pass_softmax_ce_row(
            logits_ptr,
            bias_ptr,
            probs_ptr,
            d_logits_ptr,
            loss_acc_ptr,
            inv_batch_size,
            b,
            n,
            target_id,
            is_valid_target,
            is_masked_slot,
            V,
            stride_lb,
            stride_ln,
            stride_lv,
            stride_bn,
            stride_bv,
            stride_pb,
            stride_pn,
            stride_pv,
            stride_dlb,
            stride_dln,
            stride_dlv,
            EPS,
            BLOCK_V,
            STORE_PROBS,
            STORE_DLOGITS,
            FAST_EXP,
            EVEN_V,
        )
    elif STORE_DLOGITS:
        if is_masked_slot:
            _single_pass_softmax_ce_row(
                logits_ptr,
                bias_ptr,
                probs_ptr,
                d_logits_ptr,
                loss_acc_ptr,
                inv_batch_size,
                b,
                n,
                target_id,
                is_valid_target,
                is_masked_slot,
                V,
                stride_lb,
                stride_ln,
                stride_lv,
                stride_bn,
                stride_bv,
                stride_pb,
                stride_pn,
                stride_pv,
                stride_dlb,
                stride_dln,
                stride_dlv,
                EPS,
                BLOCK_V,
                STORE_PROBS,
                STORE_DLOGITS,
                FAST_EXP,
                EVEN_V,
            )
        else:
            _zero_d_logits_row(
                d_logits_ptr,
                b,
                n,
                V,
                stride_dlb,
                stride_dln,
                stride_dlv,
                BLOCK_V,
                EVEN_V,
            )
    else:
        if is_valid_target:
            _single_pass_softmax_ce_row(
                logits_ptr,
                bias_ptr,
                probs_ptr,
                d_logits_ptr,
                loss_acc_ptr,
                inv_batch_size,
                b,
                n,
                target_id,
                is_valid_target,
                is_masked_slot,
                V,
                stride_lb,
                stride_ln,
                stride_lv,
                stride_bn,
                stride_bv,
                stride_pb,
                stride_pn,
                stride_pv,
                stride_dlb,
                stride_dln,
                stride_dlv,
                EPS,
                BLOCK_V,
                STORE_PROBS,
                STORE_DLOGITS,
                FAST_EXP,
                EVEN_V,
            )


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_V": 1024}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_V": 1024}, num_warps=8, num_stages=2),
        triton.Config({"BLOCK_V": 2048}, num_warps=8, num_stages=2),
    ],
    key=["V", "STORE_PROBS", "STORE_DLOGITS", "FAST_EXP"],
    reset_to_zero=["loss_acc_ptr"],
    **_AUTOTUNE_DO_BENCH_KW,
)
@triton.heuristics(
    {
        "EVEN_V": lambda args: args["V"] % args["BLOCK_V"] == 0,
    }
)
@triton.jit
def fused_bias_softmax_ce_online_kernel(
    logits_ptr,  # (B, N, V) float32
    bias_ptr,  # (N, V) float32
    targets_ptr,  # (B, N) int32
    mask_idx_ptr,  # (B,) int32
    probs_ptr,  # (B, N, V) float32 (used only when STORE_PROBS=True)
    d_logits_ptr,  # (B, N, V) float32 (used only when STORE_DLOGITS=True)
    loss_acc_ptr,  # 1-element scalar float32 accumulator
    inv_batch_size,
    V,
    stride_lb,
    stride_ln,
    stride_lv,
    stride_bn,
    stride_bv,
    stride_tb,
    stride_tn,
    stride_pb,
    stride_pn,
    stride_pv,
    stride_dlb,
    stride_dln,
    stride_dlv,
    EPS: tl.constexpr,
    BLOCK_V: tl.constexpr,
    STORE_PROBS: tl.constexpr,
    STORE_DLOGITS: tl.constexpr,
    FAST_EXP: tl.constexpr,
    EVEN_V: tl.constexpr,
):
    """Tiled online-softmax bias + masked CE loss (+ optional d_logits) for V > 4096."""
    b = tl.program_id(0)
    n = tl.program_id(1)

    target_id = tl.load(targets_ptr + b * stride_tb + n * stride_tn).to(tl.int32)
    is_valid_target = (target_id > 0) & (target_id < V)
    if STORE_DLOGITS:
        mask_slot = tl.load(mask_idx_ptr + b).to(tl.int32)
        is_masked_slot = n == mask_slot
    else:
        is_masked_slot = False

    if STORE_PROBS:
        _online_softmax_ce_row(
            logits_ptr,
            bias_ptr,
            probs_ptr,
            d_logits_ptr,
            loss_acc_ptr,
            inv_batch_size,
            b,
            n,
            target_id,
            is_valid_target,
            is_masked_slot,
            V,
            stride_lb,
            stride_ln,
            stride_lv,
            stride_bn,
            stride_bv,
            stride_pb,
            stride_pn,
            stride_pv,
            stride_dlb,
            stride_dln,
            stride_dlv,
            EPS,
            BLOCK_V,
            STORE_PROBS,
            STORE_DLOGITS,
            FAST_EXP,
            EVEN_V,
        )
    elif STORE_DLOGITS:
        if is_masked_slot:
            _online_softmax_ce_row(
                logits_ptr,
                bias_ptr,
                probs_ptr,
                d_logits_ptr,
                loss_acc_ptr,
                inv_batch_size,
                b,
                n,
                target_id,
                is_valid_target,
                is_masked_slot,
                V,
                stride_lb,
                stride_ln,
                stride_lv,
                stride_bn,
                stride_bv,
                stride_pb,
                stride_pn,
                stride_pv,
                stride_dlb,
                stride_dln,
                stride_dlv,
                EPS,
                BLOCK_V,
                STORE_PROBS,
                STORE_DLOGITS,
                FAST_EXP,
                EVEN_V,
            )
        else:
            _zero_d_logits_row(
                d_logits_ptr,
                b,
                n,
                V,
                stride_dlb,
                stride_dln,
                stride_dlv,
                BLOCK_V,
                EVEN_V,
            )
    else:
        if is_valid_target:
            _online_softmax_ce_row(
                logits_ptr,
                bias_ptr,
                probs_ptr,
                d_logits_ptr,
                loss_acc_ptr,
                inv_batch_size,
                b,
                n,
                target_id,
                is_valid_target,
                is_masked_slot,
                V,
                stride_lb,
                stride_ln,
                stride_lv,
                stride_bn,
                stride_bv,
                stride_pb,
                stride_pn,
                stride_pv,
                stride_dlb,
                stride_dln,
                stride_dlv,
                EPS,
                BLOCK_V,
                STORE_PROBS,
                STORE_DLOGITS,
                FAST_EXP,
                EVEN_V,
            )


@triton.jit
def sigmoid_bwd_inplace_kernel(
    d_hidden_ptr,
    hidden_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    """Applies sigmoid backward in-place: d_hidden *= hidden * (1 - hidden)."""
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    dh = tl.load(d_hidden_ptr + offs, mask=mask, other=0.0)
    h = tl.load(hidden_ptr + offs, mask=mask, other=0.0)
    tl.store(d_hidden_ptr + offs, dh * h * (1.0 - h), mask=mask)


@triton.jit
def sum_cols_kernel(
    src_ptr,
    dst_ptr,
    rows,
    cols,
    stride_r,
    stride_c,
    BLOCK_R: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Reduces a 2D (rows, cols) matrix along axis 0 into dst[cols]."""
    pid_c = tl.program_id(0)
    offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    mask_c = offs_c < cols
    acc = tl.zeros((BLOCK_C,), dtype=tl.float32)
    for r_start in range(0, rows, BLOCK_R):
        offs_r = r_start + tl.arange(0, BLOCK_R)
        mask = (offs_r[:, None] < rows) & mask_c[None, :]
        tile = tl.load(
            src_ptr + offs_r[:, None] * stride_r + offs_c[None, :] * stride_c,
            mask=mask,
            other=0.0,
        )
        acc += tl.sum(tile, axis=0)
    tl.store(dst_ptr + offs_c, acc, mask=mask_c)


@triton.jit
def embedding_bwd_kernel(
    ids_ptr,  # (B, N) int32
    d_emb_ptr,  # (B, N * D) float32
    d_word_emb_ptr,  # (V, D) float32 (zeroed before launch)
    stride_ib,
    stride_in,
    stride_deb,
    stride_dek,
    stride_wev,
    stride_wed,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Scatters embedding gradients into d_word_emb via atomic_add."""
    b = tl.program_id(0)
    n = tl.program_id(1)
    word_id = tl.load(ids_ptr + b * stride_ib + n * stride_in).to(tl.int32)
    offs_d = tl.arange(0, BLOCK_D)
    mask_d = offs_d < D
    grad = tl.load(
        d_emb_ptr + b * stride_deb + (n * D + offs_d) * stride_dek,
        mask=mask_d,
        other=0.0,
    )
    tl.atomic_add(
        d_word_emb_ptr + word_id * stride_wev + offs_d * stride_wed,
        grad,
        mask=mask_d,
    )


@triton.jit
def sgd_momentum_kernel(
    param_ptr,
    grad_ptr,
    vel_ptr,
    lr_ptr,
    momentum,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    """Fused SGD momentum step: vel = momentum * vel + lr * grad; param -= vel."""
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    lr = tl.load(lr_ptr)
    p = tl.load(param_ptr + offs, mask=mask, other=0.0)
    g = tl.load(grad_ptr + offs, mask=mask, other=0.0)
    v = tl.load(vel_ptr + offs, mask=mask, other=0.0)
    v_new = momentum * v + lr * g
    tl.store(vel_ptr + offs, v_new, mask=mask)
    tl.store(param_ptr + offs, p - v_new, mask=mask)


def fused_embed_linear_sigmoid(
    input_ids: DeviceArray | gpuarray.GPUArray,
    word_embedding_weights: DeviceArray | gpuarray.GPUArray,
    emb_to_hid_weights: DeviceArray | gpuarray.GPUArray,
    hid_bias: DeviceArray | gpuarray.GPUArray,
    use_tf32: bool = False,
    out: DeviceArray | gpuarray.GPUArray | None = None,
    out_emb: DeviceArray | gpuarray.GPUArray | None = None,
) -> DeviceArray:
    """Computes sigmoid(gather(input_ids, emb) @ emb_to_hid_weights.T + hid_bias)."""
    input_ids_d = _as_device_array(input_ids)
    emb_d = _as_device_array(word_embedding_weights)
    w1_d = _as_device_array(emb_to_hid_weights)
    b1_d = _as_device_array(hid_bias)

    B, N = input_ids_d.shape
    V, D = emb_d.shape
    H, ND = w1_d.shape
    assert ND == N * D, f"Expected weight shape ({H}, {N * D}), got {w1_d.shape}"
    assert b1_d.shape == (H,), f"Expected bias shape ({H},), got {b1_d.shape}"
    assert input_ids_d.np_dtype == np.dtype(np.int32)
    assert V >= 1

    out_d = empty_device((B, H), np.float32) if out is None else _as_device_array(out)
    save_emb = out_emb is not None
    out_emb_d = empty_device((1, 1), np.float32) if out_emb is None else _as_device_array(out_emb)
    if save_emb:
        assert out_emb_d.shape == (B, N * D)

    BLOCK_D = max(16, triton.next_power_of_2(min(D, 32)))
    grid = lambda meta: (triton.cdiv(B, meta["BLOCK_M"]), triton.cdiv(H, meta["BLOCK_N"]))

    fused_embed_linear_sigmoid_kernel[grid](
        input_ids_d,
        emb_d,
        w1_d,
        b1_d,
        out_d,
        out_emb_d,
        B,
        H,
        input_ids_d.stride(0),
        input_ids_d.stride(1),
        emb_d.stride(0),
        emb_d.stride(1),
        w1_d.stride(0),
        w1_d.stride(1),
        out_d.stride(0),
        out_d.stride(1),
        out_emb_d.stride(0),
        out_emb_d.stride(1),
        N=N,
        D=D,
        BLOCK_D=BLOCK_D,
        USE_TF32=use_tf32,
        SAVE_EMB=save_emb,
    )
    return out_d


def fused_bias_softmax_ce(
    logits: DeviceArray | gpuarray.GPUArray,
    out_bias: DeviceArray | gpuarray.GPUArray,
    target_ids: DeviceArray | gpuarray.GPUArray,
    eps: float = 1e-6,
    store_probs: bool = True,
    fast_exp: bool = False,
    out_probs: DeviceArray | gpuarray.GPUArray | None = None,
    loss_acc: DeviceArray | gpuarray.GPUArray | None = None,
    mask_idx: DeviceArray | gpuarray.GPUArray | None = None,
    out_d_logits: DeviceArray | gpuarray.GPUArray | None = None,
) -> tuple[DeviceArray | None, DeviceArray]:
    """Computes softmax(logits + out_bias) per context slot and accumulates CE loss.

    When both `mask_idx` and `out_d_logits` are provided, also writes
    dL/d(logits) = (probs - target_one_hot) / B on masked slots and 0 elsewhere.
    """
    logits_d = _as_device_array(logits)
    target_ids_d = _as_device_array(target_ids)
    out_bias_2d = _as_device_array(out_bias).view(logits_d.shape[1], logits_d.shape[2])

    B, N, V = logits_d.shape
    assert target_ids_d.np_dtype == np.dtype(np.int32)

    probs_d = (
        (empty_device((B, N, V), np.float32) if out_probs is None else _as_device_array(out_probs))
        if store_probs
        else logits_d
    )

    store_dlogits = out_d_logits is not None
    if store_dlogits:
        assert mask_idx is not None, "mask_idx is required when out_d_logits is provided"
        mask_idx_d = _as_device_array(mask_idx)
        d_logits_d = _as_device_array(out_d_logits).view(B, N, V)
    else:
        mask_idx_d = target_ids_d
        d_logits_d = logits_d

    loss_acc_d = (
        zeros_device((1,), np.float32)
        if loss_acc is None
        else _as_device_array(loss_acc)
    )
    inv_batch_size = 1.0 / float(B)

    if V <= SINGLE_PASS_MAX_V:
        BLOCK_V = max(16, triton.next_power_of_2(V))
        fused_bias_softmax_ce_kernel[(B, N)](
            logits_d,
            out_bias_2d,
            target_ids_d,
            mask_idx_d,
            probs_d,
            d_logits_d,
            loss_acc_d,
            inv_batch_size,
            V,
            logits_d.stride(0),
            logits_d.stride(1),
            logits_d.stride(2),
            out_bias_2d.stride(0),
            out_bias_2d.stride(1),
            target_ids_d.stride(0),
            target_ids_d.stride(1),
            probs_d.stride(0),
            probs_d.stride(1),
            probs_d.stride(2),
            d_logits_d.stride(0),
            d_logits_d.stride(1),
            d_logits_d.stride(2),
            EPS=eps,
            BLOCK_V=BLOCK_V,
            STORE_PROBS=store_probs,
            STORE_DLOGITS=store_dlogits,
            FAST_EXP=fast_exp,
        )
    else:
        fused_bias_softmax_ce_online_kernel[(B, N)](
            logits_d,
            out_bias_2d,
            target_ids_d,
            mask_idx_d,
            probs_d,
            d_logits_d,
            loss_acc_d,
            inv_batch_size,
            V,
            logits_d.stride(0),
            logits_d.stride(1),
            logits_d.stride(2),
            out_bias_2d.stride(0),
            out_bias_2d.stride(1),
            target_ids_d.stride(0),
            target_ids_d.stride(1),
            probs_d.stride(0),
            probs_d.stride(1),
            probs_d.stride(2),
            d_logits_d.stride(0),
            d_logits_d.stride(1),
            d_logits_d.stride(2),
            EPS=eps,
            STORE_PROBS=store_probs,
            STORE_DLOGITS=store_dlogits,
            FAST_EXP=fast_exp,
        )

    return (probs_d if store_probs else None), loss_acc_d


def sigmoid_bwd_inplace(d_hidden: DeviceArray, hidden: DeviceArray) -> None:
    n = d_hidden.size
    block = 256
    sigmoid_bwd_inplace_kernel[(triton.cdiv(n, block),)](
        d_hidden, hidden, n, BLOCK_SIZE=block
    )


def sum_cols(src: DeviceArray, dst: DeviceArray) -> None:
    rows, cols = src.shape
    assert dst.shape == (cols,)
    block_c = min(128, max(16, triton.next_power_of_2(cols)))
    sum_cols_kernel[(triton.cdiv(cols, block_c),)](
        src,
        dst,
        rows,
        cols,
        src.stride(0),
        src.stride(1),
        BLOCK_R=64,
        BLOCK_C=block_c,
    )


def embedding_bwd(
    input_ids: DeviceArray,
    d_emb: DeviceArray,
    d_word_emb: DeviceArray,
) -> None:
    B, N = input_ids.shape
    D = d_word_emb.shape[1]
    d_word_emb.zero_()
    block_d = max(16, triton.next_power_of_2(D))
    embedding_bwd_kernel[(B, N)](
        input_ids,
        d_emb,
        d_word_emb,
        input_ids.stride(0),
        input_ids.stride(1),
        d_emb.stride(0),
        d_emb.stride(1),
        d_word_emb.stride(0),
        d_word_emb.stride(1),
        D=D,
        BLOCK_D=block_d,
    )


def sgd_momentum_step(
    param: DeviceArray,
    grad: DeviceArray,
    vel: DeviceArray,
    lr_buf: DeviceArray,
    momentum: float,
) -> None:
    n = param.size
    block = 256
    sgd_momentum_kernel[(triton.cdiv(n, block),)](
        param, grad, vel, lr_buf, float(momentum), n, BLOCK_SIZE=block
    )


class TrainBuffers:
    """Pre-allocated activations, gradients, momentum velocities, and LR buffer."""

    def __init__(self, model: "Model"):
        B = model.batch_size
        N = model.context_length
        D = model.embedding_dim
        H = model.hidden_dim
        V = model.vocab_size

        self.mask_idx = empty_device((B,), np.int32)
        self.emb = empty_device((B, N * D), np.float32)
        self.hidden = empty_device((B, H), np.float32)
        self.logits = empty_device((B, N * V), np.float32)
        self.probs = empty_device((B, N, V), np.float32) if model.store_probs else None
        self.d_logits = empty_device((B, N * V), np.float32)
        self.d_hidden = empty_device((B, H), np.float32)
        self.d_emb = empty_device((B, N * D), np.float32)

        self.grad_word_emb = empty_device((V, D), np.float32)
        self.grad_w1 = empty_device((H, N * D), np.float32)
        self.grad_b1 = empty_device((H,), np.float32)
        self.grad_w2 = empty_device((N * V, H), np.float32)
        self.grad_b2 = empty_device((N * V,), np.float32)

        self.vel_word_emb = zeros_device((V, D), np.float32)
        self.vel_w1 = zeros_device((H, N * D), np.float32)
        self.vel_b1 = zeros_device((H,), np.float32)
        self.vel_w2 = zeros_device((N * V, H), np.float32)
        self.vel_b2 = zeros_device((N * V,), np.float32)

        self.lr_buf = zeros_device((1,), np.float32)

    def zero_velocities(self) -> None:
        for v in (self.vel_word_emb, self.vel_w1, self.vel_b1, self.vel_w2, self.vel_b2):
            v.zero_()

    def set_lr(self, lr: float) -> None:
        lr_arr = np.array([lr], dtype=np.float32)
        cuda.memcpy_htod(self.lr_buf.gpu.ptr, lr_arr)


class Model:
    def __init__(
        self,
        trained: dict,
        batch_size: int,
        vocab_size: int,
        embedding_dim: int,
        hidden_dim: int,
        context_length: int,
        use_tf32: bool = False,
        store_probs: bool = True,
        fast_exp: bool = False,
    ):
        ensure_cuda()
        self.batch_size = batch_size
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.context_length = context_length
        self.use_tf32 = use_tf32
        self.store_probs = store_probs
        self.fast_exp = fast_exp

        self.word_embedding_weights_np = np.ascontiguousarray(
            trained["word_embedding_weights"], dtype=np.float32
        )
        self.emb_to_hid_weights_np = np.ascontiguousarray(
            trained["embed_to_hid_weights"], dtype=np.float32
        )
        self.hid_bias_np = np.ascontiguousarray(trained["hid_bias"], dtype=np.float32)
        self.hid_to_out_weights_np = np.ascontiguousarray(
            trained["hid_to_output_weights"], dtype=np.float32
        )
        self.out_bias_np = np.ascontiguousarray(trained["output_bias"], dtype=np.float32)

        self.word_embedding_weights = to_device(self.word_embedding_weights_np, np.float32)
        self.emb_to_hid_weights = to_device(self.emb_to_hid_weights_np, np.float32)
        self.hid_bias = to_device(self.hid_bias_np, np.float32)
        self.hid_to_out_weights = to_device(self.hid_to_out_weights_np, np.float32)
        self.out_bias = to_device(self.out_bias_np, np.float32)

    @staticmethod
    def init_random_weights(
        vocab_size: int,
        embedding_dim: int,
        hidden_dim: int,
        context_length: int,
        w_init: float = TRAIN_CONFIG["w_init"],
        seed: int = 1,
    ) -> dict:
        rng = np.random.default_rng(seed)
        return {
            "word_embedding_weights": rng.normal(
                scale=w_init, size=(vocab_size, embedding_dim)
            ).astype(np.float32),
            "embed_to_hid_weights": rng.normal(
                scale=w_init, size=(hidden_dim, context_length * embedding_dim)
            ).astype(np.float32),
            "hid_bias": np.zeros((hidden_dim,), dtype=np.float32),
            "hid_to_output_weights": rng.normal(
                scale=w_init, size=(context_length * vocab_size, hidden_dim)
            ).astype(np.float32),
            "output_bias": np.zeros((context_length * vocab_size,), dtype=np.float32),
        }

    def sync_weights_to_host(self) -> None:
        self.word_embedding_weights_np = self.word_embedding_weights.get()
        self.emb_to_hid_weights_np = self.emb_to_hid_weights.get()
        self.hid_bias_np = self.hid_bias.get()
        self.hid_to_out_weights_np = self.hid_to_out_weights.get()
        self.out_bias_np = self.out_bias.get()

    def restore_weights_from_host(self) -> None:
        cuda.memcpy_htod(self.word_embedding_weights.gpu.ptr, self.word_embedding_weights_np)
        cuda.memcpy_htod(self.emb_to_hid_weights.gpu.ptr, self.emb_to_hid_weights_np)
        cuda.memcpy_htod(self.hid_bias.gpu.ptr, self.hid_bias_np)
        cuda.memcpy_htod(self.hid_to_out_weights.gpu.ptr, self.hid_to_out_weights_np)
        cuda.memcpy_htod(self.out_bias.gpu.ptr, self.out_bias_np)

    def sample_input_mask(
        self,
        batch_size: int | None = None,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        """One-hot bool mask of shape (B, N) with exactly one True per row."""
        bs = self.batch_size if batch_size is None else batch_size
        gen = np.random.default_rng() if rng is None else rng
        mask_idx = gen.integers(0, self.context_length, size=(bs,))
        mask = np.zeros((bs, self.context_length), dtype=bool)
        mask[np.arange(bs), mask_idx] = True
        return mask

    def forward_and_loss(
        self,
        input_batch_masked: DeviceArray | gpuarray.GPUArray,
        target_batch_masked: DeviceArray | gpuarray.GPUArray,
        eps: float = 1e-6,
        out_hidden: DeviceArray | gpuarray.GPUArray | None = None,
        out_logits: DeviceArray | gpuarray.GPUArray | None = None,
        out_probs: DeviceArray | gpuarray.GPUArray | None = None,
        loss_acc: DeviceArray | gpuarray.GPUArray | None = None,
        out_emb: DeviceArray | gpuarray.GPUArray | None = None,
        mask_idx: DeviceArray | gpuarray.GPUArray | None = None,
        out_d_logits: DeviceArray | gpuarray.GPUArray | None = None,
    ) -> tuple[DeviceArray | None, DeviceArray]:
        input_d = _as_device_array(input_batch_masked)
        B = input_d.shape[0]
        hidden = fused_embed_linear_sigmoid(
            input_d,
            self.word_embedding_weights,
            self.emb_to_hid_weights,
            self.hid_bias,
            use_tf32=self.use_tf32,
            out=out_hidden,
            out_emb=out_emb,
        )
        # Keep dense GEMM on cuBLAS, then fuse bias + softmax + CE (+ d_logits) in Triton.
        logits_2d = (
            empty_device((B, self.context_length * self.vocab_size), np.float32)
            if out_logits is None
            else _as_device_array(out_logits)
        )
        cublas_matmul(
            hidden,
            self.hid_to_out_weights,
            logits_2d,
            trans_b=True,
            use_tf32=self.use_tf32,
        )
        logits = logits_2d.view(B, self.context_length, self.vocab_size)

        return fused_bias_softmax_ce(
            logits,
            self.out_bias,
            target_batch_masked,
            eps=eps,
            store_probs=self.store_probs,
            fast_exp=self.fast_exp,
            out_probs=out_probs,
            loss_acc=loss_acc,
            mask_idx=mask_idx,
            out_d_logits=out_d_logits,
        )

    def backward_and_step(
        self,
        input_batch_masked: DeviceArray,
        tb: TrainBuffers,
        momentum: float = TRAIN_CONFIG["momentum"],
        apply_step: bool = True,
    ) -> None:
        """Runs exact backward pass through all 3 layers and updates weights with SGD+momentum."""
        cublas_matmul(
            tb.d_logits, tb.hidden, tb.grad_w2, trans_a=True, use_tf32=self.use_tf32
        )
        sum_cols(tb.d_logits, tb.grad_b2)
        cublas_matmul(
            tb.d_logits, self.hid_to_out_weights, tb.d_hidden, use_tf32=self.use_tf32
        )
        sigmoid_bwd_inplace(tb.d_hidden, tb.hidden)

        cublas_matmul(
            tb.d_hidden, tb.emb, tb.grad_w1, trans_a=True, use_tf32=self.use_tf32
        )
        sum_cols(tb.d_hidden, tb.grad_b1)
        cublas_matmul(
            tb.d_hidden, self.emb_to_hid_weights, tb.d_emb, use_tf32=self.use_tf32
        )
        embedding_bwd(input_batch_masked, tb.d_emb, tb.grad_word_emb)

        if apply_step:
            for param, grad, vel in (
                (self.word_embedding_weights, tb.grad_word_emb, tb.vel_word_emb),
                (self.emb_to_hid_weights, tb.grad_w1, tb.vel_w1),
                (self.hid_bias, tb.grad_b1, tb.vel_b1),
                (self.hid_to_out_weights, tb.grad_w2, tb.vel_w2),
                (self.out_bias, tb.grad_b2, tb.vel_b2),
            ):
                sgd_momentum_step(param, grad, vel, tb.lr_buf, momentum)

    def train_step(
        self,
        input_batch_masked: DeviceArray,
        target_batch_masked: DeviceArray,
        mask_idx: DeviceArray,
        tb: TrainBuffers,
        momentum: float = TRAIN_CONFIG["momentum"],
        eps: float = 1e-6,
        loss_acc: DeviceArray | None = None,
        apply_step: bool = True,
    ) -> DeviceArray:
        _, loss_acc_d = self.forward_and_loss(
            input_batch_masked,
            target_batch_masked,
            eps=eps,
            out_hidden=tb.hidden,
            out_logits=tb.logits,
            out_probs=tb.probs,
            loss_acc=loss_acc,
            out_emb=tb.emb,
            mask_idx=mask_idx,
            out_d_logits=tb.d_logits,
        )
        self.backward_and_step(
            input_batch_masked, tb, momentum=momentum, apply_step=apply_step
        )
        return loss_acc_d

    def forward_and_loss_reference(
        self,
        input_batch_masked: np.ndarray,
        target_batch_masked: np.ndarray,
        eps: float = 1e-6,
    ) -> tuple[np.ndarray, np.float32]:
        """NumPy reference matching glove_nn_pycuda.py."""
        B, N = input_batch_masked.shape
        V = self.vocab_size
        emb = self.word_embedding_weights_np[input_batch_masked.astype(np.int64)].reshape(
            B, N * self.embedding_dim
        )
        pre_hid = emb @ self.emb_to_hid_weights_np.T + self.hid_bias_np
        hidden = (1.0 / (1.0 + np.exp(-pre_hid.astype(np.float64)))).astype(np.float32)
        logits = (hidden @ self.hid_to_out_weights_np.T + self.out_bias_np).reshape(B, N, V)
        logits_shifted = logits - logits.max(axis=-1, keepdims=True)
        exp_logits = np.exp(logits_shifted)
        probs = (exp_logits / exp_logits.sum(axis=-1, keepdims=True)).astype(np.float32)

        target_ids = target_batch_masked.astype(np.int64)
        valid = (target_ids > 0) & (target_ids < V)
        b_idx, n_idx = np.nonzero(valid)
        target_probs = probs[b_idx, n_idx, target_ids[b_idx, n_idx]]
        ce_loss = np.float32(-np.log(target_probs + np.float32(eps)).sum())
        return probs, ce_loss

    def train_step_reference(
        self,
        input_batch_masked: np.ndarray,
        target_batch_masked: np.ndarray,
        mask: np.ndarray,
        eps: float = 1e-6,
    ) -> tuple[np.float32, dict[str, np.ndarray]]:
        """NumPy forward + backward reference matching masked forward semantics."""
        B, N = input_batch_masked.shape
        V = self.vocab_size
        D = self.embedding_dim
        input_i64 = input_batch_masked.astype(np.int64)
        emb = self.word_embedding_weights_np[input_i64].reshape(B, N * D)
        pre_hid = emb @ self.emb_to_hid_weights_np.T + self.hid_bias_np
        hidden = (1.0 / (1.0 + np.exp(-pre_hid.astype(np.float64)))).astype(np.float32)
        logits = (hidden @ self.hid_to_out_weights_np.T + self.out_bias_np).reshape(B, N, V)
        logits_shifted = logits - logits.max(axis=-1, keepdims=True)
        exp_logits = np.exp(logits_shifted)
        probs = (exp_logits / exp_logits.sum(axis=-1, keepdims=True)).astype(np.float32)

        target_ids = target_batch_masked.astype(np.int64)
        target_one_hot = np.zeros((B, N, V), dtype=np.float32)
        valid = mask & (target_ids > 0) & (target_ids < V)
        b_idx, n_idx = np.nonzero(valid)
        target_one_hot[b_idx, n_idx, target_ids[b_idx, n_idx]] = 1.0
        ce_loss = np.float32(-np.log(probs[b_idx, n_idx, target_ids[b_idx, n_idx]] + np.float32(eps)).sum())

        d_logits = (probs - target_one_hot) * mask[:, :, None].astype(np.float32) / np.float32(B)
        d_logits_2d = d_logits.reshape(B, N * V)

        grad_w2 = (d_logits_2d.T @ hidden).astype(np.float32)
        grad_b2 = d_logits_2d.sum(axis=0).astype(np.float32)
        d_hidden = (d_logits_2d @ self.hid_to_out_weights_np) * hidden * (1.0 - hidden)
        grad_w1 = (d_hidden.T @ emb).astype(np.float32)
        grad_b1 = d_hidden.sum(axis=0).astype(np.float32)
        d_emb = (d_hidden @ self.emb_to_hid_weights_np).reshape(B, N, D)

        grad_word_emb = np.zeros((V, D), dtype=np.float32)
        np.add.at(grad_word_emb, input_i64, d_emb)
        return ce_loss, {
            "word_embedding_weights": grad_word_emb,
            "embed_to_hid_weights": grad_w1,
            "hid_bias": grad_b1,
            "hid_to_output_weights": grad_w2,
            "output_bias": grad_b2,
        }


def resolve_path(path: str) -> str:
    if os.path.exists(path):
        return path
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    candidate = os.path.join(repo_root, path)
    if os.path.exists(candidate):
        return candidate
    raise FileNotFoundError(
        f"Could not find '{path}'. Pass --data/--checkpoint or run with --synthetic."
    )


def make_synthetic_data(vocab_size: int | None = None) -> tuple[dict, dict]:
    rng = np.random.default_rng(0)
    V = SYNTHETIC_CONFIG["vocab_size"] if vocab_size is None else vocab_size
    N = SYNTHETIC_CONFIG["context_length"]
    D = SYNTHETIC_CONFIG["embedding_dim"]
    H = SYNTHETIC_CONFIG["hidden_dim"]
    M = SYNTHETIC_CONFIG["num_samples"]

    data = {
        "train_inputs": rng.integers(0, V, size=(M, N), dtype=np.int32),
        "vocab": [f"w{i}" for i in range(V)],
    }
    trained = Model.init_random_weights(V, D, H, N, w_init=0.1, seed=0)
    return data, trained


def inference(
    model: Model,
    data_inputs: DeviceArray,
    seed: int = 0,
    num_batches: int | None = None,
) -> float:
    batch_size = model.batch_size
    N = model.context_length
    total_batches = data_inputs.shape[0] // batch_size
    batches = total_batches if num_batches is None else min(num_batches, total_batches)
    if batches == 0:
        return 0.0

    input_masked = empty_device((batch_size, N), np.int32)
    target_masked = empty_device((batch_size, N), np.int32)
    hidden = empty_device((batch_size, model.hidden_dim), np.float32)
    logits = empty_device((batch_size, N * model.vocab_size), np.float32)
    probs = empty_device((batch_size, N, model.vocab_size), np.float32) if model.store_probs else None
    loss_acc = zeros_device((1,), np.float32)

    block_b = min(128, triton.next_power_of_2(batch_size))
    block_n = triton.next_power_of_2(N)
    mask_grid = (triton.cdiv(batch_size, block_b),)

    for m in range(batches):
        mask_batch_kernel[mask_grid](
            data_inputs,
            input_masked,
            target_masked,
            input_masked,
            m * batch_size,
            seed,
            batch_size,
            data_inputs.stride(0),
            data_inputs.stride(1),
            input_masked.stride(0),
            input_masked.stride(1),
            target_masked.stride(0),
            target_masked.stride(1),
            N=N,
            BLOCK_B=block_b,
            BLOCK_N=block_n,
            SAVE_MASK_IDX=False,
        )
        model.forward_and_loss(
            input_masked,
            target_masked,
            out_hidden=hidden,
            out_logits=logits,
            out_probs=probs,
            loss_acc=loss_acc,
        )
    return float(loss_acc.item()) / (batches * batch_size)


def train_epoch(
    model: Model,
    data_inputs: DeviceArray,
    tb: TrainBuffers,
    lr: float,
    momentum: float = TRAIN_CONFIG["momentum"],
    seed: int = 0,
    num_batches: int | None = None,
) -> float:
    batch_size = model.batch_size
    N = model.context_length
    total_batches = data_inputs.shape[0] // batch_size
    batches = total_batches if num_batches is None else min(num_batches, total_batches)
    if batches == 0:
        return 0.0

    tb.set_lr(lr)
    input_masked = empty_device((batch_size, N), np.int32)
    target_masked = empty_device((batch_size, N), np.int32)
    loss_acc = zeros_device((1,), np.float32)

    block_b = min(128, triton.next_power_of_2(batch_size))
    block_n = triton.next_power_of_2(N)
    mask_grid = (triton.cdiv(batch_size, block_b),)

    for m in range(batches):
        mask_batch_kernel[mask_grid](
            data_inputs,
            input_masked,
            target_masked,
            tb.mask_idx,
            m * batch_size,
            seed,
            batch_size,
            data_inputs.stride(0),
            data_inputs.stride(1),
            input_masked.stride(0),
            input_masked.stride(1),
            target_masked.stride(0),
            target_masked.stride(1),
            N=N,
            BLOCK_B=block_b,
            BLOCK_N=block_n,
            SAVE_MASK_IDX=True,
        )
        model.train_step(
            input_masked,
            target_masked,
            tb.mask_idx,
            tb,
            momentum=momentum,
            loss_acc=loss_acc,
        )
    return float(loss_acc.item()) / (batches * batch_size)


class CUDAGraphRunner:
    """Captures batched forward (or training) + masking steps into CUDA Graphs.

    Unrolls `graph_steps` batches per captured chunk graph (plus a 1-batch graph
    for any remainder) so an entire epoch replays in a handful of `cuGraphLaunch`
    calls with zero per-batch Python/Triton dispatch or HtoD copies.
    """

    def __init__(
        self,
        model: Model,
        graph_steps: int = 50,
        train: bool = False,
        momentum: float = TRAIN_CONFIG["momentum"],
        train_buffers: TrainBuffers | None = None,
    ):
        ensure_cuda()
        if graph_steps < 1:
            raise ValueError(f"graph_steps must be >= 1, got {graph_steps}")
        self.model = model
        self.graph_steps = graph_steps
        self.train = train
        self.momentum = momentum
        self._gapi = _get_cuda_graph_api()
        self.stream: cuda.Stream | None = cuda.Stream(flags=1)
        self._stream_ptr = ctypes.c_void_p(self.stream.handle)

        B = model.batch_size
        N = model.context_length
        H = model.hidden_dim
        V = model.vocab_size

        self.state_buf = zeros_device((2,), np.int32)
        self.static_input = empty_device((B, N), np.int32)
        self.static_target = empty_device((B, N), np.int32)
        self.loss_acc = zeros_device((1,), np.float32)

        if train:
            self.tb: TrainBuffers | None = (
                TrainBuffers(model) if train_buffers is None else train_buffers
            )
            self.static_hidden = self.tb.hidden
            self.static_logits = self.tb.logits
            self.static_probs = self.tb.probs
        else:
            self.tb = None
            self.static_hidden = empty_device((B, H), np.float32)
            self.static_logits = empty_device((B, N * V), np.float32)
            self.static_probs = (
                empty_device((B, N, V), np.float32) if model.store_probs else None
            )

        self._block_b = min(128, triton.next_power_of_2(B))
        self._block_n = triton.next_power_of_2(N)
        self._mask_grid = (triton.cdiv(B, self._block_b),)

        self._captured_data_ptr: int | None = None
        self._chunk_exec: ctypes.c_void_p | None = None
        self._tail_exec: ctypes.c_void_p | None = None

    def _step(self, data_inputs: DeviceArray) -> None:
        B = self.model.batch_size
        N = self.model.context_length
        mask_idx_arg = self.tb.mask_idx if self.tb is not None else self.static_input
        mask_batch_graph_kernel[self._mask_grid](
            data_inputs,
            self.state_buf,
            self.static_input,
            self.static_target,
            mask_idx_arg,
            B,
            data_inputs.stride(0),
            data_inputs.stride(1),
            self.static_input.stride(0),
            self.static_input.stride(1),
            self.static_target.stride(0),
            self.static_target.stride(1),
            N=N,
            BLOCK_B=self._block_b,
            BLOCK_N=self._block_n,
            SAVE_MASK_IDX=self.train,
        )
        advance_batch_state_kernel[(1,)](self.state_buf, B)
        if self.train:
            assert self.tb is not None
            self.model.train_step(
                self.static_input,
                self.static_target,
                self.tb.mask_idx,
                self.tb,
                momentum=self.momentum,
                loss_acc=self.loss_acc,
            )
        else:
            self.model.forward_and_loss(
                self.static_input,
                self.static_target,
                out_hidden=self.static_hidden,
                out_logits=self.static_logits,
                out_probs=self.static_probs,
                loss_acc=self.loss_acc,
            )

    def _destroy_graphs(self) -> None:
        self._gapi.destroy_exec(self._chunk_exec)
        self._gapi.destroy_exec(self._tail_exec)
        self._chunk_exec = None
        self._tail_exec = None
        self._captured_data_ptr = None

    def _capture_steps(self, data_inputs: DeviceArray, steps: int) -> ctypes.c_void_p:
        assert self.stream is not None
        with cuda_stream_scope(self.stream):
            # Warm up compilation/autotuning before capture without mutating weights.
            if self.tb is not None:
                self.tb.set_lr(0.0)
                self.tb.zero_velocities()
            for _ in range(2):
                self.state_buf.zero_()
                self._step(data_inputs)
            if self.tb is not None:
                self.tb.zero_velocities()
            self.state_buf.zero_()
            self.loss_acc.zero_()
            self.stream.synchronize()

            graph = None
            capture_err = None
            self._gapi.begin_capture(self.stream.handle, 0)
            try:
                for _ in range(steps):
                    self._step(data_inputs)
            except Exception as exc:
                capture_err = exc
            finally:
                try:
                    graph = self._gapi.end_capture(self.stream.handle)
                except Exception:
                    if capture_err is None:
                        raise
                if capture_err is not None:
                    self._gapi.destroy_graph(graph)
                    raise capture_err
            try:
                graph_exec = self._gapi.instantiate(graph)
            finally:
                self._gapi.destroy_graph(graph)

            self.state_buf.zero_()
            self.loss_acc.zero_()
            self.stream.synchronize()
            return graph_exec

    def _ensure_captured(self, data_inputs: DeviceArray, batches: int) -> None:
        data_ptr = data_inputs.data_ptr()
        if self._captured_data_ptr != data_ptr:
            self._destroy_graphs()
            self._captured_data_ptr = data_ptr

        chunks, rem = divmod(batches, self.graph_steps)
        if chunks and self._chunk_exec is None:
            self._chunk_exec = self._capture_steps(data_inputs, self.graph_steps)
        if rem and self._tail_exec is None:
            self._tail_exec = self._capture_steps(data_inputs, 1)

    def run_epoch(
        self,
        data_inputs: DeviceArray,
        seed: int = 0,
        num_batches: int | None = None,
        lr: float | None = None,
    ) -> float:
        if self.stream is None:
            raise RuntimeError("CUDAGraphRunner has been closed.")
        batch_size = self.model.batch_size
        total_batches = data_inputs.shape[0] // batch_size
        batches = total_batches if num_batches is None else min(num_batches, total_batches)
        if batches == 0:
            return 0.0

        self._ensure_captured(data_inputs, batches)
        if self.tb is not None and lr is not None:
            self.tb.set_lr(lr)

        state_host = np.array([0, seed], dtype=np.int32)
        cuda.memcpy_htod(self.state_buf.gpu.ptr, state_host)
        cuda.memset_d32(self.loss_acc.gpu.ptr, 0, 1)

        chunks, rem = divmod(batches, self.graph_steps)
        launch = self._gapi.launch
        check = self._gapi.check
        stream_h = self._stream_ptr
        if chunks and self._chunk_exec is not None:
            chunk_exec = self._chunk_exec
            for _ in range(chunks):
                check(launch(chunk_exec, stream_h), "cuGraphLaunch")
        if rem and self._tail_exec is not None:
            tail_exec = self._tail_exec
            for _ in range(rem):
                check(launch(tail_exec, stream_h), "cuGraphLaunch")

        self.stream.synchronize()
        return float(self.loss_acc.item()) / (batches * batch_size)

    def close(self) -> None:
        self._destroy_graphs()
        self.state_buf = None
        self.static_input = None
        self.static_target = None
        self.static_hidden = None
        self.static_logits = None
        self.static_probs = None
        self.loss_acc = None
        self.tb = None
        self.stream = None
        self._stream_ptr = ctypes.c_void_p()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


def train(
    model: Model,
    data_inputs_np: np.ndarray,
    data_inputs_gpu: DeviceArray,
    epochs: int = TRAIN_CONFIG["epochs"],
    base_lr: float = TRAIN_CONFIG["learning_rate"],
    momentum: float = TRAIN_CONFIG["momentum"],
    shuffle: bool = True,
    graph_runner: CUDAGraphRunner | None = None,
    tb: TrainBuffers | None = None,
    seed: int = 1,
) -> list[float]:
    """Trains the 3-layer GloVe neural network for `epochs` using SGD + momentum."""
    rng = np.random.default_rng(seed)
    train_bufs = (
        graph_runner.tb
        if (graph_runner is not None and graph_runner.tb is not None)
        else (TrainBuffers(model) if tb is None else tb)
    )
    train_bufs.zero_velocities()
    losses: list[float] = []

    for epoch in range(epochs):
        lr = lr_scheduler(base_lr, epoch)
        if shuffle:
            idxs = rng.permutation(data_inputs_np.shape[0])
            shuffled = np.ascontiguousarray(data_inputs_np[idxs], dtype=np.int32)
            cuda.memcpy_htod(data_inputs_gpu.gpu.ptr, shuffled)
        elif epoch == 0:
            cuda.memcpy_htod(data_inputs_gpu.gpu.ptr, data_inputs_np)

        cuda.Context.synchronize()
        t0 = time.perf_counter()
        if graph_runner is not None:
            epoch_loss = graph_runner.run_epoch(data_inputs_gpu, seed=epoch + 1, lr=lr)
        else:
            epoch_loss = train_epoch(
                model, data_inputs_gpu, train_bufs, lr=lr, momentum=momentum, seed=epoch + 1
            )
        cuda.Context.synchronize()
        dt = time.perf_counter() - t0
        losses.append(epoch_loss)
        print(
            f"Epoch {epoch + 1:2d}/{epochs} | lr={lr:.5f} | CE loss: {epoch_loss:.4f} | time: {dt:.4f}s"
        )
    return losses


def verify(model: Model, data_inputs_np: np.ndarray) -> None:
    batch_np = np.ascontiguousarray(data_inputs_np[: model.batch_size], dtype=np.int32)
    mask = model.sample_input_mask(batch_np.shape[0], rng=np.random.default_rng(0))
    input_np = np.where(mask, np.int32(0), batch_np)
    target_np = np.where(mask, batch_np, np.int32(0))

    input_gpu = to_device(input_np, np.int32)
    target_gpu = to_device(target_np, np.int32)

    orig_store = model.store_probs
    model.store_probs = True
    try:
        loss_tri_buf = zeros_device((1,), np.float32)
        probs_tri_buf, _ = model.forward_and_loss(input_gpu, target_gpu, loss_acc=loss_tri_buf)
        probs_tri = probs_tri_buf.get()
        loss_tri = float(loss_tri_buf.item())
        probs_ref, loss_ref = model.forward_and_loss_reference(input_np, target_np)
    finally:
        model.store_probs = orig_store

    max_prob_diff = float(np.abs(probs_tri - probs_ref).max())
    loss_diff = abs(loss_tri - float(loss_ref))
    atol = 5e-3 if (model.use_tf32 or model.fast_exp) else 1e-4
    mode = f"{'tf32' if model.use_tf32 else 'ieee'}, {'exp2' if model.fast_exp else 'exp'}"
    print(f"Verify ({mode}): max |probs diff| = {max_prob_diff:.3e}, |loss diff| = {loss_diff:.3e}")
    assert np.allclose(probs_tri, probs_ref, atol=atol, rtol=atol), (
        f"Probs mismatch: max diff {max_prob_diff}"
    )
    assert np.isclose(loss_tri, float(loss_ref), atol=atol * model.batch_size, rtol=atol), (
        f"Loss mismatch: diff {loss_diff}"
    )

    if not orig_store:
        loss_noprobs_buf = zeros_device((1,), np.float32)
        model.forward_and_loss(input_gpu, target_gpu, loss_acc=loss_noprobs_buf)
        loss_noprobs = float(loss_noprobs_buf.item())
        noprobs_diff = abs(loss_noprobs - float(loss_ref))
        print(f"Verify (no-store-probs): |loss diff| = {noprobs_diff:.3e}")
        assert np.isclose(loss_noprobs, float(loss_ref), atol=atol * model.batch_size, rtol=atol), (
            f"no-store-probs loss mismatch: diff {noprobs_diff}"
        )

    print("Verification passed.")


def verify_training(
    model: Model,
    data_inputs_np: np.ndarray,
    lr: float = TRAIN_CONFIG["learning_rate"],
    momentum: float = TRAIN_CONFIG["momentum"],
) -> None:
    """Verifies forward loss, all 5 gradients, and 1 SGD+momentum step vs NumPy."""
    batch_np = np.ascontiguousarray(data_inputs_np[: model.batch_size], dtype=np.int32)
    mask_idx_np = np.random.default_rng(0).integers(
        0, model.context_length, size=(batch_np.shape[0],), dtype=np.int32
    )
    mask = np.zeros((batch_np.shape[0], model.context_length), dtype=bool)
    mask[np.arange(batch_np.shape[0]), mask_idx_np] = True
    input_np = np.where(mask, np.int32(0), batch_np)
    target_np = np.where(mask, batch_np, np.int32(0))

    input_gpu = to_device(input_np, np.int32)
    target_gpu = to_device(target_np, np.int32)
    mask_idx_gpu = to_device(mask_idx_np, np.int32)

    tb = TrainBuffers(model)
    tb.set_lr(lr)
    loss_tri_buf = zeros_device((1,), np.float32)
    model.train_step(
        input_gpu,
        target_gpu,
        mask_idx_gpu,
        tb,
        momentum=momentum,
        loss_acc=loss_tri_buf,
        apply_step=True,
    )
    cuda.Context.synchronize()

    loss_ref, grads_ref = model.train_step_reference(input_np, target_np, mask)
    loss_diff = abs(float(loss_tri_buf.item()) - float(loss_ref))
    atol = 5e-3 if (model.use_tf32 or model.fast_exp) else 1e-4

    gpu_grads = {
        "word_embedding_weights": tb.grad_word_emb.get(),
        "embed_to_hid_weights": tb.grad_w1.get(),
        "hid_bias": tb.grad_b1.get(),
        "hid_to_output_weights": tb.grad_w2.get(),
        "output_bias": tb.grad_b2.get(),
    }
    max_grad_diff = max(
        float(np.abs(gpu_grads[k] - grads_ref[k]).max()) for k in grads_ref
    )
    print(
        f"Verify training step: |loss diff| = {loss_diff:.3e}, "
        f"max |grad diff| = {max_grad_diff:.3e}"
    )
    assert np.isclose(float(loss_tri_buf.item()), float(loss_ref), atol=atol * model.batch_size, rtol=atol)
    for k, g_ref in grads_ref.items():
        assert np.allclose(gpu_grads[k], g_ref, atol=atol, rtol=atol), (
            f"Gradient mismatch for {k}: max diff {np.abs(gpu_grads[k] - g_ref).max()}"
        )

    updated_refs = {
        "word_embedding_weights": model.word_embedding_weights_np - lr * grads_ref["word_embedding_weights"],
        "embed_to_hid_weights": model.emb_to_hid_weights_np - lr * grads_ref["embed_to_hid_weights"],
        "hid_bias": model.hid_bias_np - lr * grads_ref["hid_bias"],
        "hid_to_output_weights": model.hid_to_out_weights_np - lr * grads_ref["hid_to_output_weights"],
        "output_bias": model.out_bias_np - lr * grads_ref["output_bias"],
    }
    updated_gpu = {
        "word_embedding_weights": model.word_embedding_weights.get(),
        "embed_to_hid_weights": model.emb_to_hid_weights.get(),
        "hid_bias": model.hid_bias.get(),
        "hid_to_output_weights": model.hid_to_out_weights.get(),
        "output_bias": model.out_bias.get(),
    }
    for k, w_ref in updated_refs.items():
        assert np.allclose(updated_gpu[k], w_ref, atol=atol, rtol=atol), (
            f"Updated weight mismatch for {k}: max diff {np.abs(updated_gpu[k] - w_ref).max()}"
        )

    # Restore untouched initial weights so subsequent training runs start clean.
    model.restore_weights_from_host()
    print("Training gradient & SGD step verification passed.")


def print_best_configs(vocab_size: int) -> None:
    best_embed = getattr(fused_embed_linear_sigmoid_kernel, "best_config", None)
    if best_embed is not None:
        print(f"Best embed_linear_sigmoid config: {best_embed}")
    softmax_kernel = (
        fused_bias_softmax_ce_kernel
        if vocab_size <= SINGLE_PASS_MAX_V
        else fused_bias_softmax_ce_online_kernel
    )
    best_softmax = getattr(softmax_kernel, "best_config", None)
    if best_softmax is not None:
        print(f"Best bias_softmax_ce config:      {best_softmax}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Triton neural GloVe inference & training (PyCUDA + NumPy)")
    parser.add_argument("--data", default="data.pk", help="Path to data.pk")
    parser.add_argument("--checkpoint", default=None, help="Path to checkpoint (default: partially_trained.pk in inference mode, random init in --train mode)")
    parser.add_argument("--synthetic", action="store_true", help="Use synthetic data matching repo shapes")
    parser.add_argument("--vocab-size", type=int, default=None, help="Override vocab size for --synthetic (e.g. 8192 to test online softmax)")
    parser.add_argument("--batch-size", type=int, default=TRAIN_CONFIG["batch_size"], help="Batch size")
    parser.add_argument("--train", action="store_true", help="Run 10-epoch neural GloVe training instead of inference-only benchmark")
    parser.add_argument("--epochs", type=int, default=TRAIN_CONFIG["epochs"], help="Training epochs when --train is set")
    parser.add_argument("--lr", type=float, default=TRAIN_CONFIG["learning_rate"], help="Initial learning rate when --train is set")
    parser.add_argument("--momentum", type=float, default=TRAIN_CONFIG["momentum"], help="SGD momentum when --train is set")
    parser.add_argument("--w-init", type=float, default=TRAIN_CONFIG["w_init"], help="Weight init std when --train is set without --checkpoint")
    parser.add_argument("--no-shuffle", action="store_true", help="Disable per-epoch shuffling during --train")
    parser.add_argument("--verify", action="store_true", help="Compare Triton output/gradients against NumPy reference")
    parser.add_argument("--tf32", action="store_true", help="Enable TF32 in tl.dot and cuBLAS on Ampere+ GPUs")
    parser.add_argument("--fast-exp", action="store_true", help="Use hardware exp2(x * log2e) instead of exp(x)")
    parser.add_argument("--no-store-probs", action="store_true", help="Skip writing softmax probabilities to HBM and skip unmasked slots")
    parser.add_argument("--cuda-graph", action="store_true", help="Capture and replay multi-batch CUDA Graphs via CUDA Driver API")
    parser.add_argument("--graph-steps", type=int, default=50, help="Batches unrolled per CUDA Graph launch when --cuda-graph is set")
    parser.add_argument("--do-bench", action="store_true", help="Report steady-state single-batch GPU latency via PyCUDA events")
    parser.add_argument("--runs", type=int, default=10, help="Number of timed inference passes (ignored when --train is set)")
    args = parser.parse_args()

    if args.synthetic:
        data, synth_trained = make_synthetic_data(vocab_size=args.vocab_size)
        if args.train:
            trained = Model.init_random_weights(
                len(data["vocab"]),
                TRAIN_CONFIG["embedding_dim"],
                TRAIN_CONFIG["hidden_dim"],
                data["train_inputs"].shape[1],
                w_init=args.w_init,
                seed=1,
            )
        else:
            trained = synth_trained
    else:
        with open(resolve_path(args.data), "rb") as f:
            data = pickle.load(f)
        if args.checkpoint is not None:
            with open(resolve_path(args.checkpoint), "rb") as f:
                trained = pickle.load(f)
        elif args.train:
            trained = Model.init_random_weights(
                len(data["vocab"]),
                TRAIN_CONFIG["embedding_dim"],
                TRAIN_CONFIG["hidden_dim"],
                data["train_inputs"].shape[1],
                w_init=args.w_init,
                seed=1,
            )
        else:
            with open(resolve_path("partially_trained.pk"), "rb") as f:
                trained = pickle.load(f)

    ensure_cuda()
    data_inputs_np = np.ascontiguousarray(data["train_inputs"], dtype=np.int32)
    data_inputs = None
    model = None
    graph_runner = None
    try:
        data_inputs = to_device(data_inputs_np, np.int32)
        model = Model(
            trained=trained,
            batch_size=args.batch_size,
            vocab_size=len(data["vocab"]),
            embedding_dim=TRAIN_CONFIG["embedding_dim"],
            hidden_dim=TRAIN_CONFIG["hidden_dim"],
            context_length=data_inputs_np.shape[1],
            use_tf32=args.tf32,
            store_probs=not args.no_store_probs,
            fast_exp=args.fast_exp,
        )

        # Warm up Triton autotuning/compilation with a dedicated accumulator.
        _ = inference(model, data_inputs, seed=0, num_batches=1)
        if args.verify:
            verify(model, data_inputs_np)
            if args.train:
                verify_training(model, data_inputs_np, lr=args.lr, momentum=args.momentum)

        tb = TrainBuffers(model) if args.train else None
        graph_runner = (
            CUDAGraphRunner(
                model,
                graph_steps=args.graph_steps,
                train=args.train,
                momentum=args.momentum,
                train_buffers=tb,
            )
            if args.cuda_graph
            else None
        )
        if args.verify and graph_runner is not None:
            total_batches = data_inputs.shape[0] // model.batch_size
            check_batches = min(total_batches, args.graph_steps + 5)
            if args.train:
                assert tb is not None
                tb.zero_velocities()
                eager_loss = train_epoch(
                    model, data_inputs, tb, lr=args.lr, momentum=args.momentum, seed=42, num_batches=check_batches
                )
                eager_w = model.hid_to_out_weights.get()
                model.restore_weights_from_host()
                tb.zero_velocities()
                graph_loss = graph_runner.run_epoch(
                    data_inputs, seed=42, num_batches=check_batches, lr=args.lr
                )
                graph_w = model.hid_to_out_weights.get()
                model.restore_weights_from_host()
                tb.zero_velocities()
                atol = 5e-3 if (model.use_tf32 or model.fast_exp) else 1e-4
                assert np.isclose(graph_loss, eager_loss, atol=atol, rtol=atol)
                assert np.allclose(graph_w, eager_w, atol=atol, rtol=atol)
                print(
                    f"Verify training (CUDA Graph, {check_batches} batches): "
                    f"eager = {eager_loss:.6f}, graph = {graph_loss:.6f}"
                )
            else:
                eager_loss = inference(model, data_inputs, seed=42, num_batches=check_batches)
                graph_loss = graph_runner.run_epoch(data_inputs, seed=42, num_batches=check_batches)
                graph_diff = abs(graph_loss - eager_loss)
                print(
                    f"Verify (CUDA Graph, {check_batches} batches): "
                    f"eager = {eager_loss:.6f}, graph = {graph_loss:.6f}, |diff| = {graph_diff:.3e}"
                )
                assert np.isclose(graph_loss, eager_loss, atol=1e-4, rtol=1e-4), (
                    f"CUDA Graph mismatch: diff {graph_diff}"
                )

        if args.do_bench:
            batch_np = np.ascontiguousarray(data_inputs_np[: model.batch_size], dtype=np.int32)
            mask = model.sample_input_mask(batch_np.shape[0], rng=np.random.default_rng(0))
            input_gpu = to_device(np.where(mask, np.int32(0), batch_np), np.int32)
            target_gpu = to_device(np.where(mask, batch_np, np.int32(0)), np.int32)
            bench_hidden = empty_device((model.batch_size, model.hidden_dim), np.float32)
            bench_logits = empty_device(
                (model.batch_size, model.context_length * model.vocab_size), np.float32
            )
            bench_probs = (
                empty_device(
                    (model.batch_size, model.context_length, model.vocab_size), np.float32
                )
                if model.store_probs
                else None
            )
            bench_loss = zeros_device((1,), np.float32)
            if args.train:
                bench_tb = TrainBuffers(model)
                bench_tb.set_lr(0.0)
                ms = pycuda_do_bench(
                    lambda: model.train_step(
                        input_gpu,
                        target_gpu,
                        bench_tb.mask_idx,
                        bench_tb,
                        momentum=args.momentum,
                        loss_acc=bench_loss,
                    )
                )
                del bench_tb
            else:
                ms = pycuda_do_bench(
                    lambda: model.forward_and_loss(
                        input_gpu,
                        target_gpu,
                        out_hidden=bench_hidden,
                        out_logits=bench_logits,
                        out_probs=bench_probs,
                        loss_acc=bench_loss,
                    )
                )
            print(f"Single-batch GPU latency (do_bench): {ms * 1000:.2f} us")
            del batch_np, mask, input_gpu, target_gpu, bench_hidden, bench_logits, bench_probs, bench_loss

        if args.train:
            cuda.Context.synchronize()
            start = time.perf_counter()
            losses = train(
                model,
                data_inputs_np,
                data_inputs,
                epochs=args.epochs,
                base_lr=args.lr,
                momentum=args.momentum,
                shuffle=not args.no_shuffle,
                graph_runner=graph_runner,
                tb=tb,
            )
            cuda.Context.synchronize()
            total_sec = time.perf_counter() - start
            print_best_configs(model.vocab_size)
            mode = f"CUDA Graph ({args.graph_steps} steps/launch)" if graph_runner is not None else "eager"
            print(
                f"Training ({mode}, {args.epochs} epochs) final loss: {losses[-1]:.4f} | "
                f"total time: {total_sec:.4f}s ({total_sec / args.epochs:.4f}s/epoch)"
            )
        else:
            cuda.Context.synchronize()
            start = time.perf_counter()
            train_loss = 0.0
            for run_idx in range(args.runs):
                if graph_runner is not None:
                    train_loss = graph_runner.run_epoch(data_inputs, seed=run_idx + 1)
                else:
                    train_loss = inference(model, data_inputs, seed=run_idx + 1)
            cuda.Context.synchronize()
            end = time.perf_counter()

            print_best_configs(model.vocab_size)
            mode = f"CUDA Graph ({args.graph_steps} steps/launch)" if graph_runner is not None else "eager"
            print(f"Inference CE loss ({mode}): {train_loss:.4f}")
            print(
                f"GPU execution time is {(end - start) / args.runs:.4f} seconds on average of {args.runs} attempts."
            )
    finally:
        if graph_runner is not None:
            graph_runner.close()
        graph_runner = None
        data_inputs = None
        model = None
        cleanup_cuda()


if __name__ == "__main__":
    main()
