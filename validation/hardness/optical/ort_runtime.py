"""Preload this Python environment's ORT DLL before the vendor force loader.

Windows-only adapter for FM SDK 1.3.1.2. No changes to vendor files or
system DLLs. Call before constructing Sensor / ForceBundle.
"""

import ctypes
import hashlib
import importlib.util
import os
from pathlib import Path

_handles = []


def loaded_ort_path():
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetModuleHandleW.argtypes = [ctypes.c_wchar_p]
    kernel.GetModuleHandleW.restype = ctypes.c_void_p
    kernel.GetModuleFileNameW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_uint]
    kernel.GetModuleFileNameW.restype = ctypes.c_uint
    handle = kernel.GetModuleHandleW("onnxruntime.dll")
    if not handle:
        return None
    buf = ctypes.create_unicode_buffer(32768)
    if not kernel.GetModuleFileNameW(handle, buf, len(buf)):
        raise ctypes.WinError(ctypes.get_last_error())
    return Path(buf.value).resolve()


def prepare_force_runtime():
    if os.name != "nt":
        raise RuntimeError("This adapter is validated only on Windows.")
    spec = importlib.util.find_spec("onnxruntime")
    if spec is None or not spec.origin:
        raise RuntimeError("Install the SDK-compatible ONNX Runtime in this Python environment.")
    core = (Path(spec.origin).parent / "capi" / "onnxruntime.dll").resolve()
    if not core.is_file():
        raise FileNotFoundError(core)
    previous = loaded_ort_path()
    if previous is not None and not os.path.samefile(previous, core):
        raise RuntimeError(
            f"A different ORT is already loaded: {previous}. "
            "Restart Python and call prepare_force_runtime() before the SDK."
        )
    # ctypes passes a Unicode filename to Windows, unlike the observed vendor lookup.
    directory_handle = os.add_dll_directory(str(core.parent))
    dll = ctypes.CDLL(str(core))
    _handles.extend([directory_handle, dll])
    get_api_type = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_uint32)
    get_version_type = ctypes.CFUNCTYPE(ctypes.c_char_p)

    class OrtApiBase(ctypes.Structure):
        _fields_ = [("GetApi", get_api_type), ("GetVersionString", get_version_type)]

    dll.OrtGetApiBase.argtypes = []
    dll.OrtGetApiBase.restype = ctypes.POINTER(OrtApiBase)
    base_pointer = dll.OrtGetApiBase()
    if not base_pointer:
        raise RuntimeError("OrtGetApiBase returned null.")
    base = base_pointer.contents
    version = base.GetVersionString().decode("ascii")
    if not base.GetApi(19):
        raise RuntimeError(f"ORT {version} does not provide API 19 required by the force module.")
    actual = loaded_ort_path()
    if actual is None or not os.path.samefile(actual, core):
        raise RuntimeError(f"Unexpected ORT module after preload: {actual}")
    return {
        "ort_version": version,
        "required_api": 19,
        "loaded_dll": str(actual),
        "dll_sha256": hashlib.sha256(core.read_bytes()).hexdigest(),
    }
