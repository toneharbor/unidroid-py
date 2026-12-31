from unidroid._unidroid import (
    Emulator as _RawEmulator,
    CancelToken,
    CrashError,
    JniValue as _JniValue,
    Trace,
    ModuleInfo,
    Mapping,
    Frame,
    ReflectedMember,
    BlockCount,
    CryptoConstant,
    Checkpoint,
    Snapshot,
    Diff,
    Change,
    Allocation,
    HeapObject,
    Field,
    Target,
    Referrer,
    ApkInfo,
    LibraryInfo,
    Probe,
    ProbedCall,
    Policy,
)

from unidroid.helpers import (
    DefaultHandler,
    ImportCall,
    JniCall,
    JniHandler,
    JniOp,
    JniTypeCode,
    SimpleHandler,
    StopCall,
    default_value,
    _wrap_handler,
)

_HANDLER_METHODS = frozenset({
    "call_function_with",
    "call_jni_onload",
    "call_static_jni_method",
    "call_jni_method",
    "run_constructors",
})


class Emulator:
    """Pythonic wrapper around the Rust Emulator.

    Automatically wraps ``JniHandler`` subclass instances so you can
    pass them directly without calling ``_wrap_handler`` yourself.

    Extra constructor keywords:

    ``system_properties={"ro.build.version.sdk": "34", ...}``
        Batch-write guest system properties. Overrides ``sdk_version`` for
        the same key.

    ``on_event=callback``
        Receive a dict per core event (``kind`` is the event name, see
        ``Emulator.on_event`` docs in Rust). Exceptions raised in the
        callback are collected into ``take_jni_errors()`` instead of
        breaking guest execution. Constructor-only: core registers it on
        the builder.

    ``statfs={"/sdcard": {"f_blocks": 120000000}}``
        Override guest ``statfs`` results per path prefix. Longest prefix wins;
        omitted fields keep that prefix's built-in default. Valid fields:
        ``f_type``, ``f_bsize``, ``f_blocks``, ``f_bfree``, ``f_bavail``,
        ``f_files``, ``f_ffree``, ``f_fsid`` (sequence of 2 ints),
        ``f_namelen``, ``f_frsize``, ``f_flags`` -- all non-negative ints except
        ``f_fsid``. Note that ``fstatfs`` is always matched against ``"/data"``
        in core (it does not resolve the fd path), so only a ``"/data"``
        override affects it.

    ``policy=Policy.load(path)``
        JSON rule responses. Rules take precedence over the Python handler;
        unmatched calls fall back to it. The four ``call_*`` methods plus
        ``run_constructors`` apply it automatically.

    Two extra constructor keywords guard against a guest that spins forever:

    ``instruction_budget=N``
        Fail the call with ``RuntimeError`` after ``N`` guest instructions.
        ``None`` / ``0`` means unlimited. The emulator is reusable afterwards.

    ``cancel_token=token``
        Interrupt a running call from another thread via ``token.cancel()``.
        The flag is sticky: later calls fail until ``token.reset()``.
        Keep a reference to the token, otherwise you can never cancel.

    All other attributes and methods are delegated to the underlying
    Rust ``Emulator`` instance.
    """

    def __init__(self, *args, **kwargs):
        self._emu = _RawEmulator(*args, **kwargs)

    def __getattr__(self, name):
        if name == "_emu":
            raise AttributeError("_emu not initialized")
        attr = getattr(self._emu, name)
        if name in _HANDLER_METHODS and callable(attr):
            def _auto_wrap_handler(*a, **kw):
                if "handler" in kw:
                    kw["handler"] = _wrap_handler(kw["handler"])
                elif a:
                    a = a[:-1] + (_wrap_handler(a[-1]),)
                return attr(*a, **kw)
            _auto_wrap_handler.__name__ = name
            _auto_wrap_handler.__qualname__ = f"Emulator.{name}"
            return _auto_wrap_handler
        return attr

    @property
    def process_name(self):
        return self._emu.process_name

    def take_jni_errors(self):
        return self._emu.take_jni_errors()


JniValue = _JniValue

__all__ = [
    "Allocation",
    "ApkInfo",
    "BlockCount",
    "CancelToken",
    "Change",
    "Checkpoint",
    "CrashError",
    "CryptoConstant",
    "DefaultHandler",
    "Diff",
    "Emulator",
    "Field",
    "Frame",
    "HeapObject",
    "ImportCall",
    "JniCall",
    "JniHandler",
    "JniOp",
    "JniTypeCode",
    "JniValue",
    "LibraryInfo",
    "Mapping",
    "ModuleInfo",
    "Policy",
    "Probe",
    "ProbedCall",
    "ReflectedMember",
    "Referrer",
    "SimpleHandler",
    "Snapshot",
    "StopCall",
    "Target",
    "Trace",
    "default_value",
]