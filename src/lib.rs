//! Python bindings for `unidroid`.
//!
//! # Threading model
//!
//! `Emulator` instances are **not safe for concurrent use**. All method
//! calls on a single `Emulator` instance must be serialized across Python
//! threads. The binding enforces this at runtime via an internal busy flag:
//! if a second thread enters while another is inside a long-running method
//! (e.g. `call_function`, `load_library`), a `RuntimeError` is raised.
//!
//! Long-running methods release the GIL during execution, but the
//! `Emulator` remains exclusively borrowed until the call returns.
//! User-supplied JNI handlers may call back into Python while holding this
//! borrow.
//!
//! # Re-entry from JNI handlers
//!
//! Inside a JNI handler callback (same thread, same instance) the binding
//! reuses the `&mut Emulator` that core handed in, so `emu.string(handle)`,
//! `emu.new_string(value)`, `emu.maps()`, `emu.read_bytes()` etc. work instead
//! of failing with "Emulator is busy".
//!
//! Guest execution is the one thing still blocked: `call_function`,
//! `call_static_jni_method`, `call_jni_method`, `load_library`,
//! `run_constructors` keep failing with "already executing", because
//! re-entering the interpreter in the middle of a translated block is not
//! supported. Read-only methods that release the GIL internally
//! (`find_symbol`, `coverage`, `search`, `crypto_constants`) also keep failing,
//! since they take the same exclusive path as guest execution.
//!
//! Mutating calls from inside a handler run against a live guest execution.
//! Prefer reads there: `write_code`, `free`/`release`, `rewind`,
//! `reset_heap`, `set_trace` and breakpoint/watchpoint edits can invalidate
//! state the executing block depends on.
//!
//! Re-entry is recognised per instance: a handler may also touch a *different*
//! `Emulator`, which goes through the normal busy flag. That nests interpreter
//! state and should be avoided even when the other instance happens to be idle.
//!
//! # Cancellation
//!
//! `CancelToken` is the one object that is safe to use from a second thread
//! while a call is in flight. It never touches the `Emulator` (so it is not
//! blocked by the busy flag): it only flips an `Arc<AtomicBool>` that the
//! guest reads between basic blocks. Long-running methods release the GIL,
//! which is what lets the cancelling thread run at all.
//!
//! Two independent escape hatches exist for a spinning guest:
//!
//! * `Emulator(instruction_budget=N)` fails the call after `N` guest
//!   instructions. Reusable afterwards, no reset needed.
//! * `Emulator(cancel_token=token)` plus `token.cancel()` from another thread.
//!   The flag is sticky: every later call fails until `token.reset()`.

use pyo3::create_exception;
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::cell::{Cell, UnsafeCell};
use std::marker::PhantomData;
use std::ops::{Deref, DerefMut};
use std::panic::{self, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use unidroid_core::{
    Allocation, Change, Checkpoint, Crash, Diff, Emulator, Event, Field, Handle, HeapObject,
    ImportCall, JniCall, JniHandler, JniValue, LibraryInfo, Mapping, Module, ModuleInfo, Policy,
    PrimitiveType, Probe, Referrer, ReflectedMemberKind, Resume, Snapshot as CoreSnapshot, StatFs,
    Stop, StopReason, Target, Trace, Tracepoint, Watch, WatchAction,
};

macro_rules! wrap_result {
    ($expr:expr) => {
        match $expr {
            Ok(value) => Ok(value),
            Err(error) => Err(to_py_err(error)),
        }
    };
}

fn py_to_jni_value(type_code: u8, obj: &Bound<'_, PyAny>) -> PyResult<JniValue> {
    match type_code {
        b'L' | b'[' => obj.extract::<u64>().map(|v| JniValue::Object(Handle(v))),
        b'Z' => obj.extract::<bool>().map(JniValue::Boolean),
        b'B' => obj.extract::<i8>().map(JniValue::Byte),
        b'C' => obj.extract::<u16>().map(JniValue::Char),
        b'S' => obj.extract::<i16>().map(JniValue::Short),
        b'I' => obj.extract::<i32>().map(JniValue::Int),
        b'J' => obj.extract::<i64>().map(JniValue::Long),
        b'F' => obj.extract::<f32>().map(JniValue::Float),
        b'D' => obj.extract::<f64>().map(JniValue::Double),
        b'V' => Ok(JniValue::Void),
        _ => Err(PyRuntimeError::new_err(format!(
            "unknown JNI type code: '{}'",
            char::from(type_code)
        ))),
    }
    .map_err(|e| {
        if e.is_instance_of::<PyRuntimeError>(obj.py()) {
            e
        } else {
            PyRuntimeError::new_err(format!(
                "cannot convert Python value to JniValue for type '{}': {:?}",
                char::from(type_code),
                e
            ))
        }
    })
}

create_exception!(_unidroid, CrashError, PyRuntimeError);

/// 绑定层统一错误：普通错误保留字符串，崩溃结构体保留全部机器可读字段。
///
/// `CrashInfo` 装箱是为了把 `Result<_, CoreError>` 的 `Err` 变体压小，
/// 避免 `clippy::result_large_err` 在每个 `py.detach` 闭包上报警。
enum CoreError {
    Message(String),
    Crash(Box<CrashInfo>),
}

struct CrashInfo {
    message: String,
    thread: u32,
    registers: Vec<(&'static str, u64)>,
    backtrace: Vec<unidroid_core::Frame>,
    stack: Vec<(u64, u64)>,
    jni: Vec<String>,
}

impl CoreError {
    fn from_error(error: Box<dyn std::error::Error>) -> Self {
        match error.downcast::<Crash>() {
            Ok(crash) => CoreError::Crash(Box::new(CrashInfo {
                message: crash.message,
                thread: crash.thread,
                registers: crash.registers,
                backtrace: crash.backtrace,
                stack: crash.stack,
                jni: crash.jni,
            })),
            Err(error) => CoreError::Message(error.to_string()),
        }
    }

    fn to_py_err(&self, py: Python<'_>) -> PyErr {
        match self {
            CoreError::Message(message) => PyRuntimeError::new_err(message.clone()),
            CoreError::Crash(info) => crash_error(py, info),
        }
    }

    fn to_py_err_attach(&self) -> PyErr {
        Python::attach(|py| self.to_py_err(py))
    }
}

/// 构造带属性的 `CrashError`。属性：
///
/// * `message: str`
/// * `thread: int`
/// * `registers: list[tuple[str, int]]`
/// * `backtrace: list[tuple[int, str, str | None]]`
/// * `stack: list[tuple[int, int]]`
/// * `jni: list[str]`
fn crash_error(py: Python<'_>, info: &CrashInfo) -> PyErr {
    let err = CrashError::new_err(info.message.clone());
    let value = err.value(py);
    let registers: Vec<(String, u64)> = info
        .registers
        .iter()
        .map(|(name, value)| (name.to_string(), *value))
        .collect();
    let backtrace: Vec<(u64, String, Option<String>)> = info
        .backtrace
        .iter()
        .map(|frame| (frame.address, frame.location.clone(), frame.symbol.clone()))
        .collect();
    let _ = value.setattr("message", info.message.clone());
    let _ = value.setattr("thread", info.thread);
    let _ = value.setattr("registers", registers);
    let _ = value.setattr("backtrace", backtrace);
    let _ = value.setattr("stack", info.stack.clone());
    let _ = value.setattr("jni", info.jni.clone());
    err
}

fn to_py_err(error: Box<dyn std::error::Error>) -> PyErr {
    CoreError::from_error(error).to_py_err_attach()
}

fn statfs_from_dict(prefix: &str, fields: &Bound<'_, PyDict>) -> PyResult<StatFs> {
    let mut value = StatFs::for_path(prefix);
    for (key, item) in fields.iter() {
        let key = key.extract::<String>().map_err(|_| {
            PyRuntimeError::new_err(format!("statfs['{prefix}'] field names must be str"))
        })?;
        let number = |item: &Bound<'_, PyAny>| -> PyResult<u64> {
            item.extract::<u64>().map_err(|_| {
                PyRuntimeError::new_err(format!(
                    "statfs['{prefix}']['{key}'] must be a non-negative int that fits in u64"
                ))
            })
        };
        match key.as_str() {
            "f_type" => value.f_type = number(&item)?,
            "f_bsize" => value.f_bsize = number(&item)?,
            "f_blocks" => value.f_blocks = number(&item)?,
            "f_bfree" => value.f_bfree = number(&item)?,
            "f_bavail" => value.f_bavail = number(&item)?,
            "f_files" => value.f_files = number(&item)?,
            "f_ffree" => value.f_ffree = number(&item)?,
            "f_fsid" => {
                let words = item.extract::<Vec<u32>>().map_err(|_| {
                    PyRuntimeError::new_err(format!(
                        "statfs['{prefix}']['f_fsid'] must be a sequence of exactly 2 u32 ints"
                    ))
                })?;
                if words.len() != 2 {
                    return Err(PyRuntimeError::new_err(format!(
                        "statfs['{prefix}']['f_fsid'] must hold exactly 2 ints, got {}",
                        words.len()
                    )));
                }
                value.f_fsid = [words[0], words[1]];
            }
            "f_namelen" => value.f_namelen = number(&item)?,
            "f_frsize" => value.f_frsize = number(&item)?,
            "f_flags" => value.f_flags = number(&item)?,
            _ => {
                return Err(PyRuntimeError::new_err(format!(
                    "statfs['{prefix}'] has unknown field '{key}'; valid fields: f_type, f_bsize, \
                     f_blocks, f_bfree, f_bavail, f_files, f_ffree, f_fsid, f_namelen, f_frsize, \
                     f_flags"
                )));
            }
        }
    }
    Ok(value)
}

fn to_panic_err(panic: Box<dyn std::any::Any + Send>) -> PyErr {
    let msg = if let Some(s) = panic.downcast_ref::<&str>() {
        s.to_string()
    } else if let Some(s) = panic.downcast_ref::<String>() {
        s.clone()
    } else {
        "Rust panic".into()
    };
    PyRuntimeError::new_err(format!("unidroid panic: {msg}"))
}

fn catch_unwind<F, R>(f: F) -> PyResult<R>
where
    F: FnOnce() -> PyResult<R> + panic::UnwindSafe,
{
    match panic::catch_unwind(f) {
        Ok(result) => result,
        Err(panic) => Err(to_panic_err(panic)),
    }
}

/// 取消令牌。故意独立于 `PyEmulator` 的 busy 锁：`call_function` 执行期间
/// `busy` 恒为 true，任何经过 `try_lock_emu`/`enter_detach` 的方法都会返回
/// "already executing"，所以取消入口不能走那条路径。令牌只读写一个
/// `Arc<AtomicBool>`，core 在每个基本块边界读取它，调用方线程不碰 CPU。
///
/// 用法：先创建令牌并保留引用，再把它交给 `Emulator(cancel_token=tok)`，
/// 然后从另一个线程调用 `tok.cancel()`。
///
/// * 同一个令牌可以交给多个 `Emulator`，此时它就是一个全局急停开关。
/// * 令牌必须被 Python 侧持有；`Emulator(cancel_token=CancelToken())` 这种
///   写法会让句柄立刻丢失，之后就再也取消不了。
/// * 配置了令牌就会在 core 里安装逐基本块的 hook，即使从未取消也有额外开销。
#[pyclass(name = "CancelToken")]
struct PyCancelToken {
    flag: Arc<AtomicBool>,
}

#[pymethods]
impl PyCancelToken {
    #[new]
    fn new() -> Self {
        PyCancelToken {
            flag: Arc::new(AtomicBool::new(false)),
        }
    }

    /// 置位取消标志；正在执行的 guest 调用会在下一个基本块边界返回错误。
    ///
    /// 标志是粘性的：置位后所有后续调用都会立刻失败，直到 `reset()`。
    fn cancel(&self) {
        self.flag.store(true, Ordering::Relaxed);
    }

    fn is_cancelled(&self) -> bool {
        self.flag.load(Ordering::Relaxed)
    }

    /// 复位标志，以便同一个令牌在后续调用中复用。
    fn reset(&self) {
        self.flag.store(false, Ordering::Relaxed);
    }

    fn __repr__(&self) -> String {
        format!("CancelToken(cancelled={})", self.is_cancelled())
    }
}

/// 模拟器实例。
///
/// 构造参数（仅列新增项，其余见 `__text_signature__`）：
///
/// * `system_properties`：`dict[str, str]`，逐条写入 guest 的
///   `ro.*`/`persist.*` 系统属性；与 `sdk_version` 同时给出时 dict 覆盖前者。
/// * `on_event`：callable，接收单个 dict 参数。事件类型见模块文档，
///   回调异常会被记入 `take_jni_errors()`，不会中断 guest 执行。
///   只能在构造时设置（core 的 `on_event` 是 builder 参数）。
/// * `policy`：`Policy` 实例，JSON 规则应答。命中规则时优先于 Python handler，
///   未命中再落回 handler。四个 `call_*` 与 `run_constructors` 自动套用。
/// * `instruction_budget`：每次顶层 guest 调用的指令预算。超出时抛
///   RuntimeError；下一次调用会自动重置预算，不需要手动复位。
///   `None` 与 `0` 都表示不设限（默认）。非零值会安装逐基本块的 hook。
/// * `cancel_token`：`CancelToken` 实例，用于从另一个线程中断正在执行的
///   guest 调用。置位后是粘性的，需要 `token.reset()` 才能继续使用。
#[pyclass(name = "Emulator")]
struct PyEmulator {
    emu: UnsafeCell<Emulator>,
    process_name: String,
    busy: AtomicBool,
    // JNI 回调与 `on_event` 回调的 Python 异常统一记入此队列，
    // 可通过 `take_jni_errors` 取出。用 `Arc` 是为了让构造期注册的事件闭包也能写入。
    last_errors: Arc<Mutex<Vec<String>>>,
    // 构造时传入的 `policy=`，四个 `call_*` 与 `run_constructors` 在 core 调用外层自动套 PolicyHandler。
    policy: Option<Arc<Mutex<Policy>>>,
}

unsafe impl Send for PyEmulator {}
unsafe impl Sync for PyEmulator {}

/// RAII 独占 guard。构造时通过 `compare_exchange` 原子占用 `busy`，
/// Drop 时释放。这消除了 `emu()`/`emu_mut()` 的 check-then-act 竞态窗口。
///
/// 当 `override_ptr` 为 `Some` 时表示这是 JNI 回调窗口内的重入访问，
/// 直接复用 core 已经递过来的 `&mut Emulator`，既不占用也不释放 `busy`。
struct EmuGuard<'a> {
    owner: &'a PyEmulator,
    override_ptr: Option<usize>,
    _not_send: PhantomData<*mut ()>,
}

impl<'a> Drop for EmuGuard<'a> {
    fn drop(&mut self) {
        if self.override_ptr.is_none() {
            self.owner.busy.store(false, Ordering::Release);
        }
    }
}

impl<'a> Deref for EmuGuard<'a> {
    type Target = Emulator;
    fn deref(&self) -> &Emulator {
        match self.override_ptr {
            Some(ptr) => unsafe { &*(ptr as *const Emulator) },
            None => unsafe { &*self.owner.emu.get() },
        }
    }
}

impl<'a> DerefMut for EmuGuard<'a> {
    fn deref_mut(&mut self) -> &mut Emulator {
        match self.override_ptr {
            Some(ptr) => unsafe { &mut *(ptr as *mut Emulator) },
            None => unsafe { &mut *self.owner.emu.get() },
        }
    }
}

thread_local! {
    /// 当前线程正处在某个 `PyEmulator` 的 JNI 回调窗口内时，存放 core 递进来的
    /// `&mut Emulator` 地址。`try_lock_emu` 命中它即走重入路径。
    static CALLBACK_EMU: Cell<Option<usize>> = const { Cell::new(None) };
}

/// 回调窗口作用域。进入时把 `&mut Emulator` 地址写进 thread-local，
/// 退出时恢复上一个值（支持嵌套回调）。
struct CallbackEmuScope(Option<usize>);

impl CallbackEmuScope {
    fn enter(emu: &mut Emulator) -> Self {
        Self::enter_ptr(emu as *mut Emulator as usize)
    }

    fn enter_ptr(ptr: usize) -> Self {
        let prev = CALLBACK_EMU.with(|slot| slot.replace(Some(ptr)));
        CallbackEmuScope(prev)
    }
}

impl Drop for CallbackEmuScope {
    fn drop(&mut self) {
        CALLBACK_EMU.with(|slot| slot.set(self.0));
    }
}

impl PyEmulator {
    fn try_lock_emu(&self) -> Result<EmuGuard<'_>, &'static str> {
        // 同线程回调重入 —— core 已经借出了 `&mut Emulator`，这里直接复用，
        // 不再抢 busy（否则必然撞上外层 call_function/call_static_jni_method 的占用）。
        let self_ptr = self.ptr_usize();
        if let Some(callback_ptr) = CALLBACK_EMU.with(|slot| slot.get()) {
            if callback_ptr == self_ptr {
                return Ok(EmuGuard {
                    owner: self,
                    override_ptr: Some(callback_ptr),
                    _not_send: PhantomData,
                });
            }
        }
        if self
            .busy
            .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
            .is_err()
        {
            return Err("Emulator is busy; concurrent access is not allowed");
        }
        Ok(EmuGuard {
            owner: self,
            override_ptr: None,
            _not_send: PhantomData,
        })
    }

    fn lock_emu(&self) -> PyResult<EmuGuard<'_>> {
        self.try_lock_emu().map_err(PyRuntimeError::new_err)
    }

    fn emu(&self) -> PyResult<EmuGuard<'_>> {
        self.lock_emu()
    }

    fn emu_mut(&self) -> PyResult<EmuGuard<'_>> {
        self.lock_emu()
    }

    fn ptr_usize(&self) -> usize {
        self.emu.get() as usize
    }

    /// RAII guard for `py.detach` path. Same atomic logic as `EmuGuard`,
    /// but named separately to make the two access patterns distinct at the type level.
    fn enter_detach(&self) -> PyResult<DetachGuard<'_>> {
        if self
            .busy
            .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
            .is_err()
        {
            return Err(PyRuntimeError::new_err(
                "Emulator is already executing (in another thread, or re-entrantly from a JNI handler); concurrent access is not allowed",
            ));
        }
        Ok(DetachGuard {
            owner: self,
            _not_send: PhantomData,
        })
    }
}

struct DetachGuard<'a> {
    owner: &'a PyEmulator,
    _not_send: PhantomData<*mut ()>,
}

impl<'a> Drop for DetachGuard<'a> {
    fn drop(&mut self) {
        self.owner.busy.store(false, Ordering::Release);
    }
}

#[pymethods]
impl PyEmulator {
    /// 创建模拟器。
    ///
    /// Args:
    ///     system_properties (dict[str, str] | None): 批量写入 guest 系统属性，
    ///         例如 `{"ro.build.version.sdk": "34", "ro.product.model": "Pixel"}`。
    ///         与 `sdk_version` 同时给出时，dict 里的值覆盖前者。
    ///     on_event (callable | None): 事件回调，接收一个 dict 参数。事件类型见
    ///         `Emulator` 类文档。回调里的异常不会中断 guest 执行，而是记入
    ///         `take_jni_errors()`。只能在构造时设置。
    ///     policy (Policy | None): JSON 规则应答。命中规则优先于 Python handler，
    ///         未命中再落回 handler。四个 `call_*` 与 `run_constructors` 自动套用。
    ///     instruction_budget (int | None): 每次顶层 guest 调用的指令预算。
    ///         超出时抛 RuntimeError，并在下一次调用时自动重置（不需要手动
    ///         复位）。`None` 和 `0` 都表示不设限，默认就是不设限。
    ///         非零值会安装逐基本块的 hook，有额外开销。
    ///     cancel_token (CancelToken | None): 跨线程取消句柄，见 `CancelToken`。
    ///         置位后是粘性的，需要 `token.reset()` 才能继续使用。
    ///     statfs (dict[str, dict[str, int | sequence[int]]] | None): 按路径前缀
    ///         覆盖 guest `statfs` 的返回值，例如
    ///         `{"/sdcard": {"f_blocks": 120000000, "f_bfree": 40000000}}`。
    ///         最长前缀匹配，未命中的路径沿用内置 profile；dict 里缺省的字段
    ///         也沿用该前缀的内置默认值。可用字段：`f_type`、`f_bsize`、
    ///         `f_blocks`、`f_bfree`、`f_bavail`、`f_files`、`f_ffree`、
    ///         `f_fsid`（长度为 2 的整数序列）、`f_namelen`、`f_frsize`、`f_flags`；
    ///         除 `f_fsid` 外均为非负 int，超出 u64 或未知字段会抛 `RuntimeError`。
    ///         注意：`fstatfs` 在 core 里固定按 `"/data"` 匹配（它不解析 fd 路径），
    ///         因此只有 `"/data"` 前缀的覆盖对 `fstatfs` 生效。
    #[new]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (rootfs=None, apk=None, process_name=None, sdk_version=None, threads=true, translation_cache_size=None, fixed_clock=None, random_seed=None, instruction_budget=None, cancel_token=None, system_properties=None, on_event=None, policy=None, statfs=None))]
    fn new(
        rootfs: Option<&str>,
        apk: Option<&str>,
        process_name: Option<&str>,
        sdk_version: Option<&str>,
        threads: bool,
        translation_cache_size: Option<u32>,
        fixed_clock: Option<i64>,
        random_seed: Option<u64>,
        instruction_budget: Option<u64>,
        cancel_token: Option<PyRef<'_, PyCancelToken>>,
        system_properties: Option<&Bound<'_, PyDict>>,
        on_event: Option<Py<PyAny>>,
        policy: Option<PyRef<'_, PyPolicy>>,
        statfs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        catch_unwind(AssertUnwindSafe(|| {
            let mut builder = Emulator::builder();
            if let Some(rootfs) = rootfs {
                builder = builder.rootfs(rootfs);
            }
            if let Some(apk) = apk {
                builder = builder.apk(apk);
            }
            let pname = process_name.unwrap_or("").to_string();
            if let Some(pn) = process_name {
                builder = builder.process_name(pn);
            }
            if let Some(sdk) = sdk_version {
                builder = builder.system_property("ro.build.version.sdk", sdk);
            }
            if let Some(properties) = system_properties {
                for (key, value) in properties.iter() {
                    let key = key.extract::<String>().map_err(|_| {
                        PyRuntimeError::new_err("system_properties keys must be str")
                    })?;
                    let value = value.extract::<String>().map_err(|_| {
                        PyRuntimeError::new_err(format!("system_properties['{key}'] must be str"))
                    })?;
                    builder = builder.system_property(key, value);
                }
            }
            if let Some(statfs) = statfs {
                for (prefix, fields) in statfs.iter() {
                    let prefix = prefix.extract::<String>().map_err(|_| {
                        PyRuntimeError::new_err("statfs keys must be str path prefixes")
                    })?;
                    let fields = fields.cast::<PyDict>().map_err(|_| {
                        PyRuntimeError::new_err(format!("statfs['{prefix}'] must be a dict"))
                    })?;
                    builder = builder.statfs(prefix.as_str(), statfs_from_dict(&prefix, fields)?);
                }
            }
            let errors = Arc::new(Mutex::new(Vec::new()));
            if let Some(callback) = on_event {
                builder = builder.on_event(make_event_callback(callback, Arc::clone(&errors)));
            }
            builder = builder.threads(threads);
            if let Some(size) = translation_cache_size {
                builder = builder.translation_cache_size(size);
            }
            if let Some(clock) = fixed_clock {
                builder = builder.fixed_clock(clock);
            }
            if let Some(seed) = random_seed {
                builder = builder.random_seed(seed);
            }
            if let Some(budget) = instruction_budget {
                builder = builder.instruction_budget(budget);
            }
            if let Some(token) = cancel_token {
                builder = builder.cancel_flag(Arc::clone(&token.flag));
            }
            let emu = wrap_result!(builder.build())?;
            Ok(PyEmulator {
                emu: UnsafeCell::new(emu),
                process_name: pname,
                busy: AtomicBool::new(false),
                last_errors: errors,
                policy: policy.map(|p| Arc::new(Mutex::new(p.0.clone()))),
            })
        }))
    }

    #[getter]
    fn process_name(&self) -> &str {
        &self.process_name
    }

    /// 获取并清空累积的 JNI 回调错误。
    fn take_jni_errors(&self) -> Vec<String> {
        let mut g = self.last_errors.lock().unwrap_or_else(|p| p.into_inner());
        std::mem::take(&mut *g)
    }

    fn load_library(&self, py: Python<'_>, path: String) -> PyResult<usize> {
        let _guard = self.enter_detach()?;
        let ptr = self.ptr_usize();
        catch_unwind(AssertUnwindSafe(|| {
            let result: Result<usize, CoreError> = py.detach(move || {
                let emu = unsafe { &mut *(ptr as *mut Emulator) };
                emu.load_library(&path)
                    .map(|m| m.0)
                    .map_err(CoreError::from_error)
            });
            result.map_err(|e| e.to_py_err(py))
        }))
    }

    fn load_library_without_constructors(&self, py: Python<'_>, path: String) -> PyResult<usize> {
        let _guard = self.enter_detach()?;
        let ptr = self.ptr_usize();
        catch_unwind(AssertUnwindSafe(|| {
            let result: Result<usize, CoreError> = py.detach(move || {
                let emu = unsafe { &mut *(ptr as *mut Emulator) };
                emu.load_library_without_constructors(&path)
                    .map(|m| m.0)
                    .map_err(CoreError::from_error)
            });
            result.map_err(|e| e.to_py_err(py))
        }))
    }

    fn load_apk_library(&self, py: Python<'_>, name: String) -> PyResult<usize> {
        let _guard = self.enter_detach()?;
        let ptr = self.ptr_usize();
        catch_unwind(AssertUnwindSafe(|| {
            let result: Result<usize, CoreError> = py.detach(move || {
                let emu = unsafe { &mut *(ptr as *mut Emulator) };
                emu.load_apk_library(&name)
                    .map(|m| m.0)
                    .map_err(CoreError::from_error)
            });
            result.map_err(|e| e.to_py_err(py))
        }))
    }

    fn load_apk_library_without_constructors(
        &self,
        py: Python<'_>,
        name: String,
    ) -> PyResult<usize> {
        let _guard = self.enter_detach()?;
        let ptr = self.ptr_usize();
        catch_unwind(AssertUnwindSafe(|| {
            let result: Result<usize, CoreError> = py.detach(move || {
                let emu = unsafe { &mut *(ptr as *mut Emulator) };
                emu.load_apk_library_without_constructors(&name)
                    .map(|m| m.0)
                    .map_err(CoreError::from_error)
            });
            result.map_err(|e| e.to_py_err(py))
        }))
    }

    fn find_symbol(&self, py: Python<'_>, module: usize, name: String) -> PyResult<u64> {
        let _guard = self.enter_detach()?;
        let ptr = self.ptr_usize();
        catch_unwind(AssertUnwindSafe(|| {
            let result: Result<u64, CoreError> = py.detach(move || {
                let emu = unsafe { &*(ptr as *const Emulator) };
                emu.find_symbol(Module(module), &name)
                    .map_err(CoreError::from_error)
            });
            result.map_err(|e| e.to_py_err(py))
        }))
    }

    fn symbol_alias(&self, name: &str, target: &str) -> PyResult<()> {
        self.emu_mut()?.symbol_alias(name, target);
        Ok(())
    }

    fn hook_import(&self, py: Python<'_>, name: String) -> PyResult<()> {
        let _guard = self.enter_detach()?;
        let ptr = self.ptr_usize();
        catch_unwind(AssertUnwindSafe(|| {
            let result: Result<(), CoreError> = py.detach(move || {
                let emu = unsafe { &mut *(ptr as *mut Emulator) };
                emu.hook_import(&name).map_err(CoreError::from_error)
            });
            result.map_err(|e| e.to_py_err(py))
        }))
    }

    fn call_function(&self, py: Python<'_>, function: u64, args: Vec<u64>) -> PyResult<u64> {
        let _guard = self.enter_detach()?;
        let ptr = self.ptr_usize();
        catch_unwind(AssertUnwindSafe(|| {
            let result: Result<u64, CoreError> = py.detach(move || {
                let emu = unsafe { &mut *(ptr as *mut Emulator) };
                emu.call_function(function, &args)
                    .map_err(CoreError::from_error)
            });
            result.map_err(|e| e.to_py_err(py))
        }))
    }

    fn call_function_with(
        slf: &Bound<'_, Self>,
        py: Python<'_>,
        function: u64,
        args: Vec<u64>,
        handler: Py<PyAny>,
    ) -> PyResult<u64> {
        let guard_holder = slf.borrow();
        let _guard = guard_holder.enter_detach()?;
        let ptr = guard_holder.ptr_usize();
        let self_ref = slf.clone().unbind();
        let policy = guard_holder.policy.clone();
        catch_unwind(AssertUnwindSafe(|| {
            let jni_handler = PythonJniHandler {
                handler,
                py_emu: self_ref,
            };
            let result: Result<u64, CoreError> = py.detach(move || {
                run_jni_call(ptr, jni_handler, policy, |emu, handler| {
                    emu.call_function_with(handler, function, &args)
                })
            });
            result.map_err(|e| e.to_py_err(py))
        }))
    }

    fn call_jni_onload(
        slf: &Bound<'_, Self>,
        py: Python<'_>,
        module: usize,
        handler: Py<PyAny>,
    ) -> PyResult<u64> {
        let guard_holder = slf.borrow();
        let _guard = guard_holder.enter_detach()?;
        let ptr = guard_holder.ptr_usize();
        let self_ref = slf.clone().unbind();
        let policy = guard_holder.policy.clone();
        catch_unwind(AssertUnwindSafe(|| {
            let jni_handler = PythonJniHandler {
                handler,
                py_emu: self_ref,
            };
            let result: Result<u64, CoreError> = py.detach(move || {
                run_jni_call(ptr, jni_handler, policy, |emu, handler| {
                    emu.call_jni_onload(Module(module), handler)
                })
            });
            result.map_err(|e| e.to_py_err(py))
        }))
    }

    fn call_static_jni_method(
        slf: &Bound<'_, Self>,
        py: Python<'_>,
        class: String,
        method: String,
        args: Vec<PyJniValue>,
        handler: Py<PyAny>,
    ) -> PyResult<PyJniValue> {
        let guard_holder = slf.borrow();
        let _guard = guard_holder.enter_detach()?;
        let ptr = guard_holder.ptr_usize();
        let self_ref = slf.clone().unbind();
        let policy = guard_holder.policy.clone();
        catch_unwind(AssertUnwindSafe(|| {
            let jni_args: Vec<JniValue> = args.iter().map(|v| v.0).collect();
            let jni_handler = PythonJniHandler {
                handler,
                py_emu: self_ref,
            };
            let result: Result<JniValue, CoreError> = py.detach(move || {
                run_jni_call(ptr, jni_handler, policy, |emu, handler| {
                    emu.call_static_jni_method(handler, &class, &method, &jni_args)
                })
            });
            result.map(PyJniValue).map_err(|e| e.to_py_err(py))
        }))
    }

    fn call_jni_method(
        slf: &Bound<'_, Self>,
        py: Python<'_>,
        class: String,
        receiver: u64,
        method: String,
        args: Vec<PyJniValue>,
        handler: Py<PyAny>,
    ) -> PyResult<PyJniValue> {
        let guard_holder = slf.borrow();
        let _guard = guard_holder.enter_detach()?;
        let ptr = guard_holder.ptr_usize();
        let self_ref = slf.clone().unbind();
        let policy = guard_holder.policy.clone();
        catch_unwind(AssertUnwindSafe(|| {
            let jni_args: Vec<JniValue> = args.iter().map(|v| v.0).collect();
            let jni_handler = PythonJniHandler {
                handler,
                py_emu: self_ref,
            };
            let result: Result<JniValue, CoreError> = py.detach(move || {
                run_jni_call(ptr, jni_handler, policy, |emu, handler| {
                    emu.call_jni_method(handler, &class, Handle(receiver), &method, &jni_args)
                })
            });
            result.map(PyJniValue).map_err(|e| e.to_py_err(py))
        }))
    }

    fn run_constructors(
        slf: &Bound<'_, Self>,
        py: Python<'_>,
        module: usize,
        handler: Py<PyAny>,
    ) -> PyResult<()> {
        let guard_holder = slf.borrow();
        let _guard = guard_holder.enter_detach()?;
        let ptr = guard_holder.ptr_usize();
        let self_ref = slf.clone().unbind();
        let policy = guard_holder.policy.clone();
        catch_unwind(AssertUnwindSafe(|| {
            let jni_handler = PythonJniHandler {
                handler,
                py_emu: self_ref,
            };
            let result: Result<(), CoreError> = py.detach(move || {
                run_jni_call(ptr, jni_handler, policy, |emu, handler| {
                    emu.run_constructors(Module(module), handler)
                })
            });
            result.map_err(|e| e.to_py_err(py))
        }))
    }

    fn registered_natives(&self) -> PyResult<Vec<(String, String, u64)>> {
        Ok(self.emu()?.registered_natives())
    }

    #[pyo3(signature = (size))]
    fn malloc(&self, size: usize) -> PyResult<u64> {
        wrap_result!(self.emu_mut()?.malloc(size))
    }

    fn free(&self, ptr: u64) -> PyResult<()> {
        self.emu_mut()?.free(ptr);
        Ok(())
    }

    fn read_bytes(&self, address: u64, size: usize) -> PyResult<Vec<u8>> {
        wrap_result!(self.emu()?.read_bytes(address, size))
    }

    fn write_bytes(&self, address: u64, bytes: Vec<u8>) -> PyResult<()> {
        wrap_result!(self.emu_mut()?.write_bytes(address, &bytes))
    }

    /// 写入 guest 代码页。与 `write_bytes` 不同，落在共享只读映射上的写入会
    /// 先私有化该页再写，因此可以直接改已加载的代码（打补丁 / 替换指令）。
    ///
    /// 写入后会失效该范围的翻译缓存，所以对已经执行过的函数打补丁也会生效。
    /// 副作用是私有化后的页会保留写权限（相当于 guest 自己做过一次
    /// `mprotect`），改完的代码页之后可被 guest 自行修改。
    /// 不能在 guest 调用执行期间从别的线程使用（会报 busy）。
    ///
    /// 在 JNI handler 回调内调用会生效（走同线程重入），但此时 guest 正处于
    /// 某个翻译块中间：如果补丁覆盖到该块本身，缓存失效与执行中的块可能冲突。
    /// 建议只在回调里读、在回调外打补丁。
    fn write_code(&self, address: u64, bytes: Vec<u8>) -> PyResult<()> {
        wrap_result!(self.emu_mut()?.write_code(address, &bytes))
    }

    fn new_cstring(&self, value: &str) -> PyResult<u64> {
        wrap_result!(self.emu_mut()?.new_cstring(value))
    }

    fn heap_high_water_mark(&self) -> PyResult<u64> {
        Ok(self.emu()?.heap_high_water_mark())
    }

    fn class(&self, name: &str) -> PyResult<u64> {
        Ok(self.emu_mut()?.class(name).0)
    }

    fn superclass(&self, class: &str, superclass: &str) -> PyResult<()> {
        self.emu_mut()?.superclass(class, superclass);
        Ok(())
    }

    /// 单次 `emu_mut()` 占用，避免每个 match 分支重复 CAS。
    fn new_object(&self, class: &str, value: PyJniValue) -> PyResult<u64> {
        let mut guard = self.emu_mut()?;
        Ok(match value.0 {
            JniValue::Object(h) => guard.new_object(class, h.0).0,
            JniValue::Boolean(v) => guard.new_object(class, v).0,
            JniValue::Byte(v) => guard.new_object(class, v).0,
            JniValue::Char(v) => guard.new_object(class, v).0,
            JniValue::Short(v) => guard.new_object(class, v).0,
            JniValue::Int(v) => guard.new_object(class, v).0,
            JniValue::Long(v) => guard.new_object(class, v).0,
            JniValue::Float(v) => guard.new_object(class, v).0,
            JniValue::Double(v) => guard.new_object(class, v).0,
            JniValue::Void => guard.new_object(class, 0i64).0,
        })
    }

    fn new_string(&self, value: &str) -> PyResult<u64> {
        Ok(self.emu_mut()?.new_string(value).0)
    }

    fn string(&self, handle: u64) -> PyResult<String> {
        wrap_result!(self.emu()?.string(Handle(handle)))
    }

    fn new_byte_array(&self, bytes: Vec<u8>) -> PyResult<u64> {
        Ok(self.emu_mut()?.new_byte_array(&bytes).0)
    }

    fn byte_array(&self, handle: u64) -> PyResult<Vec<u8>> {
        wrap_result!(self.emu()?.byte_array(Handle(handle)))
    }

    fn new_primitive_array(&self, kind: &str, bytes: Vec<u8>) -> PyResult<u64> {
        let prim = parse_primitive_type(kind)?;
        Ok(self.emu_mut()?.new_primitive_array(prim, &bytes).0)
    }

    fn primitive_array(&self, handle: u64) -> PyResult<Vec<u8>> {
        wrap_result!(self.emu()?.primitive_array(Handle(handle)))
    }

    fn new_object_array(&self, class: &str, values: Vec<u64>) -> PyResult<u64> {
        let handles: Vec<Handle> = values.iter().map(|&v| Handle(v)).collect();
        wrap_result!(self
            .emu_mut()?
            .new_object_array(class, &handles)
            .map(|h| h.0))
    }

    fn object_array(&self, handle: u64) -> PyResult<Vec<u64>> {
        wrap_result!(self
            .emu_mut()?
            .object_array(Handle(handle))
            .map(|v| v.iter().map(|h| h.0).collect()))
    }

    fn release(&self, handle: u64) -> PyResult<()> {
        self.emu_mut()?.release(Handle(handle));
        Ok(())
    }

    fn new_boxed(&self, value: PyJniValue) -> PyResult<u64> {
        wrap_result!(self.emu_mut()?.new_boxed(value.0).map(|h| h.0))
    }

    fn unboxed(&self, handle: u64) -> PyResult<PyJniValue> {
        wrap_result!(self.emu()?.unboxed(Handle(handle)).map(PyJniValue))
    }

    fn new_java_map(&self, class: &str, entries: Vec<(u64, u64)>) -> PyResult<u64> {
        let pairs: Vec<(Handle, Handle)> = entries
            .iter()
            .map(|&(k, v)| (Handle(k), Handle(v)))
            .collect();
        wrap_result!(self.emu_mut()?.new_java_map(class, &pairs).map(|h| h.0))
    }

    fn java_map(&self, handle: u64) -> PyResult<Vec<(u64, u64)>> {
        wrap_result!(self
            .emu_mut()?
            .java_map(Handle(handle))
            .map(|v| v.iter().map(|(k, h)| (k.0, h.0)).collect()))
    }

    fn new_java_list(&self, class: &str, items: Vec<u64>) -> PyResult<u64> {
        let handles: Vec<Handle> = items.iter().map(|&v| Handle(v)).collect();
        wrap_result!(self.emu_mut()?.new_java_list(class, &handles).map(|h| h.0))
    }

    fn java_list(&self, handle: u64) -> PyResult<Vec<u64>> {
        wrap_result!(self
            .emu_mut()?
            .java_list(Handle(handle))
            .map(|v| v.iter().map(|h| h.0).collect()))
    }

    fn new_reflected_method(
        &self,
        class: &str,
        name: &str,
        signature: &str,
        is_static: bool,
    ) -> PyResult<u64> {
        Ok(self
            .emu_mut()?
            .new_reflected_method(class, name, signature, is_static)
            .0)
    }

    fn new_reflected_field(
        &self,
        class: &str,
        name: &str,
        signature: &str,
        is_static: bool,
    ) -> PyResult<u64> {
        Ok(self
            .emu_mut()?
            .new_reflected_field(class, name, signature, is_static)
            .0)
    }

    fn reflected_member(&self, handle: u64) -> PyResult<PyReflectedMember> {
        wrap_result!(self
            .emu()?
            .reflected_member(Handle(handle))
            .map(|m| PyReflectedMember {
                class: m.class,
                name: m.name,
                signature: m.signature,
                is_static: m.is_static,
                kind: match m.kind {
                    ReflectedMemberKind::Method => "Method",
                    ReflectedMemberKind::Constructor => "Constructor",
                    ReflectedMemberKind::Field => "Field",
                },
            }))
    }

    fn add_file(&self, path: &str, bytes: Vec<u8>) -> PyResult<()> {
        wrap_result!(self.emu_mut()?.add_file(path, &bytes))
    }

    fn add_host_file(&self, path: &str, host_path: &str) -> PyResult<()> {
        wrap_result!(self.emu_mut()?.add_host_file(path, host_path))
    }

    fn remove_file(&self, path: &str) -> PyResult<()> {
        wrap_result!(self.emu_mut()?.remove_file(path))
    }

    fn file(&self, path: &str) -> PyResult<Vec<u8>> {
        wrap_result!(self.emu()?.file(path))
    }

    fn modules(&self) -> PyResult<Vec<PyModuleInfo>> {
        Ok(self
            .emu()?
            .modules()
            .into_iter()
            .map(|m| PyModuleInfo {
                name: m.name,
                path: m.path.to_string_lossy().into_owned(),
                base: m.base,
                size: m.size,
            })
            .collect())
    }

    fn location(&self, address: u64) -> PyResult<String> {
        Ok(self.emu()?.location(address))
    }

    fn symbolize(&self, address: u64) -> PyResult<String> {
        Ok(self.emu()?.symbolize(address))
    }

    fn resolve(&self, text: &str) -> PyResult<u64> {
        wrap_result!(self.emu()?.resolve(text))
    }

    fn registers(&self) -> PyResult<Vec<(String, u64)>> {
        wrap_result!(self
            .emu()?
            .registers()
            .map(|v| v.into_iter().map(|(n, v)| (n.into(), v)).collect()))
    }

    fn register(&self, name: &str) -> PyResult<u64> {
        wrap_result!(self.emu()?.register(name))
    }

    fn set_register(&self, name: &str, value: u64) -> PyResult<()> {
        wrap_result!(self.emu_mut()?.set_register(name, value))
    }

    fn maps(&self) -> PyResult<Vec<PyMapping>> {
        wrap_result!(self.emu()?.maps().map(|v| v
            .into_iter()
            .map(|m| PyMapping {
                start: m.start,
                end: m.end,
                perms: m.perms,
                name: m.name,
            })
            .collect()))
    }

    fn backtrace(&self) -> PyResult<Vec<PyFrame>> {
        wrap_result!(self.emu()?.backtrace().map(|v| v
            .into_iter()
            .map(|f| PyFrame {
                address: f.address,
                location: f.location,
                symbol: f.symbol,
            })
            .collect()))
    }

    fn add_breakpoint(&self, address: u64) -> PyResult<()> {
        wrap_result!(self.emu_mut()?.add_breakpoint(address))
    }

    fn add_conditional_breakpoint(&self, address: u64, condition: &str) -> PyResult<()> {
        wrap_result!(self
            .emu_mut()?
            .add_conditional_breakpoint(address, condition))
    }

    fn remove_breakpoint(&self, address: u64) -> PyResult<()> {
        wrap_result!(self.emu_mut()?.remove_breakpoint(address))
    }

    fn add_watchpoint(&self, address: u64, size: u64, watch: &str, action: &str) -> PyResult<()> {
        let watch_kind = match watch {
            "read" => Watch::Read,
            "write" => Watch::Write,
            "access" => Watch::Access,
            _ => {
                return Err(PyRuntimeError::new_err(format!(
                    "invalid watch kind: {watch}"
                )))
            }
        };
        let watch_action = match action {
            "stop" => WatchAction::Stop,
            "log" => WatchAction::Log,
            _ => {
                return Err(PyRuntimeError::new_err(format!(
                    "invalid watch action: {action}"
                )))
            }
        };
        wrap_result!(self
            .emu_mut()?
            .add_watchpoint(address, size, watch_kind, watch_action))
    }

    fn remove_watchpoint(&self, address: u64) -> PyResult<()> {
        wrap_result!(self.emu_mut()?.remove_watchpoint(address))
    }

    fn add_tracepoint(&self, address: u64, values: Vec<String>, log: bool) -> PyResult<()> {
        wrap_result!(self
            .emu_mut()?
            .add_tracepoint(address, &Tracepoint { values, log }))
    }

    fn remove_tracepoint(&self, address: u64) -> PyResult<()> {
        wrap_result!(self.emu_mut()?.remove_tracepoint(address))
    }

    fn tracepoint_hits(&self, address: u64) -> PyResult<Vec<(u64, u64)>> {
        wrap_result!(self.emu()?.tracepoint_hits(address))
    }

    fn reset_tracepoint_hits(&self) -> PyResult<()> {
        self.emu_mut()?.reset_tracepoint_hits();
        Ok(())
    }

    fn coverage(&self, py: Python<'_>) -> PyResult<Vec<PyBlockCount>> {
        let _guard = self.enter_detach()?;
        let ptr = self.ptr_usize();
        catch_unwind(AssertUnwindSafe(|| {
            let result = py.detach(move || {
                let emu = unsafe { &*(ptr as *const Emulator) };
                emu.coverage()
                    .into_iter()
                    .map(|b| PyBlockCount {
                        address: b.address,
                        location: b.location,
                        count: b.count,
                    })
                    .collect::<Vec<_>>()
            });
            Ok(result)
        }))
    }

    fn reset_coverage(&self) -> PyResult<()> {
        self.emu_mut()?.reset_coverage();
        Ok(())
    }

    fn search(&self, py: Python<'_>, pattern: Vec<u8>) -> PyResult<Vec<u64>> {
        let _guard = self.enter_detach()?;
        let ptr = self.ptr_usize();
        catch_unwind(AssertUnwindSafe(|| {
            let result: Result<Vec<u64>, CoreError> = py.detach(move || {
                let emu = unsafe { &*(ptr as *const Emulator) };
                emu.search(&pattern).map_err(CoreError::from_error)
            });
            result.map_err(|e| e.to_py_err(py))
        }))
    }

    fn crypto_constants(&self, py: Python<'_>) -> PyResult<Vec<PyCryptoConstant>> {
        let _guard = self.enter_detach()?;
        let ptr = self.ptr_usize();
        catch_unwind(AssertUnwindSafe(|| {
            let result: Result<Vec<PyCryptoConstant>, CoreError> = py.detach(move || {
                let emu = unsafe { &*(ptr as *const Emulator) };
                emu.crypto_constants()
                    .map(|v| {
                        v.into_iter()
                            .map(|c| PyCryptoConstant {
                                name: c.name.to_string(),
                                address: c.address,
                                location: c.location,
                            })
                            .collect()
                    })
                    .map_err(CoreError::from_error)
            });
            result.map_err(|e| e.to_py_err(py))
        }))
    }

    fn checkpoint(&self) -> PyResult<PyCheckpoint> {
        wrap_result!(self.emu_mut()?.checkpoint().map(PyCheckpoint))
    }

    fn rewind(&self, checkpoint: &PyCheckpoint) -> PyResult<()> {
        wrap_result!(self.emu_mut()?.rewind(&checkpoint.0))
    }

    fn snapshot(&self) -> PyResult<PySnapshot> {
        wrap_result!(self.emu()?.snapshot().map(PySnapshot::from_core))
    }

    fn trace(&self) -> PyResult<PyTrace> {
        let guard = self.emu()?;
        let t = guard.trace();
        Ok(PyTrace {
            jni: t.jni,
            syscalls: t.syscalls,
            imports: t.imports,
            heap: t.heap,
            code: t.code.clone(),
            calls: t.calls.clone(),
            coverage: t.coverage.clone(),
        })
    }

    fn set_trace(&self, trace: &PyTrace) -> PyResult<()> {
        wrap_result!(self.emu_mut()?.set_trace(Trace {
            jni: trace.jni,
            syscalls: trace.syscalls,
            imports: trace.imports,
            heap: trace.heap,
            code: trace.code.clone(),
            calls: trace.calls.clone(),
            coverage: trace.coverage.clone(),
        }))
    }

    fn allocation(&self, address: u64) -> PyResult<Option<PyAllocation>> {
        Ok(self
            .emu()?
            .allocation(address)
            .map(PyAllocation::from_allocation))
    }

    fn object(&self, address: u64, depth: usize) -> PyResult<PyHeapObject> {
        wrap_result!(self
            .emu()?
            .object(address, depth)
            .map(PyHeapObject::from_heap_object))
    }

    fn module_bytes(&self, module: usize) -> PyResult<Vec<u8>> {
        wrap_result!(self.emu()?.module_bytes(Module(module)).map(|b| b.to_vec()))
    }

    /// 读取库元数据（不重新解析 ELF，也不执行 guest 代码）。
    ///
    /// 返回 `LibraryInfo(arm64, needed, exports)`：
    /// `arm64` 是否 64 位、`needed` 依赖库名、`exports` 动态符号表里的导出符号。
    fn library_info(&self, module: usize) -> PyResult<PyLibraryInfo> {
        wrap_result!(self
            .emu()?
            .library_info(Module(module))
            .map(PyLibraryInfo::from_info))
    }

    fn apk_info(&self) -> PyResult<Option<PyApk>> {
        Ok(self.emu()?.apk().map(|a| PyApk {
            path: a.path.to_string_lossy().into_owned(),
            package: a.package.clone(),
            version_name: a.version_name.clone(),
            version_code: a.version_code,
            signatures: a.signatures.clone(),
            signers: a.signers.clone(),
            signing_history: a.signing_history.clone(),
        }))
    }

    /// 修改 APK 元数据。未传的参数保持原值。
    ///
    /// Args:
    ///     path (str | None): APK 路径（写入 core 的 `Apk.path`）。
    ///     package (str | None): 包名。
    ///     version_name (str | None): 版本名。
    ///     version_code (int | None): 版本号。
    ///     signatures (list[bytes] | None): 替换签名列表。
    ///     signers (list[bytes] | None): 替换签名者列表。
    ///     signing_history (list[bytes] | None): 替换签名历史。
    ///
    /// 没有加载 APK 时抛 RuntimeError。修改后可再用 `apk_info()` 读回。
    #[pyo3(signature = (path=None, package=None, version_name=None, version_code=None, signatures=None, signers=None, signing_history=None))]
    #[allow(clippy::too_many_arguments)]
    fn set_apk_metadata(
        &self,
        path: Option<String>,
        package: Option<String>,
        version_name: Option<String>,
        version_code: Option<i64>,
        signatures: Option<Vec<Vec<u8>>>,
        signers: Option<Vec<Vec<u8>>>,
        signing_history: Option<Vec<Vec<u8>>>,
    ) -> PyResult<()> {
        let mut guard = self.emu_mut()?;
        let apk = guard
            .apk_mut()
            .ok_or_else(|| PyRuntimeError::new_err("no APK is loaded"))?;
        if let Some(path) = path {
            apk.path = std::path::PathBuf::from(path);
        }
        if let Some(package) = package {
            apk.package = package;
        }
        if let Some(version_name) = version_name {
            apk.version_name = Some(version_name);
        }
        if let Some(version_code) = version_code {
            apk.version_code = version_code;
        }
        if let Some(signatures) = signatures {
            apk.signatures = signatures;
        }
        if let Some(signers) = signers {
            apk.signers = signers;
        }
        if let Some(signing_history) = signing_history {
            apk.signing_history = signing_history;
        }
        Ok(())
    }

    fn heap(&self) -> PyResult<Vec<PyAllocation>> {
        Ok(self
            .emu()?
            .heap()
            .into_iter()
            .map(PyAllocation::from_allocation)
            .collect())
    }

    fn reset_heap(&self) -> PyResult<()> {
        self.emu_mut()?.reset_heap();
        Ok(())
    }
}

fn parse_primitive_type_inner(kind: &str) -> Result<PrimitiveType, String> {
    match kind {
        "Boolean" => Ok(PrimitiveType::Boolean),
        "Byte" => Ok(PrimitiveType::Byte),
        "Char" => Ok(PrimitiveType::Char),
        "Short" => Ok(PrimitiveType::Short),
        "Int" => Ok(PrimitiveType::Int),
        "Long" => Ok(PrimitiveType::Long),
        "Float" => Ok(PrimitiveType::Float),
        "Double" => Ok(PrimitiveType::Double),
        _ => Err(format!(
            "invalid primitive type: {kind}; expected Boolean, Byte, Char, Short, Int, Long, Float, Double"
        )),
    }
}

fn parse_primitive_type(kind: &str) -> PyResult<PrimitiveType> {
    parse_primitive_type_inner(kind).map_err(PyRuntimeError::new_err)
}

/// 把 core 的 `Event` 转成 Python dict。`kind` 字段是事件名，其余字段按变体展开。
///
/// 事件类型：
///
/// * `output`：`fd`、`text`
/// * `jni`：`function`、`details`、`from`
/// * `jni_call`：`function`、`class`、`name`、`signature`、`args`、`from`
/// * `syscall`：`name`、`number`、`args`、`result`、`errno`、`at`、`from`
/// * `call`：`function`、`module`、`args`、`from`
/// * `function_call`：`to`、`address`、`args`、`from`
/// * `instruction`：`at`、`address`、`bytes`、`text`、`read`、`written`、`memory`
/// * `watch`：`at`、`pc`、`address`、`size`、`write`、`value`、`thread`、`callers`
/// * `tracepoint`：`at`、`address`、`thread`、`values`
/// * `warning`：`message`
fn event_to_dict<'py>(py: Python<'py>, event: &Event) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    match event {
        Event::Output { fd, text } => {
            dict.set_item("kind", "output")?;
            dict.set_item("fd", *fd)?;
            dict.set_item("text", text)?;
        }
        Event::Jni {
            function,
            details,
            from,
        } => {
            dict.set_item("kind", "jni")?;
            dict.set_item("function", function)?;
            dict.set_item("details", details)?;
            dict.set_item("from", from)?;
        }
        Event::JniCall {
            function,
            class,
            name,
            signature,
            args,
            from,
        } => {
            dict.set_item("kind", "jni_call")?;
            dict.set_item("function", function)?;
            dict.set_item("class", class)?;
            dict.set_item("name", name)?;
            dict.set_item("signature", signature)?;
            dict.set_item("args", args)?;
            dict.set_item("from", from)?;
        }
        Event::Syscall {
            name,
            number,
            args,
            result,
            errno,
            at,
            from,
        } => {
            dict.set_item("kind", "syscall")?;
            dict.set_item("name", name)?;
            dict.set_item("number", *number)?;
            dict.set_item("args", args)?;
            dict.set_item("result", *result)?;
            dict.set_item("errno", errno)?;
            dict.set_item("at", at)?;
            dict.set_item("from", from)?;
        }
        Event::Call {
            function,
            module,
            args,
            from,
        } => {
            dict.set_item("kind", "call")?;
            dict.set_item("function", function)?;
            dict.set_item("module", module)?;
            dict.set_item("args", args)?;
            dict.set_item("from", from)?;
        }
        Event::FunctionCall {
            to,
            address,
            args,
            from,
        } => {
            dict.set_item("kind", "function_call")?;
            dict.set_item("to", to)?;
            dict.set_item("address", *address)?;
            dict.set_item("args", args)?;
            dict.set_item("from", from)?;
        }
        Event::Instruction {
            at,
            address,
            bytes,
            text,
            read,
            written,
            memory,
        } => {
            dict.set_item("kind", "instruction")?;
            dict.set_item("at", at)?;
            dict.set_item("address", *address)?;
            dict.set_item("bytes", bytes)?;
            dict.set_item("text", text)?;
            dict.set_item("read", read)?;
            dict.set_item("written", written)?;
            let accesses: Vec<Bound<'py, PyDict>> = memory
                .iter()
                .map(|access| {
                    let item = PyDict::new(py);
                    item.set_item("write", access.write)?;
                    item.set_item("address", access.address)?;
                    item.set_item("size", access.size)?;
                    item.set_item("value", access.value)?;
                    Ok(item)
                })
                .collect::<PyResult<_>>()?;
            dict.set_item("memory", accesses)?;
        }
        Event::Watch {
            at,
            pc,
            address,
            size,
            write,
            value,
            thread,
            callers,
        } => {
            dict.set_item("kind", "watch")?;
            dict.set_item("at", at)?;
            dict.set_item("pc", *pc)?;
            dict.set_item("address", *address)?;
            dict.set_item("size", *size)?;
            dict.set_item("write", *write)?;
            dict.set_item("value", *value)?;
            dict.set_item("thread", *thread)?;
            dict.set_item("callers", callers)?;
        }
        Event::Tracepoint {
            at,
            address,
            thread,
            values,
        } => {
            dict.set_item("kind", "tracepoint")?;
            dict.set_item("at", at)?;
            dict.set_item("address", *address)?;
            dict.set_item("thread", *thread)?;
            dict.set_item("values", values)?;
        }
        Event::Warning { message } => {
            dict.set_item("kind", "warning")?;
            dict.set_item("message", message)?;
        }
    }
    Ok(dict)
}

/// 构造 core 需要的事件闭包：`FnMut(&Event) + 'static`。
///
/// 事件在 guest 执行线程上触发，这里用 `Python::attach` 重入解释器。
/// 回调里的异常 / panic 一律记入 `errors`（即 `take_jni_errors()` 的来源），
/// 绝不让异常穿透到 core 的 guest 执行路径。
fn make_event_callback(
    callback: Py<PyAny>,
    errors: Arc<Mutex<Vec<String>>>,
) -> impl FnMut(&Event) + 'static {
    move |event: &Event| {
        let result = panic::catch_unwind(AssertUnwindSafe(|| {
            Python::attach(|py| {
                let dict = event_to_dict(py, event)?;
                callback.bind(py).call1((dict,))?;
                Ok::<(), PyErr>(())
            })
        }));
        match result {
            Ok(Ok(())) => {}
            Ok(Err(error)) => {
                let mut slot = errors.lock().unwrap_or_else(|p| p.into_inner());
                slot.push(error.to_string());
            }
            Err(panic) => {
                let mut slot = errors.lock().unwrap_or_else(|p| p.into_inner());
                slot.push(format!("on_event panic: {}", panic_message(&panic)));
            }
        }
    }
}

fn panic_message(panic: &Box<dyn std::any::Any + Send>) -> String {
    if let Some(s) = panic.downcast_ref::<&str>() {
        s.to_string()
    } else if let Some(s) = panic.downcast_ref::<String>() {
        s.clone()
    } else {
        "unknown panic".into()
    }
}

/// 统一的 JNI 调用入口：`policy=` 存在时先套 `PolicyHandler`（命中规则优先，
/// 未命中回落 Python handler），并把 policy 自身的应答错误上浮。
fn run_jni_call<T>(
    ptr: usize,
    mut jni_handler: PythonJniHandler,
    policy: Option<Arc<Mutex<Policy>>>,
    call: impl FnOnce(&mut Emulator, &mut dyn JniHandler) -> unidroid_core::Result<T>,
) -> Result<T, CoreError> {
    let emu = unsafe { &mut *(ptr as *mut Emulator) };
    match policy {
        Some(policy) => {
            let mut guard = policy.lock().unwrap_or_else(|p| p.into_inner());
            let policy_ref: &mut Policy = &mut guard;
            let mut handler = policy_ref.handler(&mut jni_handler);
            let result = call(emu, &mut handler);
            handler.finish(result).map_err(CoreError::from_error)
        }
        None => call(emu, &mut jni_handler).map_err(CoreError::from_error),
    }
}

struct PythonJniHandler {
    handler: Py<PyAny>,
    py_emu: Py<PyEmulator>,
}

impl PythonJniHandler {
    /// 统一将 Python 异常记录到所属 `PyEmulator` 的 `last_errors`。
    fn record_error(&self, py: Python<'_>, err: PyErr) {
        if let Ok(emu) = self.py_emu.bind(py).try_borrow() {
            let mut errs = emu.last_errors.lock().unwrap_or_else(|p| p.into_inner());
            errs.push(err.to_string());
        }
    }

    fn make_call_dict<'py>(
        &self,
        py: Python<'py>,
        call: &JniCall<'_>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let dict = PyDict::new(py);
        dict.set_item("op", call.op.name())?;
        dict.set_item("is_static", call.is_static)?;
        dict.set_item(
            "type_code",
            std::str::from_utf8(&[call.type_code]).unwrap_or("?"),
        )?;
        dict.set_item("class", call.class)?;
        dict.set_item("name", call.name)?;
        dict.set_item("signature", call.signature)?;
        dict.set_item("receiver", call.receiver.0)?;
        let args: Vec<Bound<'py, PyAny>> = call
            .args
            .iter()
            .map(|v| jni_value_to_py(py, *v))
            .collect::<PyResult<_>>()?;
        dict.set_item("args", args)?;
        Ok(dict)
    }
}

/// `bool::into_pyobject` returns `Borrowed<PyBool>`, which needs `.to_owned()`
/// to convert to `Bound<PyBool>` before `.into_any()` can consume it.
fn jni_value_to_py(py: Python<'_>, value: JniValue) -> PyResult<Bound<'_, PyAny>> {
    match value {
        JniValue::Object(h) => Ok(h.0.into_pyobject(py)?.into_any()),
        JniValue::Boolean(v) => Ok(v.into_pyobject(py)?.to_owned().into_any()),
        JniValue::Byte(v) => Ok(v.into_pyobject(py)?.into_any()),
        JniValue::Char(v) => Ok(v.into_pyobject(py)?.into_any()),
        JniValue::Short(v) => Ok(v.into_pyobject(py)?.into_any()),
        JniValue::Int(v) => Ok(v.into_pyobject(py)?.into_any()),
        JniValue::Long(v) => Ok(v.into_pyobject(py)?.into_any()),
        JniValue::Float(v) => Ok(v.into_pyobject(py)?.into_any()),
        JniValue::Double(v) => Ok(v.into_pyobject(py)?.into_any()),
        JniValue::Void => Ok(py.None().into_bound(py).into_any()),
    }
}

impl JniHandler for PythonJniHandler {
    fn import(&mut self, emu: &mut Emulator, call: &ImportCall<'_>) -> Option<u64> {
        let _callback_scope = CallbackEmuScope::enter(emu);
        Python::attach(|py| {
            let handler = self.handler.bind(py);
            if let Ok(mut probe) = handler.extract::<PyRefMut<PyProbe>>() {
                return JniHandler::import(&mut probe.probe, emu, call);
            }
            let py_emu = self.py_emu.bind(py);
            let args_dict = PyDict::new(py);
            if args_dict.set_item("name", call.name).is_err() {
                return None;
            }
            if args_dict.set_item("args", call.args.to_vec()).is_err() {
                return None;
            }
            if let Some(original) = call.original {
                if args_dict.set_item("original", original).is_err() {
                    return None;
                }
            }
            if args_dict
                .set_item("return_address", call.return_address)
                .is_err()
            {
                return None;
            }
            let result = handler.call_method1("on_import", (py_emu, args_dict));
            match result {
                Ok(r) => r.extract::<u64>().ok(),
                Err(e) => {
                    self.record_error(py, e);
                    None
                }
            }
        })
    }

    fn stopped(&mut self, emu: &mut Emulator, stop: &Stop) -> Resume {
        let _callback_scope = CallbackEmuScope::enter(emu);
        Python::attach(|py| {
            let handler = self.handler.bind(py);
            if let Ok(mut probe) = handler.extract::<PyRefMut<PyProbe>>() {
                return JniHandler::stopped(&mut probe.probe, emu, stop);
            }
            let py_emu = self.py_emu.bind(py);
            let stop_dict = PyDict::new(py);
            if stop_dict
                .set_item(
                    "reason",
                    match stop.reason {
                        StopReason::Breakpoint => "Breakpoint",
                        StopReason::Watchpoint => "Watchpoint",
                        StopReason::Step => "Step",
                        StopReason::Finish => "Finish",
                    },
                )
                .is_err()
            {
                return Resume::Continue;
            }
            if stop_dict.set_item("address", stop.address).is_err() {
                return Resume::Continue;
            }
            if stop_dict.set_item("thread", stop.thread).is_err() {
                return Resume::Continue;
            }
            if let Some(hit) = &stop.watch {
                let watch_dict = PyDict::new(py);
                if watch_dict.set_item("pc", hit.pc).is_err() {
                    return Resume::Continue;
                }
                if watch_dict.set_item("address", hit.address).is_err() {
                    return Resume::Continue;
                }
                if watch_dict.set_item("size", hit.size).is_err() {
                    return Resume::Continue;
                }
                if watch_dict.set_item("write", hit.write).is_err() {
                    return Resume::Continue;
                }
                if watch_dict.set_item("value", hit.value).is_err() {
                    return Resume::Continue;
                }
                if stop_dict.set_item("watch", watch_dict).is_err() {
                    return Resume::Continue;
                }
            }
            let result = handler.call_method1("stopped", (py_emu, stop_dict));
            match result {
                Ok(r) => {
                    if let Ok(s) = r.extract::<String>() {
                        match s.as_str() {
                            "Continue" => Resume::Continue,
                            "Step" => Resume::Step,
                            "Finish" => Resume::Finish,
                            "Abort" => Resume::Abort,
                            _ => Resume::Continue,
                        }
                    } else if let Ok(value) = r.extract::<u64>() {
                        Resume::Return(value)
                    } else {
                        Resume::Continue
                    }
                }
                Err(e) => {
                    self.record_error(py, e);
                    Resume::Continue
                }
            }
        })
    }

    fn is_assignable(&mut self, emu: &mut Emulator, from: &str, to: &str) -> Option<bool> {
        let _callback_scope = CallbackEmuScope::enter(emu);
        Python::attach(|py| {
            let handler = self.handler.bind(py);
            if let Ok(mut probe) = handler.extract::<PyRefMut<PyProbe>>() {
                return JniHandler::is_assignable(&mut probe.probe, emu, from, to);
            }
            let py_emu = self.py_emu.bind(py);
            match handler.call_method1("is_assignable", (py_emu, from, to)) {
                Ok(r) => r.extract::<bool>().ok(),
                Err(e) => {
                    self.record_error(py, e);
                    None
                }
            }
        })
    }

    fn member(&mut self, emu: &mut Emulator, call: &JniCall<'_>) -> Option<JniValue> {
        let type_code = call.type_code;
        let _callback_scope = CallbackEmuScope::enter(emu);
        Python::attach(|py| {
            let handler = self.handler.bind(py);
            if let Ok(mut probe) = handler.extract::<PyRefMut<PyProbe>>() {
                return JniHandler::member(&mut probe.probe, emu, call);
            }
            let py_emu = self.py_emu.bind(py);
            let call_dict = match self.make_call_dict(py, call) {
                Ok(d) => d,
                Err(e) => {
                    self.record_error(py, e);
                    return None;
                }
            };
            match handler.call_method1("member", (py_emu, call_dict)) {
                Ok(r) => py_to_jni_value(type_code, r.as_ref()).ok(),
                Err(e) => {
                    self.record_error(py, e);
                    None
                }
            }
        })
    }
}

/// JNI 调用记录器，可直接作为 handler 传给 `call_*`。
///
/// 命中过的调用按 (op, static, class, name, signature) 去重计数，用 `calls()`
/// 取回。所有调用返回对应类型的零值（object=0 / int=0 / boolean=False ...），
/// 不执行任何 Python 回调。
#[pyclass(name = "Probe")]
#[derive(Default)]
struct PyProbe {
    probe: Probe,
}

#[pymethods]
impl PyProbe {
    #[new]
    fn new() -> Self {
        PyProbe {
            probe: Probe::default(),
        }
    }

    /// 已记录的调用列表（按首次出现顺序）。
    fn calls(&self) -> Vec<PyProbedCall> {
        self.probe
            .calls()
            .iter()
            .map(|c| PyProbedCall {
                op: c.op.to_string(),
                is_static: c.is_static,
                class: c.class.clone(),
                name: c.name.clone(),
                signature: c.signature.clone(),
                count: c.count,
                from: c.from.clone(),
            })
            .collect()
    }

    fn __len__(&self) -> usize {
        self.probe.calls().len()
    }

    fn __repr__(&self) -> String {
        format!("Probe(calls={})", self.probe.calls().len())
    }
}

/// 单条 JNI 调用记录。
#[pyclass(name = "ProbedCall", skip_from_py_object)]
#[derive(Clone)]
struct PyProbedCall {
    op: String,
    is_static: bool,
    class: String,
    name: String,
    signature: String,
    count: usize,
    from: String,
}

#[pymethods]
impl PyProbedCall {
    #[getter]
    fn op(&self) -> &str {
        &self.op
    }
    #[getter]
    fn is_static(&self) -> bool {
        self.is_static
    }
    #[getter]
    fn class(&self) -> &str {
        &self.class
    }
    /// `class` 是 Python 关键字，无法用 `call.class` 点号访问；这里给一个
    /// `class_` 别名，等价于 `getattr(call, "class")`。
    #[getter]
    fn class_(&self) -> &str {
        &self.class
    }
    #[getter]
    fn name(&self) -> &str {
        &self.name
    }
    #[getter]
    fn signature(&self) -> &str {
        &self.signature
    }
    #[getter]
    fn count(&self) -> usize {
        self.count
    }
    #[getter]
    fn from(&self) -> &str {
        &self.from
    }

    /// `from` 是 Python 关键字，无法用 `call.from` 点号访问；这里给一个
    /// `from_` 别名，等价于 `getattr(call, "from")`。
    #[getter]
    fn from_(&self) -> &str {
        &self.from
    }

    fn __repr__(&self) -> String {
        format!(
            "ProbedCall({}{} {}#{} {} count={})",
            self.op,
            if self.is_static { " static" } else { "" },
            self.class,
            self.name,
            self.signature,
            self.count
        )
    }
}

/// JSON 规则应答策略。
///
/// 规则按数组顺序匹配：`op` / `static` / `class` / `name` / `signature` /
/// `from` / `to` 是匹配条件（省略即通配），`value` / `values` 是应答值。
/// 传给 `Emulator(policy=...)` 后，四个 `call_*` 与 `run_constructors` 会自动套用：命中规则的调用
/// 由 policy 直接应答，未命中的落回 Python handler。
#[pyclass(name = "Policy", skip_from_py_object)]
#[derive(Clone)]
struct PyPolicy(Policy);

#[pymethods]
impl PyPolicy {
    /// 从 JSON 文件加载。
    #[staticmethod]
    fn load(path: &str) -> PyResult<Self> {
        wrap_result!(Policy::load(path).map(PyPolicy))
    }

    /// 从 JSON 文本解析。
    #[staticmethod]
    fn parse(text: &str) -> PyResult<Self> {
        wrap_result!(Policy::parse(text).map(PyPolicy))
    }

    fn __repr__(&self) -> String {
        "Policy(...)".to_string()
    }
}

#[pyclass(name = "JniValue", from_py_object)]
#[derive(Clone)]
struct PyJniValue(JniValue);

#[pymethods]
impl PyJniValue {
    #[staticmethod]
    fn object(handle: u64) -> Self {
        PyJniValue(JniValue::Object(Handle(handle)))
    }
    #[staticmethod]
    fn boolean(v: bool) -> Self {
        PyJniValue(JniValue::Boolean(v))
    }
    #[staticmethod]
    fn byte(v: i8) -> Self {
        PyJniValue(JniValue::Byte(v))
    }
    #[staticmethod]
    fn char(v: u16) -> Self {
        PyJniValue(JniValue::Char(v))
    }
    #[staticmethod]
    fn short(v: i16) -> Self {
        PyJniValue(JniValue::Short(v))
    }
    #[staticmethod]
    fn int(v: i32) -> Self {
        PyJniValue(JniValue::Int(v))
    }
    #[staticmethod]
    fn long(v: i64) -> Self {
        PyJniValue(JniValue::Long(v))
    }
    #[staticmethod]
    fn float_(v: f32) -> Self {
        PyJniValue(JniValue::Float(v))
    }
    #[staticmethod]
    fn double(v: f64) -> Self {
        PyJniValue(JniValue::Double(v))
    }
    #[staticmethod]
    fn void() -> Self {
        PyJniValue(JniValue::Void)
    }

    fn kind(&self) -> &str {
        match self.0 {
            JniValue::Object(_) => "Object",
            JniValue::Boolean(_) => "Boolean",
            JniValue::Byte(_) => "Byte",
            JniValue::Char(_) => "Char",
            JniValue::Short(_) => "Short",
            JniValue::Int(_) => "Int",
            JniValue::Long(_) => "Long",
            JniValue::Float(_) => "Float",
            JniValue::Double(_) => "Double",
            JniValue::Void => "Void",
        }
    }

    fn __repr__(&self) -> String {
        match &self.0 {
            JniValue::Object(h) => format!("JniValue(Object({}))", h.0),
            JniValue::Boolean(v) => format!("JniValue(Boolean({}))", v),
            JniValue::Byte(v) => format!("JniValue(Byte({}))", v),
            JniValue::Char(v) => format!("JniValue(Char({}))", v),
            JniValue::Short(v) => format!("JniValue(Short({}))", v),
            JniValue::Int(v) => format!("JniValue(Int({}))", v),
            JniValue::Long(v) => format!("JniValue(Long({}))", v),
            JniValue::Float(v) => format!("JniValue(Float({}))", v),
            JniValue::Double(v) => format!("JniValue(Double({}))", v),
            JniValue::Void => "JniValue(Void)".into(),
        }
    }

    /// `bool::into_pyobject` returns `Borrowed<PyBool>`, which needs `.to_owned()`
    /// to convert to `Bound<PyBool>` before `.into_any()` can consume it.
    fn value<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        match &self.0 {
            JniValue::Object(h) => Ok(h.0.into_pyobject(py)?.into_any()),
            JniValue::Boolean(v) => Ok(v.into_pyobject(py)?.to_owned().into_any()),
            JniValue::Byte(v) => Ok(v.into_pyobject(py)?.into_any()),
            JniValue::Char(v) => Ok(v.into_pyobject(py)?.into_any()),
            JniValue::Short(v) => Ok(v.into_pyobject(py)?.into_any()),
            JniValue::Int(v) => Ok(v.into_pyobject(py)?.into_any()),
            JniValue::Long(v) => Ok(v.into_pyobject(py)?.into_any()),
            JniValue::Float(v) => Ok(v.into_pyobject(py)?.into_any()),
            JniValue::Double(v) => Ok(v.into_pyobject(py)?.into_any()),
            JniValue::Void => Ok(py.None().into_bound(py).into_any()),
        }
    }
}

#[pyclass(name = "Trace", skip_from_py_object)]
#[derive(Clone)]
struct PyTrace {
    #[pyo3(get)]
    jni: bool,
    #[pyo3(get)]
    syscalls: bool,
    #[pyo3(get)]
    imports: bool,
    #[pyo3(get)]
    heap: bool,
    #[pyo3(get)]
    code: Vec<String>,
    #[pyo3(get)]
    calls: Vec<String>,
    #[pyo3(get)]
    coverage: Vec<String>,
}

#[pymethods]
impl PyTrace {
    #[new]
    #[pyo3(signature = (jni=false, syscalls=false, imports=false, heap=false, code=vec![], calls=vec![], coverage=vec![]))]
    fn new(
        jni: bool,
        syscalls: bool,
        imports: bool,
        heap: bool,
        code: Vec<String>,
        calls: Vec<String>,
        coverage: Vec<String>,
    ) -> Self {
        PyTrace {
            jni,
            syscalls,
            imports,
            heap,
            code,
            calls,
            coverage,
        }
    }
}

#[pyclass(name = "ModuleInfo", skip_from_py_object)]
#[derive(Clone)]
struct PyModuleInfo {
    name: String,
    path: String,
    base: u64,
    size: u64,
}

#[pymethods]
impl PyModuleInfo {
    #[getter]
    fn name(&self) -> &str {
        &self.name
    }
    #[getter]
    fn path(&self) -> &str {
        &self.path
    }
    #[getter]
    fn base(&self) -> u64 {
        self.base
    }
    #[getter]
    fn size(&self) -> u64 {
        self.size
    }

    fn __repr__(&self) -> String {
        format!(
            "ModuleInfo(name='{}', base=0x{:x}, size=0x{:x})",
            self.name, self.base, self.size
        )
    }
}

#[pyclass(name = "Mapping", skip_from_py_object)]
#[derive(Clone)]
struct PyMapping {
    start: u64,
    end: u64,
    perms: String,
    name: String,
}

#[pymethods]
impl PyMapping {
    #[getter]
    fn start(&self) -> u64 {
        self.start
    }
    #[getter]
    fn end(&self) -> u64 {
        self.end
    }
    #[getter]
    fn perms(&self) -> &str {
        &self.perms
    }
    #[getter]
    fn name(&self) -> &str {
        &self.name
    }

    fn __repr__(&self) -> String {
        format!(
            "Mapping(0x{:x}-0x{:x} {} '{}')",
            self.start, self.end, self.perms, self.name
        )
    }
}

#[pyclass(name = "Frame", skip_from_py_object)]
#[derive(Clone)]
struct PyFrame {
    address: u64,
    location: String,
    symbol: Option<String>,
}

#[pymethods]
impl PyFrame {
    #[getter]
    fn address(&self) -> u64 {
        self.address
    }
    #[getter]
    fn location(&self) -> &str {
        &self.location
    }
    #[getter]
    fn symbol(&self) -> Option<&str> {
        self.symbol.as_deref()
    }

    fn __repr__(&self) -> String {
        match &self.symbol {
            Some(s) => format!("Frame(0x{:x} {} [{}])", self.address, self.location, s),
            None => format!("Frame(0x{:x} {})", self.address, self.location),
        }
    }
}

#[pyclass(name = "ReflectedMember", skip_from_py_object)]
#[derive(Clone)]
struct PyReflectedMember {
    class: String,
    name: String,
    signature: String,
    is_static: bool,
    kind: &'static str,
}

#[pymethods]
impl PyReflectedMember {
    #[getter]
    fn class(&self) -> &str {
        &self.class
    }
    /// `class` 是 Python 关键字；别名等价于 `getattr(member, "class")`。
    #[getter]
    fn class_(&self) -> &str {
        &self.class
    }
    #[getter]
    fn name(&self) -> &str {
        &self.name
    }
    #[getter]
    fn signature(&self) -> &str {
        &self.signature
    }
    #[getter]
    fn is_static(&self) -> bool {
        self.is_static
    }
    #[getter]
    fn kind(&self) -> &str {
        self.kind
    }
}

#[pyclass(name = "BlockCount", skip_from_py_object)]
#[derive(Clone)]
struct PyBlockCount {
    address: u64,
    location: String,
    count: u64,
}

#[pymethods]
impl PyBlockCount {
    #[getter]
    fn address(&self) -> u64 {
        self.address
    }
    #[getter]
    fn location(&self) -> &str {
        &self.location
    }
    #[getter]
    fn count(&self) -> u64 {
        self.count
    }
}

#[pyclass(name = "CryptoConstant", skip_from_py_object)]
#[derive(Clone)]
struct PyCryptoConstant {
    name: String,
    address: u64,
    location: String,
}

#[pymethods]
impl PyCryptoConstant {
    #[getter]
    fn name(&self) -> &str {
        &self.name
    }
    #[getter]
    fn address(&self) -> u64 {
        self.address
    }
    #[getter]
    fn location(&self) -> &str {
        &self.location
    }
}

/// A checkpoint bound to the thread that created it.
///
/// `Checkpoint` may contain non-`Send` internal state. PyO3 raises
/// `RuntimeError` (via panic + catch) if this object is used from a
/// different thread. Create and use checkpoints on the same thread.
#[pyclass(name = "Checkpoint", unsendable)]
struct PyCheckpoint(Checkpoint);

#[pyclass(name = "Snapshot", skip_from_py_object)]
#[derive(Clone)]
struct PySnapshot {
    thread: u32,
    registers: Vec<(String, u64)>,
    modules: Vec<PyModuleInfo>,
    memory: Vec<(PyMapping, Vec<u8>)>,
    heap: Vec<PyAllocation>,
}

#[pymethods]
impl PySnapshot {
    #[getter]
    fn thread(&self) -> u32 {
        self.thread
    }
    #[getter]
    fn registers(&self) -> Vec<(String, u64)> {
        self.registers.clone()
    }
    #[getter]
    fn modules(&self) -> Vec<PyModuleInfo> {
        self.modules.clone()
    }
    #[getter]
    fn memory(&self) -> Vec<(PyMapping, Vec<u8>)> {
        self.memory.clone()
    }
    #[getter]
    fn heap(&self) -> Vec<PyAllocation> {
        self.heap.clone()
    }

    fn save(&self, path: &str) -> PyResult<()> {
        wrap_result!(self.to_core().save(path))
    }

    /// 与另一份快照对比，返回 `Diff`。
    ///
    /// `self` 是 before，`other` 是 after。用 `Diff.report()` 拿人读文本，
    /// 或用 `registers` / `mapped` / `unmapped` / `changes` / `allocated` / `freed`
    /// 取结构化差异。
    fn diff(&self, other: &PySnapshot) -> PyDiff {
        PyDiff(self.to_core().diff(&other.to_core()))
    }

    #[staticmethod]
    fn load(path: &str) -> PyResult<PySnapshot> {
        wrap_result!(CoreSnapshot::load(path).map(PySnapshot::from_core))
    }
}

impl PySnapshot {
    fn from_core(s: CoreSnapshot) -> Self {
        PySnapshot {
            thread: s.thread,
            #[allow(clippy::map_identity)]
            registers: s.registers.into_iter().map(|(n, v)| (n, v)).collect(),
            modules: s
                .modules
                .into_iter()
                .map(|m| PyModuleInfo {
                    name: m.name,
                    path: m.path.to_string_lossy().into_owned(),
                    base: m.base,
                    size: m.size,
                })
                .collect(),
            memory: s
                .memory
                .into_iter()
                .map(|(m, bytes)| {
                    (
                        PyMapping {
                            start: m.start,
                            end: m.end,
                            perms: m.perms,
                            name: m.name,
                        },
                        bytes,
                    )
                })
                .collect(),
            heap: s
                .heap
                .into_iter()
                .map(PyAllocation::from_allocation)
                .collect(),
        }
    }

    fn to_core(&self) -> CoreSnapshot {
        CoreSnapshot {
            thread: self.thread,
            registers: self.registers.clone(),
            modules: self
                .modules
                .iter()
                .map(|m| ModuleInfo {
                    name: m.name.clone(),
                    path: std::path::PathBuf::from(&m.path),
                    base: m.base,
                    size: m.size,
                })
                .collect(),
            memory: self
                .memory
                .iter()
                .map(|(m, bytes)| {
                    let mapping = Mapping {
                        start: m.start,
                        end: m.end,
                        perms: m.perms.clone(),
                        name: m.name.clone(),
                    };
                    (mapping, bytes.clone())
                })
                .collect(),
            heap: self.heap.iter().map(|a| a.to_allocation()).collect(),
        }
    }
}

#[pyclass(name = "Allocation", skip_from_py_object)]
#[derive(Clone)]
struct PyAllocation {
    address: u64,
    size: u64,
    live: bool,
    function: String,
    thread: u32,
    backtrace: Vec<PyFrame>,
    freed: Option<Vec<PyFrame>>,
}

impl PyAllocation {
    fn from_allocation(a: Allocation) -> Self {
        PyAllocation {
            address: a.address,
            size: a.size,
            live: a.live,
            function: a.function,
            thread: a.thread,
            backtrace: a
                .backtrace
                .into_iter()
                .map(|f| PyFrame {
                    address: f.address,
                    location: f.location,
                    symbol: f.symbol,
                })
                .collect(),
            freed: a.freed.map(|frames| {
                frames
                    .into_iter()
                    .map(|f| PyFrame {
                        address: f.address,
                        location: f.location,
                        symbol: f.symbol,
                    })
                    .collect()
            }),
        }
    }

    fn to_allocation(&self) -> Allocation {
        Allocation {
            address: self.address,
            size: self.size,
            live: self.live,
            function: self.function.clone(),
            thread: self.thread,
            backtrace: self
                .backtrace
                .iter()
                .map(|f| unidroid_core::Frame {
                    address: f.address,
                    location: f.location.clone(),
                    symbol: f.symbol.clone(),
                })
                .collect(),
            freed: self.freed.as_ref().map(|frames| {
                frames
                    .iter()
                    .map(|f| unidroid_core::Frame {
                        address: f.address,
                        location: f.location.clone(),
                        symbol: f.symbol.clone(),
                    })
                    .collect()
            }),
        }
    }
}

#[pymethods]
impl PyAllocation {
    #[getter]
    fn address(&self) -> u64 {
        self.address
    }
    #[getter]
    fn size(&self) -> u64 {
        self.size
    }
    #[getter]
    fn live(&self) -> bool {
        self.live
    }
    #[getter]
    fn function(&self) -> &str {
        &self.function
    }
    #[getter]
    fn thread(&self) -> u32 {
        self.thread
    }
    #[getter]
    fn backtrace(&self) -> Vec<PyFrame> {
        self.backtrace.clone()
    }
    #[getter]
    fn freed(&self) -> Option<Vec<PyFrame>> {
        self.freed.clone()
    }

    fn __repr__(&self) -> String {
        format!(
            "Allocation(0x{:x} size=0x{:x} {} thread={} live={})",
            self.address, self.size, self.function, self.thread, self.live
        )
    }
}

#[pyclass(name = "HeapObject", skip_from_py_object)]
#[derive(Clone)]
struct PyHeapObject {
    address: u64,
    size: u64,
    allocation: PyAllocation,
    fields: Vec<PyField>,
    referrers: Vec<PyReferrer>,
}

impl PyHeapObject {
    fn from_heap_object(obj: HeapObject) -> Self {
        PyHeapObject {
            address: obj.address,
            size: obj.size,
            allocation: PyAllocation::from_allocation(obj.allocation),
            fields: obj.fields.into_iter().map(PyField::from_field).collect(),
            referrers: obj
                .referrers
                .into_iter()
                .map(PyReferrer::from_referrer)
                .collect(),
        }
    }
}

#[pymethods]
impl PyHeapObject {
    #[getter]
    fn address(&self) -> u64 {
        self.address
    }
    #[getter]
    fn size(&self) -> u64 {
        self.size
    }
    #[getter]
    fn allocation(&self) -> PyAllocation {
        self.allocation.clone()
    }
    #[getter]
    fn fields(&self) -> Vec<PyField> {
        self.fields.clone()
    }
    #[getter]
    fn referrers(&self) -> Vec<PyReferrer> {
        self.referrers.clone()
    }
}

#[pyclass(name = "Field", skip_from_py_object)]
#[derive(Clone)]
struct PyField {
    offset: u64,
    value: u64,
    target: Option<PyTarget>,
    string: Option<String>,
}

impl PyField {
    fn from_field(f: Field) -> Self {
        PyField {
            offset: f.offset,
            value: f.value,
            target: f.target.map(PyTarget::from_target),
            string: f.string,
        }
    }
}

#[pymethods]
impl PyField {
    #[getter]
    fn offset(&self) -> u64 {
        self.offset
    }
    #[getter]
    fn value(&self) -> u64 {
        self.value
    }
    #[getter]
    fn target(&self) -> Option<PyTarget> {
        self.target.clone()
    }
    #[getter]
    fn string(&self) -> Option<&str> {
        self.string.as_deref()
    }
}

#[pyclass(name = "Target", skip_from_py_object)]
#[derive(Clone)]
struct PyTarget {
    kind: String,
    address: Option<u64>,
    offset: Option<u64>,
    object: Option<PyHeapObject>,
    location: Option<String>,
}

impl PyTarget {
    fn from_target(t: Target) -> Self {
        match t {
            Target::Block {
                address,
                offset,
                object,
            } => PyTarget {
                kind: "block".into(),
                address: Some(address),
                offset: Some(offset),
                object: object.map(|o| PyHeapObject::from_heap_object(*o)),
                location: None,
            },
            Target::Location { location } => PyTarget {
                kind: "location".into(),
                address: None,
                offset: None,
                object: None,
                location: Some(location),
            },
        }
    }
}

#[pymethods]
impl PyTarget {
    #[getter]
    fn kind(&self) -> &str {
        &self.kind
    }
    #[getter]
    fn address(&self) -> Option<u64> {
        self.address
    }
    #[getter]
    fn offset(&self) -> Option<u64> {
        self.offset
    }
    #[getter]
    fn object(&self) -> Option<PyHeapObject> {
        self.object.clone()
    }
    #[getter]
    fn location(&self) -> Option<&str> {
        self.location.as_deref()
    }
}

#[pyclass(name = "Referrer", skip_from_py_object)]
#[derive(Clone)]
struct PyReferrer {
    address: u64,
    location: String,
    block: Option<u64>,
    object: Option<PyHeapObject>,
}

impl PyReferrer {
    fn from_referrer(r: Referrer) -> Self {
        PyReferrer {
            address: r.address,
            location: r.location,
            block: r.block,
            object: r.object.map(|o| PyHeapObject::from_heap_object(*o)),
        }
    }
}

#[pymethods]
impl PyReferrer {
    #[getter]
    fn address(&self) -> u64 {
        self.address
    }
    #[getter]
    fn location(&self) -> &str {
        &self.location
    }
    #[getter]
    fn block(&self) -> Option<u64> {
        self.block
    }
    #[getter]
    fn object(&self) -> Option<PyHeapObject> {
        self.object.clone()
    }
}

/// 已加载库的元数据。
#[pyclass(name = "LibraryInfo", skip_from_py_object)]
#[derive(Clone)]
struct PyLibraryInfo {
    arm64: bool,
    needed: Vec<String>,
    exports: Vec<String>,
}

impl PyLibraryInfo {
    fn from_info(info: LibraryInfo) -> Self {
        PyLibraryInfo {
            arm64: info.arm64,
            needed: info.needed,
            exports: info.exports,
        }
    }
}

#[pymethods]
impl PyLibraryInfo {
    /// 是否 64 位（aarch64）库。
    #[getter]
    fn arm64(&self) -> bool {
        self.arm64
    }
    /// 依赖库名（ELF `DT_NEEDED`）。
    #[getter]
    fn needed(&self) -> Vec<String> {
        self.needed.clone()
    }
    /// 动态符号表里的导出符号，按表内顺序。
    #[getter]
    fn exports(&self) -> Vec<String> {
        self.exports.clone()
    }

    fn __repr__(&self) -> String {
        format!(
            "LibraryInfo(arm64={}, needed={}, exports={})",
            self.arm64,
            self.needed.len(),
            self.exports.len()
        )
    }
}

/// 两份快照的差异。`self` 是 before，`other` 是 after。
#[pyclass(name = "Diff", skip_from_py_object)]
struct PyDiff(Diff);

#[pymethods]
impl PyDiff {
    /// 变化的寄存器：`list[tuple[name, before, after]]`。
    #[getter]
    fn registers(&self) -> Vec<(String, u64, u64)> {
        self.0.registers.clone()
    }
    /// 新出现的映射。
    #[getter]
    fn mapped(&self) -> Vec<PyMapping> {
        self.0
            .mapped
            .iter()
            .map(|m| PyMapping {
                start: m.start,
                end: m.end,
                perms: m.perms.clone(),
                name: m.name.clone(),
            })
            .collect()
    }
    /// 消失的映射。
    #[getter]
    fn unmapped(&self) -> Vec<PyMapping> {
        self.0
            .unmapped
            .iter()
            .map(|m| PyMapping {
                start: m.start,
                end: m.end,
                perms: m.perms.clone(),
                name: m.name.clone(),
            })
            .collect()
    }
    /// 内存内容变化。
    #[getter]
    fn changes(&self) -> Vec<PyChange> {
        self.0.changes.iter().map(PyChange::from_change).collect()
    }
    /// 新分配的对象。
    #[getter]
    fn allocated(&self) -> Vec<PyAllocation> {
        self.0
            .allocated
            .iter()
            .cloned()
            .map(PyAllocation::from_allocation)
            .collect()
    }
    /// 被释放的对象。
    #[getter]
    fn freed(&self) -> Vec<PyAllocation> {
        self.0
            .freed
            .iter()
            .cloned()
            .map(PyAllocation::from_allocation)
            .collect()
    }

    /// 人读的差异报告。
    fn report(&self) -> String {
        self.0.report()
    }

    fn __repr__(&self) -> String {
        format!(
            "Diff(registers={}, changes={}, allocated={}, freed={})",
            self.0.registers.len(),
            self.0.changes.len(),
            self.0.allocated.len(),
            self.0.freed.len()
        )
    }
}

/// 单段内存变化。
#[pyclass(name = "Change", skip_from_py_object)]
#[derive(Clone)]
struct PyChange {
    address: u64,
    location: String,
    before: Vec<u8>,
    after: Vec<u8>,
    allocation: Option<(u64, u64)>,
}

impl PyChange {
    fn from_change(change: &Change) -> Self {
        PyChange {
            address: change.address,
            location: change.location.clone(),
            before: change.before.clone(),
            after: change.after.clone(),
            allocation: change.allocation,
        }
    }
}

#[pymethods]
impl PyChange {
    #[getter]
    fn address(&self) -> u64 {
        self.address
    }
    #[getter]
    fn location(&self) -> &str {
        &self.location
    }
    #[getter]
    fn before(&self) -> Vec<u8> {
        self.before.clone()
    }
    #[getter]
    fn after(&self) -> Vec<u8> {
        self.after.clone()
    }
    /// 变化落在某个堆对象内时给出 `(地址, 大小)`。
    #[getter]
    fn allocation(&self) -> Option<(u64, u64)> {
        self.allocation
    }

    fn __repr__(&self) -> String {
        format!(
            "Change(0x{:x} {} {} -> {} bytes)",
            self.address,
            self.location,
            self.before.len(),
            self.after.len()
        )
    }
}

#[pyclass(name = "ApkInfo", skip_from_py_object)]
#[derive(Clone)]
struct PyApk {
    path: String,
    package: String,
    version_name: Option<String>,
    version_code: i64,
    signatures: Vec<Vec<u8>>,
    signers: Vec<Vec<u8>>,
    signing_history: Vec<Vec<u8>>,
}

#[pymethods]
impl PyApk {
    #[getter]
    fn path(&self) -> &str {
        &self.path
    }
    #[getter]
    fn package(&self) -> &str {
        &self.package
    }
    #[getter]
    fn version_name(&self) -> Option<&str> {
        self.version_name.as_deref()
    }
    #[getter]
    fn version_code(&self) -> i64 {
        self.version_code
    }
    #[getter]
    fn signatures(&self) -> Vec<Vec<u8>> {
        self.signatures.clone()
    }
    #[getter]
    fn signers(&self) -> Vec<Vec<u8>> {
        self.signers.clone()
    }
    #[getter]
    fn signing_history(&self) -> Vec<Vec<u8>> {
        self.signing_history.clone()
    }
}

#[pymodule]
fn _unidroid(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyEmulator>()?;
    m.add_class::<PyCancelToken>()?;
    m.add_class::<PyJniValue>()?;
    m.add_class::<PyTrace>()?;
    m.add_class::<PyModuleInfo>()?;
    m.add_class::<PyMapping>()?;
    m.add_class::<PyFrame>()?;
    m.add_class::<PyReflectedMember>()?;
    m.add_class::<PyBlockCount>()?;
    m.add_class::<PyCryptoConstant>()?;
    m.add_class::<PyCheckpoint>()?;
    m.add_class::<PySnapshot>()?;
    m.add_class::<PyAllocation>()?;
    m.add_class::<PyHeapObject>()?;
    m.add_class::<PyField>()?;
    m.add_class::<PyTarget>()?;
    m.add_class::<PyReferrer>()?;
    m.add_class::<PyApk>()?;
    m.add_class::<PyLibraryInfo>()?;
    m.add_class::<PyDiff>()?;
    m.add_class::<PyChange>()?;
    m.add_class::<PyProbe>()?;
    m.add_class::<PyProbedCall>()?;
    m.add_class::<PyPolicy>()?;
    m.add("CrashError", m.py().get_type::<CrashError>())?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::env;

    fn rootfs() -> String {
        env::var("UNIDROID_ROOTFS").unwrap_or_else(|_| "../../unidroid/rootfs".to_string())
    }

    #[test]
    fn parse_primitive_type_valid() {
        assert!(parse_primitive_type_inner("Boolean").is_ok());
        assert!(parse_primitive_type_inner("Byte").is_ok());
        assert!(parse_primitive_type_inner("Char").is_ok());
        assert!(parse_primitive_type_inner("Short").is_ok());
        assert!(parse_primitive_type_inner("Int").is_ok());
        assert!(parse_primitive_type_inner("Long").is_ok());
        assert!(parse_primitive_type_inner("Float").is_ok());
        assert!(parse_primitive_type_inner("Double").is_ok());
    }

    #[test]
    fn callback_scope_nesting_restores_previous() {
        assert_eq!(CALLBACK_EMU.with(|slot| slot.get()), None);
        let outer = CallbackEmuScope::enter_ptr(0x1000);
        assert_eq!(CALLBACK_EMU.with(|slot| slot.get()), Some(0x1000));
        {
            let _inner = CallbackEmuScope::enter_ptr(0x2000);
            assert_eq!(CALLBACK_EMU.with(|slot| slot.get()), Some(0x2000));
        }
        assert_eq!(CALLBACK_EMU.with(|slot| slot.get()), Some(0x1000));
        drop(outer);
        assert_eq!(CALLBACK_EMU.with(|slot| slot.get()), None);
    }

    #[test]
    fn parse_primitive_type_values() {
        assert!(matches!(
            parse_primitive_type_inner("Boolean").unwrap(),
            PrimitiveType::Boolean
        ));
        assert!(matches!(
            parse_primitive_type_inner("Byte").unwrap(),
            PrimitiveType::Byte
        ));
        assert!(matches!(
            parse_primitive_type_inner("Char").unwrap(),
            PrimitiveType::Char
        ));
        assert!(matches!(
            parse_primitive_type_inner("Short").unwrap(),
            PrimitiveType::Short
        ));
        assert!(matches!(
            parse_primitive_type_inner("Int").unwrap(),
            PrimitiveType::Int
        ));
        assert!(matches!(
            parse_primitive_type_inner("Long").unwrap(),
            PrimitiveType::Long
        ));
        assert!(matches!(
            parse_primitive_type_inner("Float").unwrap(),
            PrimitiveType::Float
        ));
        assert!(matches!(
            parse_primitive_type_inner("Double").unwrap(),
            PrimitiveType::Double
        ));
    }

    #[test]
    fn parse_primitive_type_invalid() {
        let err = parse_primitive_type_inner("String").unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("invalid primitive type: String"));
        assert!(msg.contains("expected Boolean, Byte, Char, Short, Int, Long, Float, Double"));
    }

    #[test]
    fn allocation_roundtrip() {
        let alloc = Allocation {
            address: 0x1000,
            size: 0x200,
            live: true,
            function: "malloc".into(),
            thread: 1,
            backtrace: vec![unidroid_core::Frame {
                address: 0x5000,
                location: "libfoo.so!bar".into(),
                symbol: Some("bar".into()),
            }],
            freed: Some(vec![unidroid_core::Frame {
                address: 0x6000,
                location: "libfoo.so!free".into(),
                symbol: None,
            }]),
        };
        let py_alloc = PyAllocation::from_allocation(alloc.clone());
        assert_eq!(py_alloc.address, 0x1000);
        assert_eq!(py_alloc.size, 0x200);
        assert!(py_alloc.live);
        assert_eq!(py_alloc.function, "malloc");
        assert_eq!(py_alloc.thread, 1);
        assert_eq!(py_alloc.backtrace.len(), 1);
        assert_eq!(py_alloc.backtrace[0].address, 0x5000);
        assert!(py_alloc.freed.is_some());
        let roundtrip = py_alloc.to_allocation();
        assert_eq!(roundtrip.address, alloc.address);
        assert_eq!(roundtrip.size, alloc.size);
        assert_eq!(roundtrip.live, alloc.live);
        assert_eq!(roundtrip.function, alloc.function);
        assert_eq!(roundtrip.thread, alloc.thread);
    }

    #[test]
    fn target_from_block() {
        let target = Target::Block {
            address: 0x1000,
            offset: 8,
            object: None,
        };
        let py_target = PyTarget::from_target(target);
        assert_eq!(py_target.kind, "block");
        assert_eq!(py_target.address, Some(0x1000));
        assert_eq!(py_target.offset, Some(8));
        assert!(py_target.object.is_none());
        assert!(py_target.location.is_none());
    }

    #[test]
    fn target_from_location() {
        let target = Target::Location {
            location: "libfoo.so!bar".into(),
        };
        let py_target = PyTarget::from_target(target);
        assert_eq!(py_target.kind, "location");
        assert!(py_target.address.is_none());
        assert!(py_target.offset.is_none());
        assert!(py_target.object.is_none());
        assert_eq!(py_target.location, Some("libfoo.so!bar".into()));
    }

    #[test]
    fn field_from_field() {
        let field = Field {
            offset: 16,
            value: 0xDEAD,
            target: None,
            string: Some("hello".into()),
        };
        let py_field = PyField::from_field(field);
        assert_eq!(py_field.offset, 16);
        assert_eq!(py_field.value, 0xDEAD);
        assert!(py_field.target.is_none());
        assert_eq!(py_field.string, Some("hello".into()));
    }

    #[test]
    fn referrer_from_referrer() {
        let referrer = Referrer {
            address: 0x2000,
            location: "libbar.so!baz".into(),
            block: Some(0x3000),
            object: None,
        };
        let py_ref = PyReferrer::from_referrer(referrer);
        assert_eq!(py_ref.address, 0x2000);
        assert_eq!(py_ref.location, "libbar.so!baz");
        assert_eq!(py_ref.block, Some(0x3000));
        assert!(py_ref.object.is_none());
    }

    #[test]
    fn heap_object_from_heap_object() {
        let alloc = Allocation {
            address: 0x1000,
            size: 0x100,
            live: true,
            function: "new".into(),
            thread: 0,
            backtrace: vec![],
            freed: None,
        };
        let heap_obj = HeapObject {
            address: 0x1000,
            size: 0x100,
            allocation: alloc,
            fields: vec![Field {
                offset: 0,
                value: 42,
                target: None,
                string: None,
            }],
            referrers: vec![],
        };
        let py_obj = PyHeapObject::from_heap_object(heap_obj);
        assert_eq!(py_obj.address, 0x1000);
        assert_eq!(py_obj.size, 0x100);
        assert_eq!(py_obj.fields.len(), 1);
        assert_eq!(py_obj.fields[0].offset, 0);
        assert_eq!(py_obj.fields[0].value, 42);
        assert!(py_obj.referrers.is_empty());
    }

    #[test]
    fn jni_value_kind() {
        assert_eq!(PyJniValue(JniValue::Object(Handle(1))).kind(), "Object");
        assert_eq!(PyJniValue(JniValue::Boolean(true)).kind(), "Boolean");
        assert_eq!(PyJniValue(JniValue::Byte(1)).kind(), "Byte");
        assert_eq!(PyJniValue(JniValue::Char(1)).kind(), "Char");
        assert_eq!(PyJniValue(JniValue::Short(1)).kind(), "Short");
        assert_eq!(PyJniValue(JniValue::Int(1)).kind(), "Int");
        assert_eq!(PyJniValue(JniValue::Long(1)).kind(), "Long");
        assert_eq!(PyJniValue(JniValue::Float(1.0)).kind(), "Float");
        assert_eq!(PyJniValue(JniValue::Double(1.0)).kind(), "Double");
        assert_eq!(PyJniValue(JniValue::Void).kind(), "Void");
    }

    #[test]
    fn jni_value_repr() {
        assert_eq!(
            PyJniValue(JniValue::Object(Handle(42))).__repr__(),
            "JniValue(Object(42))"
        );
        assert_eq!(
            PyJniValue(JniValue::Boolean(true)).__repr__(),
            "JniValue(Boolean(true))"
        );
        assert_eq!(
            PyJniValue(JniValue::Long(-1)).__repr__(),
            "JniValue(Long(-1))"
        );
        assert_eq!(PyJniValue(JniValue::Void).__repr__(), "JniValue(Void)");
    }

    #[test]
    fn emu_guard_drop_releases_busy() {
        let emu = Emulator::builder()
            .rootfs(rootfs())
            .threads(false)
            .build()
            .expect("failed to build emulator");
        let py_emu = PyEmulator {
            emu: UnsafeCell::new(emu),
            process_name: "test".into(),
            busy: AtomicBool::new(false),
            last_errors: Arc::new(Mutex::new(Vec::new())),
            policy: None,
        };
        assert!(!py_emu.busy.load(Ordering::Acquire));
        {
            let guard = py_emu.try_lock_emu().expect("lock should succeed");
            assert!(py_emu.busy.load(Ordering::Acquire));
            let _ = &*guard;
        }
        assert!(!py_emu.busy.load(Ordering::Acquire));
    }

    #[test]
    fn emu_guard_double_lock_fails() {
        let emu = Emulator::builder()
            .rootfs(rootfs())
            .threads(false)
            .build()
            .expect("failed to build emulator");
        let py_emu = PyEmulator {
            emu: UnsafeCell::new(emu),
            process_name: "test".into(),
            busy: AtomicBool::new(false),
            last_errors: Arc::new(Mutex::new(Vec::new())),
            policy: None,
        };
        let _guard1 = py_emu.try_lock_emu().expect("first lock should succeed");
        match py_emu.try_lock_emu() {
            Err(e) => assert!(e.contains("Emulator is busy")),
            Ok(_) => panic!("second lock should fail"),
        };
    }

    #[test]
    fn emu_guard_panic_safe() {
        let emu = Emulator::builder()
            .rootfs(rootfs())
            .threads(false)
            .build()
            .expect("failed to build emulator");
        let py_emu = PyEmulator {
            emu: UnsafeCell::new(emu),
            process_name: "test".into(),
            busy: AtomicBool::new(false),
            last_errors: Arc::new(Mutex::new(Vec::new())),
            policy: None,
        };
        let result = panic::catch_unwind(AssertUnwindSafe(|| {
            let _guard = py_emu.try_lock_emu().expect("lock should succeed");
            assert!(py_emu.busy.load(Ordering::Acquire));
            panic!("intentional");
        }));
        assert!(result.is_err());
        assert!(!py_emu.busy.load(Ordering::Acquire));
    }

    #[test]
    fn take_jni_errors_drains() {
        let emu = Emulator::builder()
            .rootfs(rootfs())
            .threads(false)
            .build()
            .expect("failed to build emulator");
        let py_emu = PyEmulator {
            emu: UnsafeCell::new(emu),
            process_name: "test".into(),
            busy: AtomicBool::new(false),
            last_errors: Arc::new(Mutex::new(vec!["err1".into(), "err2".into()])),
            policy: None,
        };
        let errors = py_emu.take_jni_errors();
        assert_eq!(errors, vec!["err1", "err2"]);
        let errors2 = py_emu.take_jni_errors();
        assert!(errors2.is_empty());
    }

    #[test]
    fn reflected_member_kind_mapping() {
        assert_eq!(
            match ReflectedMemberKind::Method {
                ReflectedMemberKind::Method => "Method",
                ReflectedMemberKind::Constructor => "Constructor",
                ReflectedMemberKind::Field => "Field",
            },
            "Method"
        );
        assert_eq!(
            match ReflectedMemberKind::Constructor {
                ReflectedMemberKind::Method => "Method",
                ReflectedMemberKind::Constructor => "Constructor",
                ReflectedMemberKind::Field => "Field",
            },
            "Constructor"
        );
        assert_eq!(
            match ReflectedMemberKind::Field {
                ReflectedMemberKind::Method => "Method",
                ReflectedMemberKind::Constructor => "Constructor",
                ReflectedMemberKind::Field => "Field",
            },
            "Field"
        );
    }

    #[test]
    fn module_info_repr() {
        let info = PyModuleInfo {
            name: "libfoo.so".into(),
            path: "/system/lib/libfoo.so".into(),
            base: 0x1000,
            size: 0x2000,
        };
        assert_eq!(
            info.__repr__(),
            "ModuleInfo(name='libfoo.so', base=0x1000, size=0x2000)"
        );
    }

    #[test]
    fn mapping_repr() {
        let m = PyMapping {
            start: 0x1000,
            end: 0x3000,
            perms: "r-x".into(),
            name: "libfoo.so".into(),
        };
        assert_eq!(m.__repr__(), "Mapping(0x1000-0x3000 r-x 'libfoo.so')");
    }

    #[test]
    fn frame_repr_with_symbol() {
        let f = PyFrame {
            address: 0x5000,
            location: "libfoo.so!bar+0x10".into(),
            symbol: Some("bar".into()),
        };
        assert_eq!(f.__repr__(), "Frame(0x5000 libfoo.so!bar+0x10 [bar])");
    }

    #[test]
    fn frame_repr_without_symbol() {
        let f = PyFrame {
            address: 0x5000,
            location: "libfoo.so".into(),
            symbol: None,
        };
        assert_eq!(f.__repr__(), "Frame(0x5000 libfoo.so)");
    }

    #[test]
    fn allocation_repr() {
        let a = PyAllocation {
            address: 0x1000,
            size: 0x100,
            live: true,
            function: "malloc".into(),
            thread: 2,
            backtrace: vec![],
            freed: None,
        };
        assert_eq!(
            a.__repr__(),
            "Allocation(0x1000 size=0x100 malloc thread=2 live=true)"
        );
    }
}
