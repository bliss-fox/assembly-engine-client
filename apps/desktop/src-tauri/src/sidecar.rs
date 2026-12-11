//! Background Python 3.12 + OCCT 7.9 Sidecar Process Supervisor with:
//! - High-entropy per-session RPC authentication token (`ASM_ENGINE_AUTH_TOKEN`);
//! - Windows `CREATE_NO_WINDOW` (no console flash) + Job Object (`KILL_ON_JOB_CLOSE` -> zero orphan sidecar);
//! - Exponential backoff & crash-loop circuit breaker (<200ms fast first recovery, safe halt on persistent error).

use serde::Serialize;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};
use tauri::{AppHandle, Emitter, Manager};

const FAST_RESTART_MS: u64 = 150;
const MAX_BACKOFF_MS: u64 = 3000;
const CRASH_LOOP_WINDOW_SECS: u64 = 10;
const CRASH_LOOP_LIMIT: usize = 8;

#[derive(Debug, Clone, Serialize)]
pub struct KernelStatus {
    pub running: bool,
    pub pid: Option<u32>,
    pub restart_count: u32,
    pub rpc_url: String,
    pub auth_token: String,
    pub mesh_tag: String,
    pub pose_tag: String,
    pub circuit_open: bool,
    pub last_error: Option<String>,
}

#[cfg(windows)]
struct WindowsJobGuard {
    handle: windows_sys::Win32::Foundation::HANDLE,
}

#[cfg(windows)]
unsafe impl Send for WindowsJobGuard {}
#[cfg(windows)]
unsafe impl Sync for WindowsJobGuard {}

#[cfg(windows)]
impl WindowsJobGuard {
    fn create() -> Option<Self> {
        use std::mem::{size_of, zeroed};
        use std::ptr::null_mut;
        use windows_sys::Win32::Foundation::CloseHandle;
        use windows_sys::Win32::System::JobObjects::{
            CreateJobObjectW, JobObjectExtendedLimitInformation, SetInformationJobObject,
            JOBOBJECT_EXTENDED_LIMIT_INFORMATION, JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
        };

        unsafe {
            let job = CreateJobObjectW(null_mut(), null_mut());
            if job.is_null() {
                return None;
            }
            let mut info: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = zeroed();
            info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
            let ok = SetInformationJobObject(
                job,
                JobObjectExtendedLimitInformation,
                &info as *const _ as *const _,
                size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
            );
            if ok == 0 {
                CloseHandle(job);
                return None;
            }
            Some(Self { handle: job })
        }
    }

    fn assign_child(&self, child: &Child) {
        use std::os::windows::io::AsRawHandle;
        use windows_sys::Win32::System::JobObjects::AssignProcessToJobObject;
        unsafe {
            let _ = AssignProcessToJobObject(self.handle, child.as_raw_handle() as _);
        }
    }
}

#[cfg(windows)]
impl Drop for WindowsJobGuard {
    fn drop(&mut self) {
        use windows_sys::Win32::Foundation::CloseHandle;
        unsafe {
            if !self.handle.is_null() {
                CloseHandle(self.handle);
            }
        }
    }
}

fn generate_auth_token() -> String {
    let mut bytes = [0u8; 32];
    #[cfg(windows)]
    {
        use std::ptr::null_mut;
        use windows_sys::Win32::Security::Cryptography::{
            BCryptGenRandom, BCRYPT_USE_SYSTEM_PREFERRED_RNG,
        };
        unsafe {
            let status = BCryptGenRandom(
                null_mut(),
                bytes.as_mut_ptr(),
                bytes.len() as u32,
                BCRYPT_USE_SYSTEM_PREFERRED_RNG,
            );
            if status != 0 {
                fill_fallback_entropy(&mut bytes);
            }
        }
    }
    #[cfg(not(windows))]
    {
        fill_fallback_entropy(&mut bytes);
    }
    let mut hex = String::with_capacity(64);
    for b in bytes {
        hex.push_str(&format!("{:02x}", b));
    }
    hex
}

fn fill_fallback_entropy(out: &mut [u8; 32]) {
    use std::collections::hash_map::RandomState;
    use std::hash::{BuildHasher, Hasher};
    use std::time::{SystemTime, UNIX_EPOCH};

    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let pid = std::process::id() as u64;
    for chunk in 0..4 {
        let s = RandomState::new();
        let mut h = s.build_hasher();
        h.write_u128(nanos.wrapping_add(chunk as u128 * 0x9e3779b97f4a7c15));
        h.write_u64(pid);
        let val = h.finish().to_le_bytes();
        out[chunk * 8..(chunk + 1) * 8].copy_from_slice(&val);
    }
}

pub struct SidecarSupervisor {
    child: Arc<Mutex<Option<Child>>>,
    status: Arc<Mutex<KernelStatus>>,
    shutdown: Arc<Mutex<bool>>,
    reset_circuit: Arc<Mutex<bool>>,
    auth_token: String,
    #[cfg(windows)]
    job: Arc<Option<WindowsJobGuard>>,
}

impl SidecarSupervisor {
    pub fn new(port: u16) -> Self {
        let auth_token =
            std::env::var("ASM_ENGINE_AUTH_TOKEN").unwrap_or_else(|_| generate_auth_token());
        let status = KernelStatus {
            running: false,
            pid: None,
            restart_count: 0,
            rpc_url: format!("http://127.0.0.1:{}", port),
            auth_token: auth_token.clone(),
            mesh_tag: "Local\\AsmEngineMeshSHM_v1".to_string(),
            pose_tag: "Local\\AsmEnginePoseSHM_v1".to_string(),
            circuit_open: false,
            last_error: None,
        };
        Self {
            child: Arc::new(Mutex::new(None)),
            status: Arc::new(Mutex::new(status)),
            shutdown: Arc::new(Mutex::new(false)),
            reset_circuit: Arc::new(Mutex::new(false)),
            auth_token,
            #[cfg(windows)]
            job: Arc::new(WindowsJobGuard::create()),
        }
    }

    pub fn current_status(&self) -> KernelStatus {
        self.status
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    pub fn start_watchdog(&self, app: AppHandle, port: u16) {
        let child_arc = self.child.clone();
        let status_arc = self.status.clone();
        let shutdown_arc = self.shutdown.clone();
        let reset_arc = self.reset_circuit.clone();
        let auth_token = self.auth_token.clone();
        #[cfg(windows)]
        let job_arc = self.job.clone();

        // Always store STM checkpoints & demo STEP files in a user-writable app data dir
        // (avoids PermissionError crash loop when installed under read-only `C:\Program Files`)
        let data_dir = app
            .path()
            .app_local_data_dir()
            .unwrap_or_else(|_| std::env::temp_dir().join("assembly-engine-client"));
        let _ = std::fs::create_dir_all(&data_dir);
        let resource_dir = app.path().resource_dir().ok();

        thread::spawn(move || {
            let mut failure_times: Vec<Instant> = Vec::new();
            let mut backoff_ms: u64 = FAST_RESTART_MS;

            loop {
                if *shutdown_arc.lock().unwrap_or_else(|e| e.into_inner()) {
                    break;
                }

                // Check if user requested manual circuit reset
                {
                    let mut reset_guard = reset_arc.lock().unwrap_or_else(|e| e.into_inner());
                    if *reset_guard {
                        *reset_guard = false;
                        failure_times.clear();
                        backoff_ms = FAST_RESTART_MS;
                        let mut st = status_arc.lock().unwrap_or_else(|e| e.into_inner());
                        st.circuit_open = false;
                        st.last_error = None;
                    }
                }

                if status_arc.lock().unwrap_or_else(|e| e.into_inner()).circuit_open {
                    thread::sleep(Duration::from_millis(250));
                    continue;
                }

                let mut exited_abnormally = false;
                let needs_spawn = {
                    let mut guard = child_arc.lock().unwrap_or_else(|e| e.into_inner());
                    match guard.as_mut() {
                        None => true,
                        Some(c) => match c.try_wait() {
                            Ok(Some(exit_status)) => {
                                *guard = None;
                                exited_abnormally = !exit_status.success();
                                true
                            }
                            Ok(None) => false,
                            Err(_) => {
                                *guard = None;
                                exited_abnormally = true;
                                true
                            }
                        },
                    }
                };

                if exited_abnormally {
                    let now = Instant::now();
                    failure_times.retain(|t| now.duration_since(*t).as_secs() < CRASH_LOOP_WINDOW_SECS);
                    failure_times.push(now);
                    if failure_times.len() >= CRASH_LOOP_LIMIT {
                        let mut st = status_arc.lock().unwrap_or_else(|e| e.into_inner());
                        st.running = false;
                        st.circuit_open = true;
                        st.last_error = Some(format!(
                            "Kernel crashed {} times within {}s; auto-restart paused (click Restart to retry)",
                            failure_times.len(),
                            CRASH_LOOP_WINDOW_SECS
                        ));
                        let snapshot = st.clone();
                        drop(st);
                        let _ = app.emit("kernel-status", snapshot);
                        continue;
                    }
                }

                if needs_spawn {
                    match spawn_python_kernel(port, &auth_token, &data_dir, resource_dir.as_deref()) {
                        Ok(proc) => {
                            #[cfg(windows)]
                            if let Some(ref j) = *job_arc {
                                j.assign_child(&proc);
                            }
                            let pid = proc.id();
                            *child_arc.lock().unwrap_or_else(|e| e.into_inner()) = Some(proc);
                            let mut st = status_arc.lock().unwrap_or_else(|e| e.into_inner());
                            if st.pid.is_some() {
                                st.restart_count += 1;
                            }
                            st.running = true;
                            st.pid = Some(pid);
                            st.circuit_open = false;
                            st.last_error = None;
                            let snapshot = st.clone();
                            drop(st);
                            let _ = app.emit("kernel-status", snapshot);
                            backoff_ms = if failure_times.len() <= 1 {
                                FAST_RESTART_MS
                            } else {
                                (backoff_ms * 2).min(MAX_BACKOFF_MS)
                            };
                        }
                        Err(err) => {
                            let now = Instant::now();
                            failure_times.retain(|t| now.duration_since(*t).as_secs() < CRASH_LOOP_WINDOW_SECS);
                            failure_times.push(now);
                            let mut st = status_arc.lock().unwrap_or_else(|e| e.into_inner());
                            st.running = false;
                            st.last_error = Some(format!("Failed to launch Python kernel: {}", err));
                            if failure_times.len() >= CRASH_LOOP_LIMIT {
                                st.circuit_open = true;
                            }
                            let snapshot = st.clone();
                            drop(st);
                            let _ = app.emit("kernel-status", snapshot);
                            backoff_ms = (backoff_ms * 2).min(MAX_BACKOFF_MS);
                        }
                    }
                } else {
                    backoff_ms = FAST_RESTART_MS;
                }

                thread::sleep(Duration::from_millis(backoff_ms));
            }
        });
    }

    pub fn restart_now(&self) {
        *self.reset_circuit.lock().unwrap_or_else(|e| e.into_inner()) = true;
        if let Some(mut c) = self.child.lock().unwrap_or_else(|e| e.into_inner()).take() {
            let _ = c.kill();
            let _ = c.wait();
        }
    }

    pub fn stop(&self) {
        *self.shutdown.lock().unwrap_or_else(|e| e.into_inner()) = true;
        if let Some(mut c) = self.child.lock().unwrap_or_else(|e| e.into_inner()).take() {
            let _ = c.kill();
            let _ = c.wait();
        }
    }
}

fn candidate_roots(resource_dir: Option<&Path>) -> Vec<PathBuf> {
    let mut roots: Vec<PathBuf> = Vec::new();
    // Prefer Tauri bundled resource_dir first in installed release builds!
    if let Some(res) = resource_dir {
        roots.push(res.to_path_buf());
    }
    if let Ok(cwd) = std::env::current_dir() {
        roots.push(cwd);
    }
    if let Ok(exe) = std::env::current_exe() {
        let mut cur = exe.parent().map(|p| p.to_path_buf());
        for _ in 0..6 {
            if let Some(dir) = cur {
                roots.push(dir.clone());
                cur = dir.parent().map(|p| p.to_path_buf());
            } else {
                break;
            }
        }
    }
    roots
}

fn resolve_python_executable(roots: &[PathBuf]) -> PathBuf {
    if let Ok(explicit) = std::env::var("ASM_ENGINE_PYTHON") {
        return PathBuf::from(explicit);
    }
    for root in roots {
        for rel in [
            "resources/runtime/python/python.exe",
            "runtime/python/python.exe",
            ".venv/Scripts/python.exe",
        ] {
            let cand = root.join(rel);
            if cand.exists() {
                return cand;
            }
        }
    }
    PathBuf::from("python")
}

fn resolve_engine_pythonpath(roots: &[PathBuf]) -> Option<PathBuf> {
    for root in roots {
        for rel in ["resources/engine", "engine", "packages/engine/src"] {
            let cand = root.join(rel);
            if cand.join("assembly_engine").exists() {
                return Some(cand);
            }
        }
    }
    None
}

fn spawn_python_kernel(
    port: u16,
    auth_token: &str,
    data_dir: &Path,
    resource_dir: Option<&Path>,
) -> std::io::Result<Child> {
    let roots = candidate_roots(resource_dir);
    let py = resolve_python_executable(&roots);
    let checkpoint_path = data_dir.join("stm_checkpoint.json");
    let demo_dir_path = data_dir.join("demo_steps");
    let _ = std::fs::create_dir_all(&demo_dir_path);

    let mut cmd = Command::new(py);
    cmd.args([
        "-m",
        "assembly_engine.ipc.server",
        "--host",
        "127.0.0.1",
        "--port",
        &port.to_string(),
        "--checkpoint",
        &checkpoint_path.to_string_lossy(),
        "--demo-dir",
        &demo_dir_path.to_string_lossy(),
        "--mesh-tag",
        "Local\\AsmEngineMeshSHM_v1",
        "--pose-tag",
        "Local\\AsmEnginePoseSHM_v1",
    ])
    .env("ASM_ENGINE_AUTH_TOKEN", auth_token)
    .stdout(Stdio::inherit())
    .stderr(Stdio::inherit());

    if let Some(engine_src) = resolve_engine_pythonpath(&roots) {
        let joined = match std::env::var_os("PYTHONPATH") {
            Some(prev) if !prev.is_empty() => {
                let mut paths = vec![engine_src];
                paths.extend(std::env::split_paths(&prev));
                std::env::join_paths(paths).ok()
            }
            _ => Some(engine_src.into_os_string()),
        };
        if let Some(pp) = joined {
            cmd.env("PYTHONPATH", pp);
        }
    }

    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }

    cmd.spawn()
}
