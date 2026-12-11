//! Background Python 3.12 + OCCT 7.9 Sidecar Process Supervisor with <200ms Crash Auto-Recovery.

use serde::Serialize;
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;
use tauri::{AppHandle, Emitter};

#[derive(Debug, Clone, Serialize)]
pub struct KernelStatus {
    pub running: bool,
    pub pid: Option<u32>,
    pub restart_count: u32,
    pub rpc_url: String,
    pub mesh_tag: String,
    pub pose_tag: String,
}

pub struct SidecarSupervisor {
    child: Arc<Mutex<Option<Child>>>,
    status: Arc<Mutex<KernelStatus>>,
    shutdown: Arc<Mutex<bool>>,
}

impl SidecarSupervisor {
    pub fn new(port: u16) -> Self {
        let status = KernelStatus {
            running: false,
            pid: None,
            restart_count: 0,
            rpc_url: format!("http://127.0.0.1:{}", port),
            mesh_tag: "Local\\AsmEngineMeshSHM_v1".to_string(),
            pose_tag: "Local\\AsmEnginePoseSHM_v1".to_string(),
        };
        Self {
            child: Arc::new(Mutex::new(None)),
            status: Arc::new(Mutex::new(status)),
            shutdown: Arc::new(Mutex::new(false)),
        }
    }

    pub fn current_status(&self) -> KernelStatus {
        self.status.lock().unwrap().clone()
    }

    pub fn start_watchdog(&self, app: AppHandle, port: u16) {
        let child_arc = self.child.clone();
        let status_arc = self.status.clone();
        let shutdown_arc = self.shutdown.clone();

        thread::spawn(move || loop {
            if *shutdown_arc.lock().unwrap() {
                break;
            }

            let needs_spawn = {
                let mut guard = child_arc.lock().unwrap();
                match guard.as_mut() {
                    None => true,
                    Some(c) => match c.try_wait() {
                        Ok(Some(_exit_status)) => {
                            *guard = None;
                            true
                        }
                        Ok(None) => false,
                        Err(_) => {
                            *guard = None;
                            true
                        }
                    },
                }
            };

            if needs_spawn {
                if let Ok(proc) = spawn_python_kernel(port) {
                    let pid = proc.id();
                    *child_arc.lock().unwrap() = Some(proc);
                    let mut st = status_arc.lock().unwrap();
                    if st.pid.is_some() {
                        st.restart_count += 1;
                    }
                    st.running = true;
                    st.pid = Some(pid);
                    let snapshot = st.clone();
                    drop(st);
                    let _ = app.emit("kernel-status", snapshot);
                } else {
                    let mut st = status_arc.lock().unwrap();
                    st.running = false;
                    let snapshot = st.clone();
                    drop(st);
                    let _ = app.emit("kernel-status", snapshot);
                }
            }

            // 150ms watchdog interval -> <0.2s auto-restart on abnormal exit!
            thread::sleep(Duration::from_millis(150));
        });
    }

    pub fn restart_now(&self) {
        if let Some(mut c) = self.child.lock().unwrap().take() {
            let _ = c.kill();
            let _ = c.wait();
        }
    }

    pub fn stop(&self) {
        *self.shutdown.lock().unwrap() = true;
        if let Some(mut c) = self.child.lock().unwrap().take() {
            let _ = c.kill();
            let _ = c.wait();
        }
    }
}

fn resolve_python_executable() -> PathBuf {
    if let Ok(explicit) = std::env::var("ASM_ENGINE_PYTHON") {
        return PathBuf::from(explicit);
    }
    // Check relative to current working directory AND ancestor directories of the executable
    let mut roots: Vec<PathBuf> = Vec::new();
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
    for root in roots {
        for rel in ["runtime/python/python.exe", ".venv/Scripts/python.exe"] {
            let cand = root.join(rel);
            if cand.exists() {
                return cand;
            }
        }
    }
    PathBuf::from("python")
}

fn spawn_python_kernel(port: u16) -> std::io::Result<Child> {
    let py = resolve_python_executable();
    Command::new(py)
        .args([
            "-m",
            "assembly_engine.ipc.server",
            "--host",
            "127.0.0.1",
            "--port",
            &port.to_string(),
            "--mesh-tag",
            "Local\\AsmEngineMeshSHM_v1",
            "--pose-tag",
            "Local\\AsmEnginePoseSHM_v1",
        ])
        .stdout(Stdio::inherit())
        .stderr(Stdio::inherit())
        .spawn()
}
