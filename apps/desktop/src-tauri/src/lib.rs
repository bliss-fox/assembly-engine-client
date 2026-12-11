mod shm;
mod sidecar;

use sidecar::{KernelStatus, SidecarSupervisor};
use tauri::{ipc::Response, Manager, State};

#[tauri::command]
fn kernel_status(sup: State<'_, SidecarSupervisor>) -> KernelStatus {
    sup.current_status()
}

#[tauri::command]
fn restart_kernel(sup: State<'_, SidecarSupervisor>) -> KernelStatus {
    sup.restart_now();
    sup.current_status()
}

fn validate_managed_shm_tag(tag: &str, allowed_prefix: &str) -> Result<(), String> {
    if !tag.starts_with(allowed_prefix) || tag.len() > 128 {
        return Err(format!(
            "Rejected unmanaged shared memory tag '{}' (expected prefix '{}')",
            tag, allowed_prefix
        ));
    }
    if !tag
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '\\' | '.'))
    {
        return Err("Invalid characters in shared memory tag".to_string());
    }
    Ok(())
}

/// Zero-copy binary IPC transfer of the Windows Shared Memory ASMK mesh bundle directly into WebView2 ArrayBuffer.
#[tauri::command]
fn read_shm_meshes(tag: Option<String>, sup: State<'_, SidecarSupervisor>) -> Result<Response, String> {
    let tag_name = tag.unwrap_or_else(|| sup.current_status().mesh_tag);
    validate_managed_shm_tag(&tag_name, "Local\\AsmEngineMesh")?;
    let bytes = shm::read_named_shm_packet(&tag_name)?;
    Ok(Response::new(bytes))
}

/// Zero-copy binary IPC transfer of the ~5KB per-frame ASMK pose stream directly into WebView2 ArrayBuffer.
#[tauri::command]
fn read_shm_poses(tag: Option<String>, sup: State<'_, SidecarSupervisor>) -> Result<Response, String> {
    let tag_name = tag.unwrap_or_else(|| sup.current_status().pose_tag);
    validate_managed_shm_tag(&tag_name, "Local\\AsmEnginePose")?;
    let bytes = shm::read_named_shm_packet(&tag_name)?;
    Ok(Response::new(bytes))
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    let port: u16 = std::env::var("ASM_ENGINE_PORT")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(18420);

    let supervisor = SidecarSupervisor::new(port);

    tauri::Builder::default()
        .manage(supervisor)
        .setup(move |app| {
            let sup = app.state::<SidecarSupervisor>();
            sup.start_watchdog(app.handle().clone(), port);
            Ok(())
        })
        .on_window_event(|window, event| {
            if let tauri::WindowEvent::Destroyed = event {
                let sup = window.app_handle().state::<SidecarSupervisor>();
                sup.stop();
            }
        })
        .invoke_handler(tauri::generate_handler![
            kernel_status,
            restart_kernel,
            read_shm_meshes,
            read_shm_poses,
        ])
        .run(tauri::generate_context!())
        .expect("error while running Assembly Engine Client");
}
