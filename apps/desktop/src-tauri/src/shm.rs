//! Native Windows Shared Memory (mmap) zero-copy reader for ASMK v1 mesh & pose binary buffers.

const ASMK_MAGIC: &[u8; 4] = b"ASMK";
const ASMK_HEADER_SIZE: usize = 32;

#[cfg(windows)]
pub fn read_named_shm_packet(tag_name: &str) -> Result<Vec<u8>, String> {
    use std::ffi::OsStr;
    use std::os::windows::ffi::OsStrExt;
    use windows_sys::Win32::Foundation::CloseHandle;
    use windows_sys::Win32::System::Memory::{
        MapViewOfFile, OpenFileMappingW, UnmapViewOfFile, FILE_MAP_READ,
    };

    let wide: Vec<u16> = OsStr::new(tag_name)
        .encode_wide()
        .chain(std::iter::once(0))
        .collect();

    unsafe {
        let handle = OpenFileMappingW(FILE_MAP_READ, 0, wide.as_ptr());
        if handle.is_null() {
            return Err(format!("OpenFileMappingW failed for tag '{}'", tag_name));
        }

        // Map 32-byte ASMK header first to read exact total_bytes payload size
        let hdr_view = MapViewOfFile(handle, FILE_MAP_READ, 0, 0, ASMK_HEADER_SIZE);
        if hdr_view.Value.is_null() {
            CloseHandle(handle);
            return Err(format!("MapViewOfFile(header) failed for '{}'", tag_name));
        }

        let hdr_slice = std::slice::from_raw_parts(hdr_view.Value as *const u8, ASMK_HEADER_SIZE);
        if &hdr_slice[0..4] != ASMK_MAGIC {
            UnmapViewOfFile(hdr_view);
            CloseHandle(handle);
            return Err("Invalid ASMK magic in shared memory header".to_string());
        }
        let total_bytes = u32::from_le_bytes([
            hdr_slice[20],
            hdr_slice[21],
            hdr_slice[22],
            hdr_slice[23],
        ]) as usize;
        UnmapViewOfFile(hdr_view);

        if total_bytes < ASMK_HEADER_SIZE {
            CloseHandle(handle);
            return Err(format!("Corrupt ASMK total_bytes={}", total_bytes));
        }

        let full_view = MapViewOfFile(handle, FILE_MAP_READ, 0, 0, total_bytes);
        if full_view.Value.is_null() {
            CloseHandle(handle);
            return Err(format!("MapViewOfFile(full {} bytes) failed", total_bytes));
        }
        let payload = std::slice::from_raw_parts(full_view.Value as *const u8, total_bytes).to_vec();
        UnmapViewOfFile(full_view);
        CloseHandle(handle);
        Ok(payload)
    }
}

#[cfg(not(windows))]
pub fn read_named_shm_packet(_tag_name: &str) -> Result<Vec<u8>, String> {
    Err("Windows Shared Memory reader is only active on Windows targets".to_string())
}
