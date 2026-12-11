//! Native Windows Shared Memory (mmap) Seqlock-protected reader for ASMK v1 mesh & pose binary buffers.

const ASMK_MAGIC: &[u8; 4] = b"ASMK";
const ASMK_HEADER_SIZE: usize = 32;
const ASMK_SEQ_OFFSET: usize = 28;
const MAX_SHM_PACKET_BYTES: usize = 128 * 1024 * 1024; // 128 MB hard safety ceiling
const MAX_SEQLOCK_RETRIES: usize = 8;

#[cfg(windows)]
#[inline]
unsafe fn read_u32_le_volatile(base: *const u8, offset: usize) -> u32 {
    let mut b = [0u8; 4];
    for i in 0..4 {
        b[i] = std::ptr::read_volatile(base.add(offset + i));
    }
    u32::from_le_bytes(b)
}

#[cfg(windows)]
pub fn read_named_shm_packet(tag_name: &str) -> Result<Vec<u8>, String> {
    use std::ffi::OsStr;
    use std::os::windows::ffi::OsStrExt;
    use std::sync::atomic::{fence, Ordering};
    use std::thread;
    use std::time::Duration;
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

        let result = (|| -> Result<Vec<u8>, String> {
            for attempt in 0..MAX_SEQLOCK_RETRIES {
                // 1. Read Seqlock commit_seq FIRST via volatile read + Acquire fence before inspecting header fields
                let hdr_view = MapViewOfFile(handle, FILE_MAP_READ, 0, 0, ASMK_HEADER_SIZE);
                if hdr_view.Value.is_null() {
                    return Err(format!("MapViewOfFile(header) failed for '{}'", tag_name));
                }

                let hdr_ptr = hdr_view.Value as *const u8;
                let seq_before = read_u32_le_volatile(hdr_ptr, ASMK_SEQ_OFFSET);
                fence(Ordering::Acquire);

                if (seq_before & 1) != 0 {
                    UnmapViewOfFile(hdr_view);
                    if attempt + 1 < MAX_SEQLOCK_RETRIES {
                        thread::sleep(Duration::from_millis(1));
                        continue;
                    }
                    return Err("Shared memory writer stayed busy (odd commit_seq)".to_string());
                }

                let magic_ok = [
                    std::ptr::read_volatile(hdr_ptr),
                    std::ptr::read_volatile(hdr_ptr.add(1)),
                    std::ptr::read_volatile(hdr_ptr.add(2)),
                    std::ptr::read_volatile(hdr_ptr.add(3)),
                ] == *ASMK_MAGIC;
                let total_bytes = read_u32_le_volatile(hdr_ptr, 20) as usize;
                fence(Ordering::Acquire);
                let seq_hdr_after = read_u32_le_volatile(hdr_ptr, ASMK_SEQ_OFFSET);
                UnmapViewOfFile(hdr_view);

                if seq_hdr_after != seq_before {
                    if attempt + 1 < MAX_SEQLOCK_RETRIES {
                        thread::sleep(Duration::from_millis(1));
                        continue;
                    }
                    return Err("Shared memory header changed concurrently during read".to_string());
                }
                if !magic_ok {
                    return Err("Invalid ASMK magic in shared memory header".to_string());
                }
                if !(ASMK_HEADER_SIZE..=MAX_SHM_PACKET_BYTES).contains(&total_bytes) {
                    return Err(format!(
                        "ASMK total_bytes={} outside safe range [{}..{}]",
                        total_bytes, ASMK_HEADER_SIZE, MAX_SHM_PACKET_BYTES
                    ));
                }

                // 2. Map full packet, copy snapshot, then Acquire fence + volatile post-check of commit_seq
                let full_view = MapViewOfFile(handle, FILE_MAP_READ, 0, 0, total_bytes);
                if full_view.Value.is_null() {
                    return Err(format!("MapViewOfFile(full {} bytes) failed", total_bytes));
                }
                let full_ptr = full_view.Value as *const u8;
                let payload = std::slice::from_raw_parts(full_ptr, total_bytes).to_vec();
                fence(Ordering::Acquire);
                let seq_after = read_u32_le_volatile(full_ptr, ASMK_SEQ_OFFSET);
                UnmapViewOfFile(full_view);

                let payload_seq = u32::from_le_bytes([
                    payload[ASMK_SEQ_OFFSET],
                    payload[ASMK_SEQ_OFFSET + 1],
                    payload[ASMK_SEQ_OFFSET + 2],
                    payload[ASMK_SEQ_OFFSET + 3],
                ]);

                if seq_after == seq_before && payload_seq == seq_before && (seq_after & 1) == 0 {
                    return Ok(payload);
                }

                // Concurrent write occurred during copy -> retry cleanly
                if attempt + 1 < MAX_SEQLOCK_RETRIES {
                    thread::sleep(Duration::from_millis(1));
                }
            }
            Err("Exceeded Seqlock retry budget while reading shared memory".to_string())
        })();

        CloseHandle(handle);
        result
    }
}

#[cfg(not(windows))]
pub fn read_named_shm_packet(_tag_name: &str) -> Result<Vec<u8>, String> {
    Err("Windows Shared Memory reader is only active on Windows targets".to_string())
}
