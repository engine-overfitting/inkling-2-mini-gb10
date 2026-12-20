//! Session images for trusted, local files. The first section is the
//! canonical token log, followed by the CUDA runtime's live cache spans.
use crate::gpu::{Engine, VOCAB};
use std::fs::{File, OpenOptions};
use std::io::{Read, Write};
use std::os::unix::fs::OpenOptionsExt;
use std::path::Path;

const MAGIC: [u8; 8] = *b"GB10I001";
const HEADER: u64 = 24;

fn checksum(ids: &[i32]) -> u64 {
    ids.iter().fold(0xcbf29ce484222325, |s, x| (s ^ *x as u64).wrapping_mul(0x100000001b3))
}
fn integer(file: &mut impl Read) -> Result<u64, String> {
    let mut b = [0u8; 8];
    file.read_exact(&mut b).map_err(|e| e.to_string())?;
    Ok(u64::from_le_bytes(b))
}
fn write_log(file: &mut impl Write, ids: &[i32]) -> Result<(), String> {
    let mut log = Vec::with_capacity(HEADER as usize + ids.len() * 4);
    log.extend_from_slice(&MAGIC);
    log.extend_from_slice(&(ids.len() as u64).to_le_bytes());
    log.extend_from_slice(&checksum(ids).to_le_bytes());
    for id in ids {
        log.extend_from_slice(&id.to_le_bytes());
    }
    file.write_all(&log).map_err(|e| e.to_string())
}
fn read_log(file: &mut impl Read, capacity: usize) -> Result<Vec<i32>, String> {
    if integer(file)? != u64::from_le_bytes(MAGIC) {
        return Err("unrecognized image".into());
    }
    let len = integer(file)?;
    if !(1..=capacity as u64).contains(&len) {
        return Err("image outside context capacity".into());
    }
    let digest = integer(file)?;
    let mut data = vec![0u8; len as usize * 4];
    file.read_exact(&mut data).map_err(|e| e.to_string())?;
    let ids: Vec<_> = data.as_chunks::<4>().0.iter().copied().map(i32::from_le_bytes).collect();
    if checksum(&ids) != digest || ids.iter().any(|&id| !(0..VOCAB as i32).contains(&id)) {
        return Err("corrupt token log".into());
    }
    Ok(ids)
}

pub fn store(engine: &mut Engine, path: &Path, ids: &[i32]) -> Result<(), String> {
    if ids.is_empty() {
        return Err("empty session".into());
    }
    // Publish with an atomic no-replace link only after a successful sync.
    // All partial files are private and live on the destination filesystem.
    let mut name = path.as_os_str().to_owned();
    name.push(format!(".part-{}", std::process::id()));
    let mut f = OpenOptions::new()
        .create_new(true)
        .write(true)
        .mode(0o600)
        .open(&name)
        .map_err(|e| e.to_string())?;
    let result: Result<(), String> = (|| {
        write_log(&mut f, ids)?;
        engine.image(&f, ids.len() - 1, HEADER + ids.len() as u64 * 4, true)?;
        f.sync_all().map_err(|e| e.to_string())?;
        std::fs::hard_link(&name, path).map_err(|e| e.to_string())?;
        Ok(())
    })();
    drop(f);
    let cleanup = std::fs::remove_file(&name);
    result?;
    cleanup.map_err(|e| e.to_string())
}
pub fn load(engine: &mut Engine, path: &Path) -> Result<Vec<i32>, String> {
    let mut file = File::open(path).map_err(|e| e.to_string())?;
    if !file.metadata().map_err(|e| e.to_string())?.is_file() {
        return Err("expected regular image file".into());
    }
    let ids = read_log(&mut file, engine.capacity)?;
    engine.image(&file, ids.len() - 1, HEADER + ids.len() as u64 * 4, false)?;
    Ok(ids)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn corrupted_and_truncated_logs() {
        let ids = [0, 1234, VOCAB as i32 - 1];
        let mut bytes = vec![];
        write_log(&mut bytes, &ids).unwrap();
        assert_eq!(read_log(&mut bytes.as_slice(), 3).unwrap(), ids);
        assert!(read_log(&mut bytes.as_slice(), 2).is_err());
        for size in 0..bytes.len() {
            assert!(read_log(&mut &bytes[..size], 3).is_err());
        }
        for i in 0..bytes.len() {
            bytes[i] ^= 1;
            assert!(read_log(&mut bytes.as_slice(), 3).is_err());
            bytes[i] ^= 1;
        }
    }
}
