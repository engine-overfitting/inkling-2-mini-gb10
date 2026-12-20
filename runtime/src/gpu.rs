use std::ffi::{CStr, CString, c_char, c_void};
use std::os::fd::AsRawFd;
use std::path::Path;
use std::ptr::null;

pub const VOCAB: usize = 200_058;
pub const MAX_ROWS: usize = 4096;
pub const MAX_CHECK: usize = 16;
pub const LIMIT: usize = 1_048_576;
type Raw = *mut c_void;
unsafe extern "C" {
    fn gb_open(path: *const c_char, draft: *const c_char, capacity: i32, builtin: bool) -> Raw;
    fn gb_close(p: Raw);
    fn gb_image(p: Raw, pos: i32, fd: i32, offset: u64, save: bool) -> i32;
    fn gb_error() -> *const c_char;
    fn gb_eval(
        p: Raw,
        pos: i32,
        ids: *const i32,
        n: i32,
        rows: i32,
        trace: *const c_char,
        output: *mut f32,
        greedy: bool,
    ) -> i32;
}
fn error() -> String {
    unsafe { CStr::from_ptr(gb_error()).to_string_lossy().into_owned() }
}
fn cpath(path: &Path) -> Result<CString, String> {
    CString::new(path.as_os_str().as_encoded_bytes()).map_err(|_| "invalid path".to_string())
}

pub struct Engine {
    handle: Raw,
    pub capacity: usize,
    pub builtin: bool,
}
impl Engine {
    pub fn open(dir: &Path, draft: Option<&Path>, capacity: usize) -> Result<Self, String> {
        Self::open_with(dir, draft, capacity, false)
    }
    pub fn open_with(
        dir: &Path,
        draft: Option<&Path>,
        capacity: usize,
        builtin: bool,
    ) -> Result<Self, String> {
        let main = cpath(&dir.join("model-00001-of-00001.safetensors"))?;
        let draft = draft.map(cpath).transpose()?;
        if !(1..=LIMIT).contains(&capacity) {
            return Err("bad capacity".into());
        }
        let handle = unsafe {
            gb_open(main.as_ptr(), draft.as_ref().map_or(null(), |s| s.as_ptr()), capacity as i32, builtin)
        };
        if handle.is_null() {
            return Err(error());
        }
        Ok(Self { handle, capacity, builtin })
    }
    pub fn forward(
        &mut self,
        pos: usize,
        ids: &[i32],
        rows: usize,
        trace: Option<&Path>,
    ) -> Result<Vec<f32>, String> {
        if ids.is_empty()
            || ids.len() > MAX_ROWS
            || pos > self.capacity.saturating_sub(ids.len())
            || ids.iter().any(|&t| t < 0 || t as usize >= VOCAB)
            || rows > MAX_CHECK
            || rows > ids.len()
        {
            return Err("invalid tokens or dimensions".into());
        }
        let mut logits = vec![0.; rows * VOCAB];
        let trace = trace.map(cpath).transpose()?;
        let status = unsafe {
            gb_eval(
                self.handle,
                pos as i32,
                ids.as_ptr(),
                ids.len() as i32,
                rows as i32,
                trace.as_ref().map_or(null(), |t| t.as_ptr()),
                logits.as_mut_ptr(),
                false,
            )
        };
        if status != 0 {
            return Err(error());
        }
        Ok(logits)
    }
    pub fn image(
        &mut self,
        file: &std::fs::File,
        pos: usize,
        offset: u64,
        save: bool,
    ) -> Result<(), String> {
        if pos >= self.capacity {
            return Err("image position exceeds capacity".into());
        }
        if unsafe { gb_image(self.handle, pos as i32, file.as_raw_fd(), offset, save) } != 0 {
            return Err(error());
        }
        Ok(())
    }
}
impl Drop for Engine {
    fn drop(&mut self) {
        unsafe {
            gb_close(self.handle);
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct MarkovRow {
    pub ids: [i32; 16],
    pub scores: [f32; 16],
    pub q: [f32; 16],
    pub selected: i32,
}
#[repr(C)]
pub struct Scores {
    pub ids: [[i32; 16]; 7],
    pub scores: [[[f32; 16]; 16]; 7],
}
#[derive(Clone, Copy, Default)]
#[repr(C)]
pub struct Offer {
    pub token: i32,
    pub count: i32,
    pub ids: [i32; 16],
    pub q: [f32; 16],
    pub accept: f32,
    pub draw: f32,
}
unsafe extern "C" {
    fn gb_recur(
        p: Raw,
        start: i32,
        pos: i32,
        token: i32,
        draws: *const f32,
        temp: f32,
        out: *mut MarkovRow,
    ) -> i32;
    fn gb_propose(p: Raw, start: i32, pos: i32, token: i32, scores: *mut Scores) -> i32;
    fn gb_pick(p: Raw, n: i32, temp: f32, offers: *const Offer, out: *mut i32) -> i32;
}
impl Engine {
    pub fn recurrent(
        &mut self,
        start: usize,
        pos: usize,
        token: i32,
        draws: &[f32; 7],
        temperature: f32,
    ) -> Result<[MarkovRow; 7], String> {
        let mut rows = [MarkovRow::default(); 7];
        if unsafe {
            gb_recur(
                self.handle,
                start as i32,
                pos as i32,
                token,
                draws.as_ptr(),
                temperature,
                rows.as_mut_ptr(),
            )
        } != 0
        {
            return Err(error());
        }
        for row in &rows {
            if !(0..16).contains(&row.selected)
                || row.ids.iter().any(|&id| !(0..VOCAB as i32).contains(&id))
                || row.q.iter().any(|&p| !(0.0..=1.0).contains(&p))
                || (row.q.iter().sum::<f32>() - 1.).abs() > 1e-5
            {
                return Err("invalid recurrent proposal".into());
            }
        }
        Ok(rows)
    }
    pub fn draft(&mut self, start: usize, pos: usize, token: i32) -> Result<Scores, String> {
        let mut scores = Scores { ids: [[0; 16]; 7], scores: [[[0.; 16]; 16]; 7] };
        if unsafe { gb_propose(self.handle, start as i32, pos as i32, token, &mut scores) } != 0 {
            return Err(error());
        }
        Ok(scores)
    }
    pub fn check(
        &mut self,
        pos: usize,
        ids: &[i32],
        proposals: &[Offer],
        temp: f32,
    ) -> Result<Vec<i32>, String> {
        let out = self.evaluate(pos, ids, proposals, temp)?;
        let mut tokens = Vec::new();
        for (offer, id) in proposals.iter().zip(out) {
            let accepted = if temp == 0. { offer.count > 0 && offer.token == id } else { id == -1 };
            let next = if accepted { offer.token } else { id };
            if !(0..VOCAB as i32).contains(&next) {
                return Err("invalid sampling result".into());
            }
            tokens.push(next);
            if !accepted {
                break;
            }
        }
        Ok(tokens)
    }
    pub fn greedy(&mut self, pos: usize, ids: &[i32]) -> Result<Vec<i32>, String> {
        if ids.len() > MAX_CHECK {
            return Err("too many verify rows".into());
        }
        self.evaluate(pos, ids, &[Offer::default(); MAX_CHECK][..ids.len()], 0.)
    }
    fn evaluate(
        &mut self,
        pos: usize,
        ids: &[i32],
        proposals: &[Offer],
        temp: f32,
    ) -> Result<Vec<i32>, String> {
        let n = ids.len();
        if !(1..=MAX_ROWS).contains(&n)
            || proposals.len() > MAX_CHECK
            || proposals.len() > n
            || ids.iter().any(|&i| !(0..VOCAB as i32).contains(&i))
            || pos > self.capacity.saturating_sub(n)
        {
            return Err("bad forward".into());
        }
        let rows = proposals.len() as i32;
        if unsafe {
            gb_eval(
                self.handle,
                pos as i32,
                ids.as_ptr(),
                n as i32,
                rows,
                null(),
                std::ptr::null_mut(),
                temp == 0.,
            )
        } != 0
        {
            return Err(error());
        }
        if rows == 0 {
            return Ok(vec![]);
        }
        let mut out = vec![0; rows as usize];
        if unsafe { gb_pick(self.handle, rows, temp, proposals.as_ptr(), out.as_mut_ptr()) } != 0 {
            return Err(error());
        }
        Ok(out)
    }
}
unsafe extern "C" {
    fn gb_checkpoint(p: Raw, pos: i32, save: bool) -> i32;
}
impl Engine {
    pub fn checkpoint(&mut self, pos: usize, save: bool) -> Result<(), String> {
        if unsafe { gb_checkpoint(self.handle, pos as i32, save) } != 0 {
            return Err(error());
        }
        Ok(())
    }
}
