//! Copy this adapter into the *exported control*'s runtime/examples.
//! It depends on inkling_rt. The GB10 worker never links the control.
use inkling_rt::{
    arena::NoEviction,
    cuda,
    fwd::{self, Arith::Fast, Engine, Modes},
    kv::Dtype,
};
use std::{
    env, fs,
    io::{self, BufRead, Write},
};

struct Capture<'a>(&'a str);

impl fwd::Probe for Capture<'_> {
    fn point(&mut self, name: &str, visit: Option<usize>, t: &fwd::DevTensor) {
        let mut bytes = vec![0; t.bytes()];
        cuda::memcpy_dtoh(&mut bytes, t.ptr).expect("copy reference tensor");
        let file = format!("{}/{}-{name}-{:?}", self.0, visit.unwrap_or(99), t.dt);
        fs::write(file, bytes).expect("write reference tensor");
    }
}

fn main() -> Result<(), String> {
    let dir = env::var_os("INKLING_SNAPSHOT").ok_or("set INKLING_SNAPSHOT")?;
    let layout = fwd::full_config(
        dir.into(),
        Dtype::Bf16,
        65536,
        2048,
        (0..24).collect(),
        29000,
    );
    let mut engine = Engine::new_exact_unembed(layout)?;
    engine.modes = Modes {
        projections: Fast,
        experts: Fast,
        unembedding: Fast,
        global_attention: Fast,
        local_attention: Fast,
        small_ops: Fast,
    };
    for line in io::stdin().lock().lines() {
        let line = line.map_err(|e| e.to_string())?;
        let mut words = line.split_whitespace();
        let name = words.next().ok_or("missing name")?;
        if !name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"-_@".contains(&b))
        {
            return Err("invalid capture name".into());
        }
        let rows: usize = words
            .next()
            .ok_or("missing count")?
            .parse()
            .map_err(|_| "bad count")?;
        let ids: Vec<u32> = words
            .map(str::parse)
            .collect::<Result<_, _>>()
            .map_err(|_| "bad token")?;
        if ids.is_empty()
            || ids.len() > 2048
            || rows > ids.len()
            || ids.iter().any(|&x| x >= 200058)
        {
            return Err("check chunk and output sizes".into());
        }
        let mut capture = Capture(name);
        let mut observer: Option<&mut dyn fwd::Probe> = None;
        if name != "-" && !name.starts_with('@') {
            fs::create_dir(name).map_err(|e| e.to_string())?;
            observer = Some(&mut capture);
        }
        engine.forward(&ids, rows.max(1), &mut observer, &mut NoEviction)?;
        if rows != 0 {
            let file = fs::File::create_new(format!("{name}.f32")).map_err(|e| e.to_string())?;
            let mut out = io::BufWriter::new(file);
            for x in engine.logits_host(rows)? {
                out.write_all(&x.to_le_bytes()).map_err(|e| e.to_string())?;
            }
            out.flush().map_err(|e| e.to_string())?;
        }
    }
    Ok(())
}
