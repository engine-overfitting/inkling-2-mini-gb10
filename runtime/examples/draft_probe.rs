//! Aligned proposal calibration. Evaluate a draft at every possible
//! anchor of a fixed transcript, including positions a live run skips.
//! These are off-policy predictions. Never report their cost as tok/s.
//! First input line contains the prompt prefix. Subsequent lines contain
//! a branch name, prompt suffix length, suffix IDs and response IDs.
//! DRAFT_DUMP=FILE also writes every DFlash2 table (7 x 16 IDs, then
//! 7 x 16 x 16 scores, 32-bit little endian) for tools/draft_diff.py.
#[path = "../src/gpu.rs"]
#[allow(dead_code)]
mod gpu;

use gpu::{Engine, MAX_ROWS};
use std::{
    env,
    io::{self, BufRead, Write},
    path::PathBuf,
    time::Instant,
};

fn candidate(v: &[f32; 16]) -> (usize, f32) {
    let i = (0..16).max_by(|&a, &b| v[a].total_cmp(&v[b])).unwrap();
    let p = 1.0 / v.iter().map(|&x| (x - v[i]).exp()).sum::<f32>();
    (i, p)
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = PathBuf::from(env::var_os("INKLING_SNAPSHOT").ok_or("missing snapshot")?);
    let builtin = env::var("GB10_DRAFTER").as_deref() == Ok("dspark");
    let model = if builtin {
        dir.join("mtp.safetensors")
    } else {
        PathBuf::from(env::var_os("DFLASH2").ok_or("missing DFlash2")?)
    };
    let mut lines = io::stdin().lock().lines();
    let prefix = lines
        .next()
        .ok_or("missing prompt")??
        .split_whitespace()
        .map(str::parse)
        .collect::<Result<Vec<i32>, _>>()?;
    let base = prefix.len();
    let capacity = (base + MAX_ROWS).min(gpu::LIMIT);
    if base == 0 || base >= capacity {
        return Err("invalid prefix length".into());
    }
    let mut engine = Engine::open_with(&dir, Some(&model), capacity, builtin)?;
    for (i, ids) in prefix.chunks(MAX_ROWS).enumerate() {
        engine.forward(i * MAX_ROWS, ids, 0, None)?;
    }
    engine.checkpoint(base, true)?;
    let mut dump =
        env::var_os("DRAFT_DUMP").map(std::fs::File::create).transpose()?.map(io::BufWriter::new);
    for line in lines {
        let line = line?;
        let mut parts = line.split_whitespace();
        let key = parts.next().ok_or("missing branch")?;
        let q: usize = parts.next().ok_or("missing question length")?.parse()?;
        let ids = parts.map(str::parse).collect::<Result<Vec<i32>, _>>()?;
        if q >= ids.len() || ids.len() > MAX_ROWS || base + ids.len() > capacity {
            return Err("invalid branch length".into());
        }
        engine.checkpoint(base, false)?;
        // Only taps strictly before the anchor can enter a proposal.
        // The ring holds all branch rows plus the longest draft window.
        engine.forward(base, &ids, 0, None)?;
        let mut last = 0;
        for (j, &id) in ids.iter().enumerate().take(ids.len() - 1).skip(q) {
            let pos = base + j;
            let t = Instant::now();
            let mut proposed = [0; 7];
            let mut confidence = [0.; 7];
            if builtin {
                let r = engine.recurrent(last, pos, id, &[0.; 7], 0.)?;
                for (i, row) in r.iter().enumerate() {
                    proposed[i] = row.ids[row.selected as usize];
                    confidence[i] = candidate(&row.scores).1;
                }
            } else {
                let r = engine.draft(last, pos, id)?;
                if let Some(file) = &mut dump {
                    for id in r.ids.as_flattened() {
                        file.write_all(&id.to_le_bytes())?;
                    }
                    for v in r.scores.as_flattened().as_flattened() {
                        file.write_all(&v.to_le_bytes())?;
                    }
                }
                let mut prev = 0;
                for i in 0..7 {
                    (prev, confidence[i]) = candidate(&r.scores[i][prev]);
                    proposed[i] = r.ids[i][prev];
                }
            }
            let us = t.elapsed().as_micros();
            println!("{key} {} {us} {proposed:?} {confidence:?}", j - q);
            last = pos;
        }
    }
    Ok(())
}
