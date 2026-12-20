use crate::gpu::{self};
use crate::gpu::{Engine, VOCAB};
use std::{
    env,
    io::{self, BufRead, Write},
    path::{Path, PathBuf},
    time::Instant,
};

pub fn run() -> Result<(), String> {
    let t = Instant::now();
    let dir = PathBuf::from(env::var_os("INKLING_SNAPSHOT").ok_or("set INKLING_SNAPSHOT")?);
    let cap = env::var("GB10_CAP").map_or(Ok(gpu::LIMIT), |s| s.parse().map_err(|_| "bad capacity"))?;
    let mut e = Engine::open(&dir, None, cap)?;
    println!("READY ms={:.1}", t.elapsed().as_secs_f64() * 1000.);
    let mut pos = 0;
    let mut base = None;
    for line in io::stdin().lock().lines() {
        let line = line.map_err(|e| e.to_string())?;
        let mut a = line.split_whitespace();
        let path = a.next().ok_or("expected file")?;
        if path == "quit" {
            break;
        }
        // Several probes can branch off the same long input. The caller
        // supplies the pending ID as part of each branch's first forward.
        if path == "mark" {
            if pos == 0 {
                return Err("mark needs an existing prefix".into());
            }
            e.checkpoint(pos, true)?;
            base = Some(pos);
            println!("MARK {pos}");
            continue;
        }
        if path == "rewind" {
            pos = base.ok_or("no probe prefix")?;
            e.checkpoint(pos, false)?;
            println!("REWIND {pos}");
            continue;
        }
        if path == "mount" {
            base = None;
            let file = Path::new(a.next().ok_or("expected image")?);
            let ids = crate::image::load(&mut e, file)?;
            pos = ids.len() - 1;
            println!("MOUNT {pos} pending={}", ids[pos]);
            continue;
        }
        let rows = a.next().ok_or("expected rows")?.parse().map_err(|_| "bad rows")?;
        let ids = a.map(|s| s.parse()).collect::<Result<Vec<i32>, _>>().map_err(|_| "bad token")?;
        if path == "!" {
            if rows != ids.len() {
                return Err("timing probes check every input row".into());
            }
            let start = Instant::now();
            let best = e.greedy(pos, &ids)?;
            println!("! {best:?} {:.4} ms", start.elapsed().as_secs_f64() * 1e3);
            pos += ids.len();
            continue;
        }
        let trace = (path != "-" && !path.starts_with("@")).then_some(Path::new(path));
        if let Some(p) = trace {
            std::fs::create_dir_all(p).map_err(|e| e.to_string())?;
        }
        let start = Instant::now();
        let logits = e.forward(pos, &ids, rows, trace)?;
        pos += ids.len();
        let argmax: Vec<_> = logits
            .chunks(VOCAB)
            .map(|s| s.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0)
            .collect();
        println!("{path} {argmax:?} {:.3} ms", start.elapsed().as_secs_f64() * 1e3);
        if rows > 0 {
            let mut f = io::BufWriter::new(
                std::fs::File::create(format!("{path}.f32")).map_err(|e| e.to_string())?,
            );
            for x in logits {
                f.write_all(&x.to_le_bytes()).map_err(|e| e.to_string())?;
            }
            f.flush().map_err(|e| e.to_string())?;
        }
    }
    Ok(())
}
