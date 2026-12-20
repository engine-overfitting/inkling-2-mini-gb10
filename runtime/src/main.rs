mod gpu;
mod image;
mod probe;
mod session;

use gpu::Engine;
use session::Session;
use std::{
    env,
    io::{self, BufRead, Write},
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
        mpsc::{self, SyncSender},
    },
    thread,
    time::Instant,
};

struct Command {
    line: String,
    stop: Arc<AtomicBool>,
}

// One reader can receive a stop while the sole session is on the GPU.
// A flag belongs to a particular request. A late stop can never cancel
// the next reply, even when several commands arrive in a single read.
fn commands(input: impl BufRead, tx: SyncSender<io::Result<Command>>) {
    let mut stop = Arc::new(AtomicBool::new(false));
    for line in input.lines() {
        let line = match line {
            Ok(s) => s,
            Err(e) => {
                let _ = tx.send(Err(e));
                break;
            }
        };
        if line.trim() == "stop" {
            stop.store(true, Ordering::Relaxed);
            continue;
        }
        let quit = line.trim() == "quit";
        if matches!(line.split_whitespace().next(), Some("gen" | "ask")) {
            stop = Arc::new(AtomicBool::new(false));
        }
        if tx.send(Ok(Command { line, stop: stop.clone() })).is_err() || quit {
            break;
        }
    }
}

fn main() -> Result<(), String> {
    if env::args().nth(1).as_deref() == Some("--probe") {
        return probe::run();
    }
    let t = Instant::now();
    let dir = PathBuf::from(env::var_os("INKLING_SNAPSHOT").ok_or("set INKLING_SNAPSHOT")?);
    let external = env::var_os("DFLASH2").filter(|v| !v.is_empty()).map(PathBuf::from);
    let selected = env::var("GB10_DRAFTER").unwrap_or_else(|_| "auto".into());
    let (name, aux) = match selected.as_str() {
        "auto" if external.is_some() => ("dflash2", external),
        "auto" if dir.join("mtp.safetensors").is_file() => ("dspark", Some(dir.join("mtp.safetensors"))),
        "auto" | "none" => ("none", None),
        "dflash2" => ("dflash2", Some(external.ok_or("set DFLASH2")?)),
        "dspark" => ("dspark", Some(dir.join("mtp.safetensors"))),
        _ => return Err("invalid GB10_DRAFTER (auto, dflash2, dspark, none)".into()),
    };
    let cap = env::var("GB10_CAP").map_or(Ok(gpu::LIMIT), |s| s.parse().map_err(|_| "bad capacity"))?;
    let mut session =
        Session::new(Engine::open_with(&dir, aux.as_deref(), cap, name == "dspark")?, aux.is_some())?;
    println!(
        "READY ms={:.1} capacity={cap} draft={} drafter={name} stop=1",
        t.elapsed().as_secs_f64() * 1000.,
        aux.is_some()
    );
    let (tx, rx) = mpsc::sync_channel(1);
    thread::spawn(move || commands(io::stdin().lock(), tx));
    for cmd in rx {
        let Command { line, stop } = cmd.map_err(|e| e.to_string())?;
        if line.trim() == "quit" {
            break;
        }
        if let Err(e) = session.command(&line, &stop) {
            println!("ERR {e}");
        }
        io::stdout().flush().map_err(|e| e.to_string())?;
    }
    Ok(())
}

#[cfg(test)]
mod hardware;

#[test]
fn stop_is_bound_to_one_request() {
    let (tx, rx) = mpsc::sync_channel(8);
    commands("stop\ngen 100 1 0\nstop\nstop\nask 5 2 0 200004\nquit\n".as_bytes(), tx);
    let rows: Vec<_> = rx.into_iter().map(Result::unwrap).collect();
    assert_eq!(rows.len(), 3);
    assert!(rows[0].stop.load(Ordering::Relaxed));
    assert!(!rows[1].stop.load(Ordering::Relaxed));
    assert_eq!(rows[2].line, "quit");
}
