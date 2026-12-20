//! GB10-only integration checks. Run with the model paths configured
//! and one test thread. Synthetic prompt content is only used for tests.
use super::{
    gpu::{Engine, LIMIT, MAX_ROWS},
    image,
};
use std::{
    env, fs,
    io::{Read, Seek, SeekFrom, Write},
    path::PathBuf,
};

fn model(cap: usize) -> Engine {
    let model = PathBuf::from(env::var_os("INKLING_SNAPSHOT").unwrap());
    let draft = env::var_os("DFLASH2").filter(|s| !s.is_empty()).map(PathBuf::from);
    Engine::open(&model, draft.as_deref(), cap).unwrap()
}
fn fill(engine: &mut Engine, ids: &[i32]) {
    for (j, chunk) in ids.chunks(MAX_ROWS).enumerate() {
        engine.forward(j * MAX_ROWS, chunk, 0, None).unwrap();
    }
}
fn same(a: &[f32], b: &[f32]) {
    assert_eq!(a.len(), b.len());
    let mismatch = a.iter().zip(b).position(|(x, y)| !x.is_finite() || x.to_bits() != y.to_bits());
    if let Some(i) = mismatch {
        panic!("differ at {i}, {} versus {}", a[i], b[i]);
    }
}

#[test]
#[ignore = "requires a GB10 and the released weights"]
fn causal_rollback_wrap_and_image() {
    const POS: usize = 8192 - 5;
    let ids: Vec<i32> = (0..POS + 1).map(|i| ((i * 991 + 143) % 55_001) as i32).collect();
    let mut engine = model(17001);
    fill(&mut engine, &ids[..POS]);
    engine.checkpoint(POS, true).unwrap();
    let img = env::temp_dir().join(format!("inkling-{}-wrap.image", std::process::id()));
    image::store(&mut engine, &img, &ids).unwrap();
    assert!(image::store(&mut engine, &img, &ids).is_err());
    let mut live = [43; 16];
    live[0] = ids[POS];
    let first = engine.forward(POS, &live, 16, None).unwrap();
    // Future rows change at, before and after each ring's wrap.
    let mut altered = live;
    altered[6..].fill(222);
    let second = engine.forward(POS, &altered, 16, None).unwrap();
    same(&first[..first.len() * 6 / 16], &second[..first.len() * 6 / 16]);
    assert_ne!(&first[first.len() / 2..], &second[second.len() / 2..]);
    let next = engine.forward(POS + 3, &live[..8], 8, None).unwrap();
    engine.checkpoint(POS, false).unwrap();
    engine.forward(POS, &live, 16, None).unwrap();
    let replay = engine.forward(POS + 3, &live[..8], 8, None).unwrap();
    same(&next, &replay);
    let mut pos = POS + 11;
    for _ in 0..2 {
        engine.forward(pos, &vec![7; 4096], 0, None).unwrap();
        pos += 4096;
    }
    engine.checkpoint(POS, false).unwrap();
    same(&first, &engine.forward(POS, &live, 16, None).unwrap());
    let want = engine.forward(POS, &live[..4], 4, None).unwrap();
    drop(engine);
    // Use a different cache pitch. Only live rows may be restored.
    let mut fresh = model(9217);
    assert_eq!(image::load(&mut fresh, &img).unwrap(), ids);
    same(&first, &fresh.forward(POS, &live, 16, None).unwrap());
    same(&want, &fresh.forward(POS, &live[..4], 4, None).unwrap());
    let mut f = fs::OpenOptions::new().read(true).write(true).open(&img).unwrap();
    f.seek(SeekFrom::End(-1)).unwrap();
    let mut b = [0u8; 1];
    f.read_exact(&mut b).unwrap();
    f.seek(SeekFrom::End(-1)).unwrap();
    f.write_all(&[b[0] ^ 0x20]).unwrap();
    assert!(image::load(&mut fresh, &img).unwrap_err().contains("checksum"));
    same(&want, &fresh.forward(POS, &live[..4], 4, None).unwrap());
    f.set_len(42).unwrap();
    assert!(image::load(&mut fresh, &img).is_err());
    drop(f);
    fs::remove_file(&img).unwrap();
    assert!(fresh.forward(9217, &[7], 1, None).is_err());
    assert!(fresh.forward(0, &[-1], 1, None).is_err());
    assert!(fresh.forward(0, &[200058], 1, None).is_err());
    assert!(fresh.forward(0, &[1], 2, None).is_err());
    assert!(fresh.forward(LIMIT, &[], 0, None).is_err());
}

#[test]
#[ignore = "requires the released checkpoints and a GB10"]
fn draft_distributions_after_rewind() {
    let root = PathBuf::from(env::var_os("INKLING_SNAPSHOT").unwrap());
    let mut models = vec![];
    if let Some(external) = env::var_os("DFLASH2").filter(|p| !p.is_empty()) {
        models.push((PathBuf::from(external), false));
    }
    let builtin = root.join("mtp.safetensors");
    if builtin.is_file() {
        models.push((builtin, true));
    }
    let ids: Vec<_> = (0..4096 + 29).map(|i| (i * 917 + 2) % 197000).collect();
    let pos = ids.len();
    for (path, builtin) in models {
        let mut e = Engine::open_with(&root, Some(&path), 16384, builtin).unwrap();
        fill(&mut e, &ids);
        e.checkpoint(pos, true).unwrap();
        let inspect = |e: &mut Engine, at| -> Vec<i32> {
            if builtin {
                let draws = [0., 0.17, 0.72, 0.19, 0.51, 0.9, 0.999];
                let rows = e.recurrent(0, at, 385, &draws, 0.8).unwrap();
                rows.iter()
                    .zip(draws)
                    .map(|(row, draw)| {
                        let z = row.scores.map(|x| ((x - row.scores[0]) / 0.8).exp());
                        let mass = z.iter().sum::<f32>();
                        for (j, p) in z.iter().enumerate() {
                            assert!((row.q[j] - p / mass).abs() < 1e-5);
                            assert!(!row.ids[..j].contains(&row.ids[j]));
                        }
                        let pick = row.selected as usize;
                        let start = row.q[..pick].iter().sum::<f32>();
                        assert!(draw >= start - 1e-6 && draw <= start + row.q[pick] + 1e-6);
                        row.ids[pick]
                    })
                    .collect()
            } else {
                let scores = e.draft(0, at, 385).unwrap();
                for row in scores.scores.iter().flatten() {
                    assert!(row.iter().all(|a| a.is_finite() && a.abs() <= 30.001));
                }
                scores.ids.iter().flatten().copied().collect()
            }
        };
        let first = inspect(&mut e, pos);
        e.forward(pos, &ids[..4096], 0, None).unwrap();
        let _ = inspect(&mut e, pos + 4096);
        e.checkpoint(pos, false).unwrap();
        assert_eq!(first, inspect(&mut e, pos));
    }
}
