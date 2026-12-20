use std::{env, path::PathBuf, process::Command};

fn main() {
    let cuda = PathBuf::from(env::var_os("CUDA_HOME").unwrap_or_else(|| "/usr/local/cuda".into()));
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    println!("cargo:rerun-if-env-changed=CUDA_HOME");
    println!("cargo:rerun-if-changed=cuda");
    let mut jobs = Vec::new();
    for unit in ["model", "moe", "attention", "dense", "draft", "sample", "screen"] {
        let src = format!("cuda/{unit}.cu");
        let obj = out.join(format!("{unit}.o"));
        let status = Command::new(cuda.join("bin/nvcc"))
            .args([
                "-O3",
                "-std=c++17",
                "-gencode=arch=compute_121a,code=sm_121a",
                "-lineinfo",
                "-Xcompiler=-fPIC",
                "--expt-relaxed-constexpr",
                "-c",
                &src,
                "-o",
            ])
            .arg(&obj)
            .spawn()
            .expect("nvcc");
        jobs.push((status, obj));
    }
    let mut ar = Command::new("ar");
    ar.arg("crs").arg(out.join("libgb10.a"));
    let mut ok = true;
    for (mut job, obj) in jobs {
        ok &= job.wait().unwrap().success();
        ar.arg(obj);
    }
    assert!(ok && ar.status().unwrap().success());
    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-search=native={}/lib64", cuda.display());
    println!("cargo:rustc-link-arg=-Wl,-rpath,{}/lib64", cuda.display());
    for lib in ["static=gb10", "cublas", "cudart", "stdc++"] {
        println!("cargo:rustc-link-lib={lib}");
    }
}
