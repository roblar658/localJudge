use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=assets/localjudge.rc");
    println!("cargo:rerun-if-changed=assets/localjudge.ico");

    if env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows") {
        let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
        let res_obj = out_dir.join("localjudge_res.o");

        let status = Command::new("windres")
            .args([
                "-I",
                "assets",
                "assets/localjudge.rc",
                "-O",
                "coff",
                "-o",
            ])
            .arg(&res_obj)
            .status();

        match status {
            Ok(s) if s.success() => {
                println!("cargo:rustc-link-arg-bin=local-judge={}", res_obj.display());
            }
            Ok(s) => {
                println!("cargo:warning=windres avsluttet med status {}", s);
            }
            Err(e) => {
                println!("cargo:warning=Klarte ikke å kjøre windres: {}", e);
            }
        }
    }
}
