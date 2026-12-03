use std::{
    env, fs,
    path::{Path, PathBuf},
    process::Command,
};

const DEVICE_SOURCE: &str = "galagern/device/src/lib.rs";
const PTX_FILE: &str = "galagern_device.ptx";
const CUBIN_FILE: &str = "galagern_device.cubin";
const TOOLCHAIN_ENV: &str = "YAE_GALAGERN_GPU_TOOLCHAIN";
const PTXAS_ENV: &str = "YAE_GALAGERN_PTXAS";
const ARTIFACT_ENV: &str = "YAE_GALAGERN_GPU_ARTIFACT";
const DEVICE_TOOLCHAIN: &str = "nightly-2026-02-11";

fn main() {
    println!("cargo:rustc-check-cfg=cfg(galagern_rust_ptx)");
    println!("cargo:rustc-check-cfg=cfg(galagern_rust_cubin)");
    println!("cargo:rerun-if-env-changed={TOOLCHAIN_ENV}");
    println!("cargo:rerun-if-env-changed={PTXAS_ENV}");
    println!("cargo:rerun-if-env-changed={ARTIFACT_ENV}");
    println!("cargo:rerun-if-changed=galagern/device");
    println!("cargo:rerun-if-changed=galagern/abi.rs");
    println!("cargo:rerun-if-changed=galagern/atlas_program.rs");
    println!("cargo:rerun-if-changed=galagern/yae1.rs");
    println!("cargo:rerun-if-changed=galagern/html_atlas.rs");
    println!("cargo:rerun-if-changed=galagern/html_draw.rs");
    println!("cargo:rerun-if-changed=galagern/css_paint.rs");
    if env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("windows") {
        assert!(
            matches!(
                env::var(ARTIFACT_ENV).as_deref(),
                Err(env::VarError::NotPresent) | Ok("off")
            ),
            "Galagern CUDA artifacts require a Windows target"
        );
        println!("cargo:rustc-env=YAE_GALAGERN_BUILT_ARTIFACT=off");
        return;
    }

    let assembler = env::var_os(PTXAS_ENV);
    let artifact = env::var(ARTIFACT_ENV).unwrap_or_else(|error| match error {
        env::VarError::NotPresent if assembler.is_some() => "cubin".to_owned(),
        env::VarError::NotPresent => "ptx".to_owned(),
        env::VarError::NotUnicode(_) => panic!("{ARTIFACT_ENV} must be off, ptx, or cubin"),
    });
    match artifact.as_str() {
        "off" | "ptx" | "cubin" => {}
        _ => panic!("{ARTIFACT_ENV} must be off, ptx, or cubin"),
    }
    println!("cargo:rustc-env=YAE_GALAGERN_BUILT_ARTIFACT={artifact}");
    if artifact == "off" {
        return;
    }

    let output = PathBuf::from(env::var_os("OUT_DIR").expect("Cargo sets OUT_DIR"));
    let toolchain = env::var(TOOLCHAIN_ENV).unwrap_or_else(|_| DEVICE_TOOLCHAIN.to_owned());
    build_device(&toolchain, &output)
        .unwrap_or_else(|error| panic!("Galagern GPU build with {toolchain}: {error}"));
    println!("cargo:rustc-cfg=galagern_rust_ptx");
    if artifact == "cubin" {
        let assembler = assembler
            .as_deref()
            .unwrap_or_else(|| std::ffi::OsStr::new("ptxas"));
        let assembler_path = Path::new(assembler);
        if assembler_path.is_file() {
            println!("cargo:rerun-if-changed={}", assembler_path.display());
        } else {
            println!("cargo:rerun-if-env-changed=PATH");
        }
        assemble_device(assembler, &output)
            .unwrap_or_else(|error| panic!("Galagern CUDA assembly: {error}"));
        println!("cargo:rustc-cfg=galagern_rust_cubin");
    }
    println!("cargo:warning=Galagern device: {artifact} for sm_120 ({toolchain})");
}

fn assemble_device(assembler: &std::ffi::OsStr, output: &Path) -> Result<(), String> {
    let ptx = output.join(PTX_FILE);
    // The CUDA driver uses a C string for PTX. Pass an ordinary text file to ptxas.
    let text_path = output.join("galagern_device_assembly.ptx");
    let bytes = fs::read(ptx).map_err(|error| error.to_string())?;
    let text = bytes
        .strip_suffix(&[0])
        .ok_or("PTX is missing its terminator")?;
    fs::write(&text_path, text).map_err(|error| error.to_string())?;
    let cubin = output.join(CUBIN_FILE);
    if cubin.exists() {
        fs::remove_file(&cubin).map_err(|error| error.to_string())?;
    }
    let result = Command::new(assembler)
        .args(["--gpu-name", "sm_120"])
        .arg(&text_path)
        .arg("-o")
        .arg(&cubin)
        .output()
        .map_err(|error| error.to_string())?;
    if !result.status.success() {
        return Err(String::from_utf8_lossy(&result.stderr).trim().to_owned());
    }
    let bytes = fs::read(&cubin).map_err(|error| error.to_string())?;
    if !bytes.starts_with(b"\x7fELF") {
        return Err("ptxas did not produce an ELF CUBIN".to_owned());
    }
    Ok(())
}

fn build_device(toolchain: &str, output: &Path) -> Result<(), String> {
    let detected = rustc(toolchain, |command| {
        command.args(["--print", "sysroot"]);
    })?;
    let rust_src = Path::new(detected.trim()).join("lib/rustlib/src/rust/library");
    let core_source = rust_src.join("core/src/lib.rs");
    let builtins_source = rust_src.join("compiler-builtins/compiler-builtins/src/lib.rs");
    if !core_source.is_file() || !builtins_source.is_file() {
        return Err("rust-src with the bundled compiler_builtins is required".to_owned());
    }
    println!("cargo:rerun-if-changed={}", core_source.display());
    println!("cargo:rerun-if-changed={}", builtins_source.display());

    // Assemble a minimal GPU sysroot offline. Cargo build-std resolves dependencies
    // of the full Rust sysroot, while this device crate needs only core and builtins.
    let core = output.join("libcore.rlib");
    let builtins = output.join("libcompiler_builtins.rlib");
    compile(toolchain, "core", |command| {
        command.args(["--crate-type", "rlib"]).arg(core_source);
        command.arg("-o").arg(&core);
    })?;
    compile(toolchain, "compiler_builtins", |command| {
        command.args([
            "--crate-type",
            "rlib",
            "--cfg",
            "feature=\"compiler-builtins\"",
            "--cfg",
            "feature=\"mem\"",
        ]);
        add_extern(command, "core", &core);
        command.arg(builtins_source).arg("-o").arg(&builtins);
    })?;

    let ptx = output.join(PTX_FILE);
    if ptx.exists() {
        fs::remove_file(&ptx).map_err(|error| error.to_string())?;
    }
    let mut emit = std::ffi::OsString::from("asm=");
    emit.push(&ptx);
    emit.push(",link=");
    emit.push(output.join("libgalagern_device.a"));
    compile(toolchain, "galagern_device", |command| {
        // A static library link enables fat LTO, so non-inline core functions
        // are available in the PTX without the external LLVM bitcode linker.
        command.args(["--crate-type", "staticlib", "-Clto=fat", "--emit"]);
        command.arg(emit);
        add_extern(command, "core", &core);
        add_extern(command, "compiler_builtins", &builtins);
        command.arg(DEVICE_SOURCE);
    })?;
    let mut bytes = fs::read(&ptx).map_err(|error| error.to_string())?;
    if !bytes
        .windows(b".target sm_120".len())
        .any(|line| line == b".target sm_120")
        || !bytes.windows(b".entry".len()).any(|line| line == b".entry")
    {
        return Err("rustc did not produce sm_120 PTX with a kernel entry".to_owned());
    }
    bytes.push(0);
    fs::write(ptx, bytes).map_err(|error| error.to_string())
}

fn compile(
    toolchain: &str,
    crate_name: &str,
    args: impl FnOnce(&mut Command),
) -> Result<(), String> {
    rustc(toolchain, |command| {
        command.args([
            "-Zunstable-options",
            "--crate-name",
            crate_name,
            "--edition=2024",
            "--target=nvptx64-nvidia-cuda",
            "-Ctarget-cpu=sm_120",
            "-Cpanic=immediate-abort",
            "-Copt-level=3",
            "-Ccodegen-units=1",
        ]);
        args(command);
    })
    .map(|_| ())
    .map_err(|error| format!("{crate_name}: {error}"))
}

fn rustc(toolchain: &str, args: impl FnOnce(&mut Command)) -> Result<String, String> {
    let mut command = Command::new("rustup");
    command.args(["run", toolchain, "rustc"]);
    args(&mut command);
    let result = command.output().map_err(|error| error.to_string())?;
    if !result.status.success() {
        let stderr = String::from_utf8_lossy(&result.stderr);
        return Err(stderr.trim().replace(['\r', '\n'], " "));
    }
    String::from_utf8(result.stdout).map_err(|error| error.to_string())
}

fn add_extern(command: &mut Command, crate_name: &str, path: &Path) {
    let mut argument = std::ffi::OsString::from(crate_name);
    argument.push("=");
    argument.push(path);
    command.arg("--extern").arg(argument);
}
