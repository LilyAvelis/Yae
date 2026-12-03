#![windows_subsystem = "windows"]

#[path = "galagern_desktop.rs"]
#[allow(dead_code)]
mod bridge;

use std::{
    env, fs, io,
    path::{Path, PathBuf},
};

fn main() -> io::Result<()> {
    let executable = env::current_exe()?;
    let release = executable
        .parent()
        .and_then(Path::parent)
        .ok_or_else(|| io::Error::other("expected the host in target/release/examples"))?;
    let target = release
        .parent()
        .ok_or_else(|| io::Error::other("missing target directory"))?;
    let stage = target.join("galagern-desktop");
    fs::create_dir_all(&stage)?;
    let args: Vec<_> = env::args_os().skip(1).collect();
    let (volume, pipe) = match args.as_slice() {
        [] => (stage.join("LiveDesktop.gal"), bridge::configured_pipe()),
        [volume, pipe] => (PathBuf::from(volume), pipe.to_string_lossy().into_owned()),
        [volume, pipe, plugin] => {
            let plugin = fs::canonicalize(plugin)?;
            // No worker threads exist yet. The child inherits the plugin selection.
            unsafe { env::set_var("GALAGERN_GPU_DLL", plugin) };
            (PathBuf::from(volume), pipe.to_string_lossy().into_owned())
        }
        _ => {
            return Err(io::Error::other(
                "usage: galagern_desktop_host [volume pipe [GPU plugin DLL]]",
            ));
        }
    };
    let result = bridge::serve_on(&release.join("yae.exe"), &volume, &pipe);
    if let Err(error) = &result {
        fs::write(volume.with_extension("host-error.log"), error.to_string())?;
    }
    result
}
