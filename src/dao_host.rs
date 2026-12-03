//! Package the DAO filesystem adapter with the executable.

use std::{
    env,
    ffi::OsString,
    fs, io,
    process::{Command, ExitStatus},
};

const ENTRY: &str = "dao_deva_addresses.py";
const MODULES: &[(&str, &[u8])] = &[
    (
        ENTRY,
        include_bytes!("../demos/galagern/dao_deva_addresses.py"),
    ),
    (
        "dao_deva.py",
        include_bytes!("../demos/galagern/dao_deva.py"),
    ),
    (
        "dao_file_id.py",
        include_bytes!("../demos/galagern/dao_file_id.py"),
    ),
    (
        "dao_media.py",
        include_bytes!("../demos/galagern/dao_media.py"),
    ),
    (
        "dao_media_gpu.py",
        include_bytes!("../demos/galagern/dao_media_gpu.py"),
    ),
];

pub(crate) fn run(inputs: &[OsString], action: &str, args: &[OsString]) -> io::Result<ExitStatus> {
    let adapter = tempfile::Builder::new().prefix("yae-dao-").tempdir()?;
    for (name, source) in MODULES {
        fs::write(adapter.path().join(name), source)?;
    }
    Command::new("python")
        .env("YAE_MEDIA_GPU_EXECUTABLE", env::current_exe()?)
        .args(["-E", "-s", "-B", "-X", "utf8"])
        .arg(adapter.path().join(ENTRY))
        .args(inputs)
        .arg(action)
        .args(args)
        .status()
}
