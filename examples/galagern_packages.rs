#[allow(dead_code)]
#[path = "../galagern/abi.rs"]
mod abi;
#[path = "../galagern/package.rs"]
mod package;

use std::{env, process::ExitCode};

use package::{Error, Operation, Package};

const READER: &str = "看者";
const WRITER: &str = "写者";
const LABEL: &str = "色表";
const FORMATS: [u8; 6] = [0, 2, 2, 1, 2, 0];

fn reader() -> Result<Package<'static>, Error> {
    Package::assemble(
        READER,
        &[
            Operation::Wait(LABEL),
            Operation::Histogram,
            Operation::ExpectDenied,
            Operation::Exit,
        ],
    )
}

fn writer() -> Result<Package<'static>, Error> {
    Package::assemble(
        WRITER,
        &[
            Operation::Publish {
                label: LABEL,
                reader: READER,
                data: &FORMATS,
            },
            Operation::Exit,
        ],
    )
}

fn main() -> ExitCode {
    let mut args = env::args_os().skip(1);
    let name = args.next();
    let output = match (name.as_deref(), args.next()) {
        (None, None) => emit_both(),
        (Some(name), None) if name == READER => emit(reader()),
        (Some(name), None) if name == WRITER => emit(writer()),
        _ => {
            eprintln!("用法：galagern_packages [看者|写者]");
            return ExitCode::from(2);
        }
    };
    match output {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("程序包生成失败：{error:?}");
            ExitCode::FAILURE
        }
    }
}

fn emit(package: Result<Package<'_>, Error>) -> Result<(), Error> {
    println!("{}", package?.install_command());
    Ok(())
}

fn emit_both() -> Result<(), Error> {
    let reader = reader()?;
    let writer = writer()?;
    println!("{}", reader.install_command());
    println!("{}", writer.install_command());
    println!("作程行 {READER} {WRITER}");
    Ok(())
}
