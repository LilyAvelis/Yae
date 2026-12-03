#[path = "../galagern/spiral_program.rs"]
mod spiral_program;

use std::{env, process::ExitCode};

fn main() -> ExitCode {
    let mut args = env::args().skip(1);
    let address = args.next();
    let Some(address) = address.as_deref().filter(|address| {
        address.strip_prefix("@根").is_some_and(|tail| {
            !tail.is_empty()
                && tail
                    .chars()
                    .all(|sign| ('\u{4e00}'..='\u{9fff}').contains(&sign))
        })
    }) else {
        eprintln!("Usage: galagern_spiral_program <allocated DAO address>");
        return ExitCode::FAILURE;
    };
    if args.next().is_some() {
        eprintln!("Usage: galagern_spiral_program <allocated DAO address>");
        return ExitCode::FAILURE;
    }
    println!(
        "{}",
        spiral_program::install_command(address, &spiral_program::spiral())
    );
    ExitCode::SUCCESS
}
