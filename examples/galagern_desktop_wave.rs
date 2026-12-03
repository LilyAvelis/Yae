#![windows_subsystem = "windows"]

#[path = "galagern_desktop.rs"]
#[allow(dead_code)]
mod bridge;

use std::{
    env, fs, io, thread,
    time::{Duration, Instant},
};

const DURATION: Duration = Duration::from_secs(35);
const STEP: Duration = Duration::from_nanos(16_666_667);
fn play(
    mut output: impl FnMut(&str) -> io::Result<()>,
    duration: Duration,
    program: Option<&str>,
) -> io::Result<usize> {
    let start = Instant::now();
    let mut next = start;
    let mut published = 0;
    while next.duration_since(start) < duration {
        thread::sleep(next.saturating_duration_since(Instant::now()));
        let elapsed = start.elapsed();
        if elapsed >= duration {
            break;
        }
        let millis = elapsed.as_millis() as u32;
        let command = match program {
            Some(program) => bridge::pointwise_wave_command(program, millis),
            None => bridge::wave_command(millis),
        };
        output(&command)?;
        published += 1;
        next = start + STEP * (start.elapsed().as_nanos() / STEP.as_nanos() + 1) as u32;
    }
    Ok(published)
}

fn main() -> io::Result<()> {
    let executable = env::current_exe()?;
    let log = executable.with_extension("log");
    let mut args = env::args().skip(1);
    let pipe = args.next().unwrap_or_else(bridge::configured_pipe);
    let program = args.next();
    let result = play(
        |command| bridge::exchange_on(command, &pipe).map(|_| ()),
        DURATION,
        program.as_deref(),
    );
    match result {
        Ok(count) => fs::write(log, format!("Published {count} Galagern atlas versions.\n")),
        Err(error) => {
            fs::write(log, format!("Galagern animation stopped: {error}\n"))?;
            Err(error)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wave_commands_send_only_the_time_and_address() {
        assert_eq!(bridge::wave_command(0), "作图波 @根木 0");
        assert_eq!(bridge::wave_command(250), "作图波 @根木 250");
        assert_eq!(
            bridge::pointwise_wave_command("@根木木", 250),
            "算图程 @根木木 @根木 250"
        );
    }
}
