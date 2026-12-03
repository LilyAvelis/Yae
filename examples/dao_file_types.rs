use std::collections::HashMap;
use std::fs;
use std::io::{self, Write};
use std::time::Instant;

const NO_PARENT: u32 = u32::MAX;

fn take<'a>(data: &mut &'a [u8], length: usize) -> io::Result<&'a [u8]> {
    let (value, remaining) = data
        .split_at_checked(length)
        .ok_or_else(|| io::Error::other("Truncated DAO snapshot"))?;
    *data = remaining;
    Ok(value)
}

fn number(data: &mut &[u8]) -> io::Result<u32> {
    Ok(u32::from_le_bytes(take(data, 4)?.try_into().unwrap()))
}

fn name<'a>(data: &mut &'a [u8]) -> io::Result<&'a [u8]> {
    let length = number(data)? as usize * 2;
    take(data, length)
}

fn extension(name: &[u8]) -> String {
    let Some(dot) = name.chunks_exact(2).rposition(|unit| unit == b".\0") else {
        return String::new();
    };
    if dot == 0 || (dot + 1) * 2 == name.len() {
        return String::new();
    }
    let suffix = &name[(dot + 1) * 2..];
    if suffix
        .chunks_exact(2)
        .all(|unit| unit[1] == 0 && unit[0].is_ascii())
    {
        return suffix
            .chunks_exact(2)
            .map(|unit| char::from(unit[0].to_ascii_lowercase()))
            .collect();
    }
    String::from_utf16_lossy(
        &suffix
            .chunks_exact(2)
            .map(|unit| u16::from_le_bytes([unit[0], unit[1]]))
            .collect::<Vec<_>>(),
    )
    .to_lowercase()
}

fn count(mut data: &[u8]) -> io::Result<Vec<(String, [i64; 2])>> {
    if take(&mut data, 8)? != b"DAOFS001" {
        return Err(io::Error::other("Expected DAOFS001"));
    }
    let directories = number(&mut data)? as usize;
    let mut drives = Vec::with_capacity(directories);
    let mut groups = HashMap::<String, [i64; 2]>::new();
    for _ in 0..directories {
        let parent = number(&mut data)?;
        let folder = name(&mut data)?;
        let drive = if parent == NO_PARENT {
            match folder.get(..4) {
                Some(b"C\0:\0") => 0,
                Some(b"D\0:\0") => 1,
                _ => return Err(io::Error::other("Expected C: and D: roots")),
            }
        } else {
            let drive = *drives
                .get(parent as usize)
                .ok_or_else(|| io::Error::other("Invalid directory parent"))?;
            // Child listings include directories. Subtract the directory's own
            // extension from its parent volume to leave file entries only.
            groups.entry(extension(folder)).or_default()[drive] -= 1;
            drive
        };
        drives.push(drive);
        for _ in 0..number(&mut data)? {
            take(&mut data, 2)?; // DAO glyph.
            groups.entry(extension(name(&mut data)?)).or_default()[drive] += 1;
        }
    }
    if !data.is_empty() || groups.values().any(|counts| counts.iter().any(|n| *n < 0)) {
        return Err(io::Error::other("Invalid DAO snapshot totals"));
    }
    let mut groups: Vec<_> = groups.into_iter().filter(|(_, n)| *n != [0, 0]).collect();
    groups.sort_unstable_by(|a, b| {
        (b.1[0] + b.1[1])
            .cmp(&(a.1[0] + a.1[1]))
            .then(a.0.cmp(&b.0))
    });
    Ok(groups)
}

fn main() -> io::Result<()> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    if args.len() != 2 {
        return Err(io::Error::other(
            "Usage: dao_file_types <dao-index.bin> <file-types.bin>",
        ));
    }
    let start = Instant::now();
    let data = fs::read(&args[0])?;
    let read_ms = start.elapsed().as_secs_f64() * 1000.;
    let mut samples = Vec::new();
    let mut results = None;
    for _ in 0..5 {
        let started = Instant::now();
        let current = count(&data)?;
        samples.push(started.elapsed().as_secs_f64() * 1000.);
        if let Some(previous) = &results {
            assert_eq!(previous, &current);
        }
        results = Some(current);
    }
    let results = results.unwrap();
    let first_ms = samples[0];
    samples.sort_by(f64::total_cmp);
    let mut output = io::BufWriter::new(fs::File::create(&args[1])?);
    output.write_all(&(results.len() as u32).to_le_bytes())?;
    let mut totals = [0i64; 2];
    for (ext, counts) in &results {
        output.write_all(&(ext.len() as u32).to_le_bytes())?;
        output.write_all(ext.as_bytes())?;
        for (total, n) in totals.iter_mut().zip(counts) {
            *total += n;
            output.write_all(&(*n as u64).to_le_bytes())?;
        }
    }
    output.flush()?;
    println!(
        "groups={} C={} D={} read_ms={read_ms:.2} first_count_ms={first_ms:.2} median_count_ms={:.2}",
        results.len(),
        totals[0],
        totals[1],
        samples[2]
    );
    Ok(())
}
