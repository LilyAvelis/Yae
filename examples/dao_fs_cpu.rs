use rayon::prelude::*;
use std::ffi::OsString;
use std::fs;
use std::io;
use std::io::{BufWriter, Write};
use std::os::windows::ffi::OsStrExt;
use std::os::windows::fs::MetadataExt;
use std::path::PathBuf;
use std::time::{Duration, Instant};

const TOKEN_COUNT: usize = 20_992;
const REPARSE_POINT: u32 = 0x400;

#[link(name = "kernel32")]
unsafe extern "system" {
    fn GetSystemCpuSetInformation(
        data: *mut u8,
        len: u32,
        needed: *mut u32,
        process: isize,
        flags: u32,
    ) -> i32;
    fn GetCurrentThread() -> isize;
    fn SetThreadSelectedCpuSets(thread: isize, sets: *const u32, count: u32) -> i32;
}

fn physical_cpu_sets() -> io::Result<Vec<u32>> {
    let mut needed = 0;
    unsafe { GetSystemCpuSetInformation(std::ptr::null_mut(), 0, &mut needed, 0, 0) };
    let mut data = vec![0u8; needed as usize];
    if unsafe { GetSystemCpuSetInformation(data.as_mut_ptr(), needed, &mut needed, 0, 0) } == 0 {
        return Err(io::Error::last_os_error());
    }
    let mut cores = std::collections::BTreeMap::new();
    let mut offset = 0;
    while offset < needed as usize {
        let row = &data[offset..];
        let size = u32::from_ne_bytes(row[..4].try_into().unwrap()) as usize;
        if u32::from_ne_bytes(row[4..8].try_into().unwrap()) == 0 {
            let id = u32::from_ne_bytes(row[8..12].try_into().unwrap());
            let group = u16::from_ne_bytes(row[12..14].try_into().unwrap());
            cores.entry((group, row[15])).or_insert(id);
        }
        offset += size;
    }
    Ok(cores.into_values().collect())
}

#[derive(Default)]
struct Directory {
    path: PathBuf,
    parent: Option<usize>,
    names: Vec<OsString>,
    children: Vec<PathBuf>,
    files: usize,
    skipped: usize,
    errors: usize,
}

fn read_directory(path: &PathBuf) -> Directory {
    let mut result = Directory {
        path: path.clone(),
        ..Directory::default()
    };
    let Ok(entries) = fs::read_dir(path) else {
        result.errors = 1;
        return result;
    };
    for entry in entries {
        let Ok(entry) = entry else {
            result.errors += 1;
            continue;
        };
        match entry.file_type() {
            Ok(kind) if kind.is_symlink() => result.skipped += 1,
            Ok(kind) if kind.is_dir() => match fs::symlink_metadata(entry.path()) {
                Ok(meta) if meta.file_attributes() & REPARSE_POINT == 0 => {
                    result.names.push(entry.file_name());
                    result.children.push(entry.path());
                }
                Ok(_) => result.skipped += 1,
                Err(_) => result.errors += 1,
            },
            Ok(kind) if kind.is_file() => {
                result.names.push(entry.file_name());
                result.files += 1;
            }
            Ok(_) => result.skipped += 1,
            Err(_) => result.errors += 1,
        }
    }
    result
}

fn scan(roots: &[PathBuf]) -> Vec<Directory> {
    let mut frontier: Vec<_> = roots.iter().cloned().map(|path| (path, None)).collect();
    let mut directories = Vec::new();
    while !frontier.is_empty() {
        let mut level: Vec<_> = frontier
            .par_iter()
            .map(|(path, parent)| {
                let mut dir = read_directory(path);
                dir.parent = *parent;
                dir
            })
            .collect();
        frontier.clear();
        for (index, dir) in level.iter_mut().enumerate() {
            let parent = Some(directories.len() + index);
            frontier.extend(dir.children.drain(..).map(|path| (path, parent)));
        }
        directories.append(&mut level);
    }
    directories
}

fn export(output: &std::path::Path, snapshot: &[Directory], signs: &[u16]) -> io::Result<()> {
    fs::create_dir_all(output)?;
    let mut index = BufWriter::new(fs::File::create(output.join("dao-index.bin"))?);
    let mut tree = BufWriter::new(fs::File::create(output.join("tree.csv"))?);
    index.write_all(b"DAOFS001")?;
    fn number(out: &mut impl Write, n: u32) -> io::Result<()> {
        out.write_all(&n.to_le_bytes())
    }
    fn name(out: &mut impl Write, value: &std::ffi::OsStr) -> io::Result<()> {
        number(out, value.encode_wide().count() as u32)?;
        for unit in value.encode_wide() {
            out.write_all(&unit.to_le_bytes())?;
        }
        Ok(())
    }
    let indexed = build(snapshot, signs);
    number(&mut index, snapshot.len() as u32)?;
    for (id, (dir, children)) in snapshot.iter().zip(indexed).enumerate() {
        let parent = dir.parent.map_or(u32::MAX, |id| id as u32);
        number(&mut index, parent)?;
        name(
            &mut index,
            dir.path.file_name().unwrap_or(dir.path.as_os_str()),
        )?;
        number(&mut index, children.len() as u32)?;
        for (sign, child) in children {
            index.write_all(&sign.to_le_bytes())?;
            name(&mut index, child)?;
        }
        writeln!(
            tree,
            "{id},{},{},{},{}",
            dir.parent.map_or(-1, |id| id as i64),
            dir.files,
            dir.skipped,
            dir.errors
        )?;
    }
    index.flush()?;
    tree.flush()?;
    println!("exported directories={}", snapshot.len());
    Ok(())
}

fn sign_table() -> Vec<u16> {
    let first: Vec<_> = "木水火土山石云雨星月风光".encode_utf16().collect();
    first
        .iter()
        .copied()
        .chain((0x4e00..0xa000).filter(|c| !first.contains(c)))
        .collect()
}

fn build<'a>(snapshot: &'a [Directory], signs: &[u16]) -> Vec<Vec<(u16, &'a OsString)>> {
    snapshot
        .par_iter()
        .map(|dir| {
            let mut names: Vec<_> = dir.names.iter().collect();
            names.sort_unstable();
            // The position also identifies a virtual bucket for wide directories.
            signs.iter().copied().cycle().zip(names).collect()
        })
        .collect()
}

fn main() -> io::Result<()> {
    let roots: Vec<_> = std::env::args_os().skip(1).map(PathBuf::from).collect();
    if roots.is_empty() {
        return Err(io::Error::other("pass one or more filesystem roots"));
    }
    let cpu_sets = physical_cpu_sets()?;
    if cpu_sets.len() < 16 {
        return Err(io::Error::other("16 physical cores required"));
    }
    println!(
        "physical_cores={} selected_cpu_sets={:?}",
        cpu_sets.len(),
        &cpu_sets[..16]
    );
    let pools: Vec<_> = [1, 16]
        .into_iter()
        .map(|threads| {
            let ids = cpu_sets[..threads].to_vec();
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .start_handler(move |index| {
                    if unsafe { SetThreadSelectedCpuSets(GetCurrentThread(), &ids[index], 1) } == 0
                    {
                        eprintln!("could not pin worker: {}", io::Error::last_os_error());
                        std::process::exit(1);
                    }
                })
                .build()
                .unwrap()
        })
        .collect();
    let mut snapshot = Vec::new();
    if let Some(output) = std::env::var_os("YAE_DAO_SNAPSHOT_DIR") {
        snapshot = pools[1].install(|| scan(&roots));
        return pools[1].install(|| export(&PathBuf::from(output), &snapshot, &sign_table()));
    }
    for pool in [&pools[1], &pools[0], &pools[1]] {
        drop(snapshot);
        let start = Instant::now();
        snapshot = pool.install(|| scan(&roots));
        let elapsed = start.elapsed();
        println!(
            "scan threads={} seconds={:.3} directories={} files={} entries={} skipped={} errors={}",
            pool.current_num_threads(),
            elapsed.as_secs_f64(),
            snapshot.len(),
            snapshot.iter().map(|d| d.files).sum::<usize>(),
            snapshot.iter().map(|d| d.names.len()).sum::<usize>(),
            snapshot.iter().map(|d| d.skipped).sum::<usize>(),
            snapshot.iter().map(|d| d.errors).sum::<usize>()
        );
    }
    let signs = sign_table();
    assert_eq!(signs.len(), TOKEN_COUNT);
    let oversized = snapshot
        .iter()
        .filter(|dir| dir.names.len() > signs.len())
        .count();
    println!(
        "virtual_bucket_directories={oversized} largest_directory={}",
        snapshot
            .iter()
            .map(|dir| dir.names.len())
            .max()
            .unwrap_or(0)
    );
    let baseline = pools[0].install(|| build(&snapshot, &signs));
    assert!(
        snapshot
            .iter()
            .zip(&baseline)
            .all(|(dir, indexed)| dir.names.len() == indexed.len())
    );
    for pool in &pools {
        let mut samples = Vec::<Duration>::new();
        for _ in 0..7 {
            let start = Instant::now();
            let indexed = pool.install(|| build(&snapshot, &signs));
            samples.push(start.elapsed());
            assert_eq!(indexed, baseline);
        }
        samples.sort_unstable();
        println!(
            "build threads={} median_ms={:.3}",
            pool.current_num_threads(),
            samples[3].as_secs_f64() * 1000.
        );
    }
    Ok(())
}
