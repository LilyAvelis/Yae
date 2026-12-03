use super::ptr;
use crate::cuda::native::{Buffer, Session, with_gpu};
use std::io::{self, BufReader, BufWriter, Read, Write};

const SOURCE: &str = concat!(
    include_str!("../../../demos/galagern/bench_media_vram.cu"),
    "\n",
    include_str!("../../../demos/galagern/bench_media_formats.cu"),
    "\nextern \"C\" __global__ void clear_media(unsigned *data, unsigned n) {\n
        unsigned i = blockIdx.x * blockDim.x + threadIdx.x;\n
        if (i < n) data[i] = 0;\n
    }\n"
);
const LANES: u32 = 256;
const RESULTS: usize = 25;
const CHUNK_WORDS: usize = 2 + 2 * RESULTS;
const PROTOCOL: &[u8; 4] = b"YMD1";

fn read_bytes(input: &mut impl Read, len: usize) -> Result<Vec<u8>, String> {
    let mut bytes = vec![0; len];
    input.read_exact(&mut bytes).map_err(|e| e.to_string())?;
    Ok(bytes)
}

fn read_word(input: &mut impl Read) -> Result<u32, String> {
    let mut bytes = [0; 4];
    input.read_exact(&mut bytes).map_err(|e| e.to_string())?;
    Ok(u32::from_le_bytes(bytes))
}

fn read_words(input: &mut impl Read, len: u32) -> Result<Vec<u32>, String> {
    Ok(read_bytes(input, len as usize * 4)?
        .chunks_exact(4)
        .map(|bytes| u32::from_le_bytes(bytes.try_into().unwrap()))
        .collect())
}

struct Catalog<'a> {
    rows: u32,
    aliases: u32,
    bins: u32,
    metadata: Buffer<'a, u32>,
    text: Buffer<'a, u8>,
    format: Buffer<'a, u32>,
    matches: Buffer<'a, u32>,
    chunks: Buffer<'a, u32>,
    top: Buffer<'a, u32>,
    counts: Buffer<'a, u32>,
}

fn load<'a>(gpu: &Session<'a>, input: &mut impl Read) -> Result<Catalog<'a>, String> {
    let rows = read_word(input)?;
    let aliases = read_word(input)?;
    let text_bytes = read_word(input)?;
    let bins = read_word(input)?;
    if rows == 0
        || rows > 20_000_000
        || aliases == 0
        || aliases > 40_000_000
        || text_bytes == 0
        || text_bytes > 1_000_000_000
        || !(1..=1024).contains(&bins)
    {
        return Err("Invalid media catalog dimensions".into());
    }
    let metadata = read_words(input, aliases * 5)?;
    let text = read_bytes(input, text_bytes as usize)?;
    let format = read_words(input, rows)?;
    if metadata
        .chunks_exact(5)
        .any(|a| a[0] > text_bytes || a[1] > text_bytes - a[0] || a[2] >= rows)
        || format.iter().any(|&f| f >= bins)
    {
        return Err("Invalid media catalog record".into());
    }
    Ok(Catalog {
        rows,
        aliases,
        bins,
        metadata: gpu.upload(&metadata)?,
        text: gpu.upload(&text)?,
        format: gpu.upload(&format)?,
        matches: gpu.allocate(rows as usize)?,
        chunks: gpu.allocate(rows.div_ceil(LANES) as usize * CHUNK_WORDS)?,
        top: gpu.allocate(RESULTS)?,
        counts: gpu.allocate(bins as usize)?,
    })
}

fn send(output: &mut impl Write, us: f64, values: &[u32]) -> Result<(), String> {
    output
        .write_all(&us.to_le_bytes())
        .map_err(|e| e.to_string())?;
    for item in values {
        output
            .write_all(&item.to_le_bytes())
            .map_err(|e| e.to_string())?;
    }
    output.flush().map_err(|e| e.to_string())
}

pub fn worker() -> Result<(), String> {
    let mut input = BufReader::new(io::stdin().lock());
    let mut output = BufWriter::new(io::stdout().lock());
    with_gpu(SOURCE, |gpu| {
        let clear = gpu.kernel(c"clear_media")?;
        let match_aliases = gpu.kernel(c"match_aliases")?;
        let top_in_chunks = gpu.kernel(c"top_in_chunks")?;
        let top_result = gpu.kernel(c"top_result")?;
        // The shared-memory launch uses a separate static-size variant below.
        let histogram = gpu.kernel(c"media_session_histogram")?;
        output.write_all(PROTOCOL).map_err(|e| e.to_string())?;
        output.flush().map_err(|e| e.to_string())?;
        let launch_clear = |mut address: u64, mut len: u32| unsafe {
            gpu.launch(
                &clear,
                [len.div_ceil(LANES), 1, 1],
                [LANES, 1, 1],
                &mut [ptr(&mut address), ptr(&mut len)],
            )
        };
        let mut catalog = None;
        loop {
            let mut op = [0];
            if input.read(&mut op).map_err(|e| e.to_string())? == 0 {
                return Ok(());
            }
            if op[0] == 0 {
                catalog = Some(load(gpu, &mut input)?);
                send(&mut output, 0., &[])?;
                continue;
            }
            let data = catalog.as_ref().ok_or("Media catalog is not loaded")?;
            let elapsed = match op[0] {
                1 | 3 => {
                    let mut len = read_word(&mut input)?;
                    let mut kind = read_word(&mut input)?;
                    let mut format = read_word(&mut input)?;
                    if len == 0 || len > 1_000_000 {
                        return Err("Invalid media query length".into());
                    }
                    let query = gpu.upload(&read_bytes(&mut input, len as usize)?)?;
                    let blocks = data.rows.div_ceil(LANES);
                    let elapsed = gpu
                        .timed(|| {
                            launch_clear(data.matches.address(), data.rows)?;
                            let (mut aliases, mut count, mut text, mut needle, mut matches) = (
                                data.metadata.address(),
                                data.aliases,
                                data.text.address(),
                                query.address(),
                                data.matches.address(),
                            );
                            let (mut rows, mut chunks, mut output, mut block_count) =
                                (data.rows, data.chunks.address(), data.top.address(), blocks);
                            unsafe {
                                gpu.launch(
                                    &match_aliases,
                                    [count.div_ceil(LANES), 1, 1],
                                    [LANES, 1, 1],
                                    &mut [
                                        ptr(&mut aliases),
                                        ptr(&mut count),
                                        ptr(&mut text),
                                        ptr(&mut needle),
                                        ptr(&mut len),
                                        ptr(&mut kind),
                                        ptr(&mut format),
                                        ptr(&mut matches),
                                    ],
                                )?;
                                gpu.launch(
                                    &top_in_chunks,
                                    [blocks, 1, 1],
                                    [LANES, 1, 1],
                                    &mut [ptr(&mut matches), ptr(&mut rows), ptr(&mut chunks)],
                                )?;
                                gpu.launch(
                                    &top_result,
                                    [1, 1, 1],
                                    [LANES, 1, 1],
                                    &mut [
                                        ptr(&mut chunks),
                                        ptr(&mut block_count),
                                        ptr(&mut output),
                                    ],
                                )
                            }
                        })?
                        .1;
                    (elapsed, &data.top)
                }
                2 | 4 => {
                    let elapsed = gpu
                        .timed(|| {
                            launch_clear(data.counts.address(), data.bins)?;
                            let (mut column, mut rows, mut bins, mut output) = (
                                data.format.address(),
                                data.rows,
                                data.bins,
                                data.counts.address(),
                            );
                            unsafe {
                                gpu.launch(
                                    &histogram,
                                    [256, 1, 1],
                                    [LANES, 1, 1],
                                    &mut [
                                        ptr(&mut column),
                                        ptr(&mut rows),
                                        ptr(&mut bins),
                                        ptr(&mut output),
                                    ],
                                )
                            }
                        })?
                        .1;
                    (elapsed, &data.counts)
                }
                _ => return Err("Unknown media worker operation".into()),
            };
            if op[0] >= 3 {
                send(&mut output, elapsed.0 * 1000., &[])?;
            } else {
                send(&mut output, elapsed.0 * 1000., &gpu.download(elapsed.1)?)?;
            }
        }
    })
}
