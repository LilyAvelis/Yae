use crate::cuda::native::{Session, with_gpu};
use rayon::prelude::*;
use std::{collections::HashMap, hint::black_box, time::Instant};

#[path = "word_fixture.rs"]
mod fixture;
#[path = "word_gpu.rs"]
mod gpu;

const BUILDS: usize = 5;
const TRIALS: usize = 21;
const THREADS: usize = 16;

pub(super) fn words(text: &str) -> impl Iterator<Item = (u32, &str)> {
    let mut chars = text.char_indices().peekable();
    std::iter::from_fn(move || {
        let is_word = |c: char| c.is_alphanumeric() || c == '_';
        let (start, _) = chars.find(|&(_, c)| is_word(c))?;
        while chars.peek().is_some_and(|&(_, c)| is_word(c)) {
            chars.next();
        }
        let end = chars.peek().map_or(text.len(), |&(i, _)| i);
        Some((start as u32, &text[start..end]))
    })
}

pub(super) fn index_fixture(n: usize) -> String {
    fixture::corpus(n)
}

struct Atlas<'a, 'text> {
    dictionary: HashMap<&'text str, u32>,
    offsets: Vec<u32>,
    device: gpu::Search<'a>,
}

impl<'a, 'text> Atlas<'a, 'text> {
    fn build(g: &'a Session<'_>, text: &'text str) -> Result<Self, String> {
        let mut dictionary = HashMap::new();
        let mut colors = Vec::new();
        let mut offsets = Vec::new();
        for (offset, word) in words(text) {
            let next = dictionary.len() as u32 + 1;
            let code = match dictionary.entry(word) {
                std::collections::hash_map::Entry::Occupied(entry) => *entry.get(),
                std::collections::hash_map::Entry::Vacant(entry) => {
                    if next > 0xff_ffff {
                        return Err("The corpus exceeds the 24-bit color vocabulary".into());
                    }
                    // Odd multiplication permutes RGB24 without collisions.
                    *entry.insert(next.wrapping_mul(0x9e_3779) & 0xff_ffff)
                }
            };
            colors.push(code);
            offsets.push(offset);
        }
        Ok(Self {
            dictionary,
            offsets,
            device: gpu::Search::new(g, &colors)?,
        })
    }

    fn find(&self, g: &Session<'_>, query: &str) -> Result<Vec<u32>, String> {
        let Some(&color) = self.dictionary.get(query) else {
            return Ok(Vec::new());
        };
        self.device
            .find(g, color)?
            .into_iter()
            .map(|index| {
                self.offsets
                    .get(index as usize)
                    .copied()
                    .ok_or_else(|| format!("GPU returned an invalid atlas coordinate {index}"))
            })
            .collect()
    }
}

fn postings(text: &str) -> HashMap<&str, Vec<u32>> {
    let mut index: HashMap<&str, Vec<u32>> = HashMap::new();
    for (position, word) in words(text) {
        index.entry(word).or_default().push(position);
    }
    index
}

fn parallel_scan(pool: &rayon::ThreadPool, text: &str, query: &str) -> Vec<u32> {
    if text.is_empty() {
        return Vec::new();
    }
    let stride = text.len().div_ceil(THREADS);
    let mut edges = vec![0];
    for desired in (stride..text.len()).step_by(stride) {
        // ASCII whitespace is a UTF-8 boundary and separates words on both sides.
        let next = text.as_bytes()[desired..]
            .iter()
            .position(|ch| ch.is_ascii_whitespace())
            .map_or(text.len(), |delta| desired + delta);
        edges.push(next);
    }
    edges.push(text.len());
    pool.install(|| {
        let parts: Vec<_> = edges
            .par_windows(2)
            .map(|pair| {
                let start = pair[0];
                let mut positions = fixture::scan(&text[start..pair[1]], query);
                positions.iter_mut().for_each(|pos| *pos += start as u32);
                positions
            })
            .collect();
        parts.into_iter().flatten().collect()
    })
}

fn median(mut times: Vec<f64>) -> f64 {
    times.sort_by(f64::total_cmp);
    times[times.len() / 2]
}

fn elapsed(start: Instant) -> f64 {
    start.elapsed().as_secs_f64() * 1000.0
}

fn verify(query: &str, expected: &[u32], actual: Vec<u32>) -> Result<(), String> {
    if actual == expected {
        Ok(())
    } else {
        Err(format!(
            "Positions differ for {query:?}: CPU {}, actual {}",
            expected.len(),
            actual.len()
        ))
    }
}

fn measure(
    query: &str,
    expected: &[u32],
    mut work: impl FnMut() -> Result<Vec<u32>, String>,
) -> Result<f64, String> {
    verify(query, expected, work()?)?;
    let mut times = Vec::with_capacity(TRIALS);
    for _ in 0..TRIALS {
        let start = Instant::now();
        let actual = work()?;
        times.push(elapsed(start));
        verify(query, expected, actual)?;
    }
    Ok(median(times))
}

fn bench(g: &Session<'_>, pool: &rayon::ThreadPool, size: usize) -> Result<(), String> {
    let text = fixture::corpus(size);
    let queries = fixture::QUERIES;
    let expected = queries.map(|word| fixture::scan(&text, word));
    let first = expected
        .iter()
        .enumerate()
        .filter(|(_, list)| !list.is_empty())
        .min_by_key(|(_, list)| list.len())
        .map_or(0, |(i, _)| i);
    let mut cpu_build = Vec::new();
    let mut index_first = Vec::new();
    let mut atlas_build = Vec::new();
    let mut atlas_first = Vec::new();
    drop(Atlas::build(g, &text)?);
    for _ in 0..BUILDS {
        let start = Instant::now();
        let index = postings(&text);
        cpu_build.push(elapsed(start));
        let result = index.get(queries[first]).cloned().unwrap_or_default();
        index_first.push(elapsed(start));
        verify(queries[first], &expected[first], result)?;
        drop(index);

        let start = Instant::now();
        let atlas = Atlas::build(g, &text)?;
        atlas_build.push(elapsed(start));
        let result = atlas.find(g, queries[first])?;
        atlas_first.push(elapsed(start));
        verify(queries[first], &expected[first], result)?;
    }
    let index = postings(&text);
    let atlas = Atlas::build(g, &text)?;
    println!(
        "corpus words={} bytes={} colors={} first={:?} index_build_ms={:.6} index_first_ms={:.6} atlas_build_ms={:.6} atlas_first_ms={:.6}",
        atlas.offsets.len(),
        text.len(),
        atlas.dictionary.len(),
        queries[first],
        median(cpu_build),
        median(index_first),
        median(atlas_build),
        median(atlas_first),
    );
    for (query, reference) in queries.into_iter().zip(&expected) {
        let scan = measure(query, reference, || {
            Ok(fixture::scan(black_box(&text), query))
        })?;
        let parallel = measure(query, reference, || Ok(parallel_scan(pool, &text, query)))?;
        let indexed = measure(query, reference, || {
            Ok(index.get(black_box(query)).cloned().unwrap_or_default())
        })?;
        let yae = measure(query, reference, || atlas.find(g, black_box(query)))?;
        println!(
            "query={query:?} hits={} scan_ms={scan:.6} scan16_ms={parallel:.6} index_ms={indexed:.6} atlas_ms={yae:.6} parity=OK",
            reference.len(),
        );
    }
    Ok(())
}

pub fn run() -> Result<(), String> {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(THREADS)
        .build()
        .map_err(|err| err.to_string())?;
    println!(
        "Exact case-sensitive UTF-8 words. Every query returns sorted byte offsets on the host. Prepared CUDA context; first timings include build+first query, no input generation. Build median of {BUILDS}, query median of {TRIALS}."
    );
    with_gpu(gpu::SOURCE, |g| {
        for n in [10_000, 100_000, 1_000_000, 5_000_000, 16_000_000] {
            bench(g, &pool, n)?;
        }
        Ok(())
    })
}
