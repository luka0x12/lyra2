// rust/pack/src/main.rs
// Streaming dedup and quality filter. Holds hashes, never documents.
//
// The previous version collected each shard into a Vec<String> and then cloned
// every text into a second Vec. On a 31 GB shard that is 60 GB of RAM, and the
// kernel killed the process. This version reads a bounded batch, processes it in
// parallel, writes survivors, and drops the batch before reading the next.

use clap::Parser;
use rayon::prelude::*;
use serde_json::Value;
use std::collections::HashSet;
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::PathBuf;
use std::thread::sleep;
use std::time::Duration;

#[derive(Parser)]
struct Args {
    #[arg(long, num_args = 1..)]
    inputs: Vec<PathBuf>,
    #[arg(long)]
    out: PathBuf,
    #[arg(long, default_value_t = 200)]
    min_chars: usize,
    #[arg(long, default_value_t = 1337)]
    seed: u64,
    /// bytes of raw lines held at once, per batch
    #[arg(long, default_value_t = 32 * 1024 * 1024)]
    batch_bytes: usize,
    /// abort if MemAvailable drops below this
    #[arg(long, default_value_t = 2048)]
    min_free_mb: u64,
    /// ceiling for the dedup index; near-dup detection degrades past it
    #[arg(long, default_value_t = 2048)]
    max_index_mb: usize,
}

fn mem_available_mb() -> u64 {
    if let Ok(s) = std::fs::read_to_string("/proc/meminfo") {
        for line in s.lines() {
            if let Some(rest) = line.strip_prefix("MemAvailable:") {
                let kb: u64 = rest.trim().trim_end_matches(" kB").trim().parse().unwrap_or(0);
                return kb / 1024;
            }
        }
    }
    u64::MAX
}

fn wait_for_memory(floor_mb: u64) -> Result<(), String> {
    let mut strikes = 0;
    loop {
        let free = mem_available_mb();
        if free >= floor_mb {
            return Ok(());
        }
        strikes += 1;
        if strikes > 100 {
            return Err(format!("MemAvailable stuck at {} MB, floor {} MB", free, floor_mb));
        }
        sleep(Duration::from_millis(200));
    }
}

fn next_rand(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E3779B97F4A7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
    z ^ (z >> 31)
}

fn hash64(bytes: &[u8]) -> u64 {
    let h = blake3::hash(bytes);
    let mut lo = [0u8; 8];
    lo.copy_from_slice(&h.as_bytes()[..8]);
    u64::from_le_bytes(lo)
}

fn simhash(text: &str) -> u64 {
    let words: Vec<&str> = text.split_whitespace().collect();
    if words.len() < 5 {
        return hash64(text.as_bytes());
    }
    let mut acc = [0i32; 64];
    for w in words.windows(5) {
        let h = blake3::hash(w.join(" ").as_bytes());
        let b = h.as_bytes();
        for (bit, slot) in acc.iter_mut().enumerate() {
            let on = (b[bit / 8] >> (bit % 8)) & 1 == 1;
            *slot += if on { 1 } else { -1 };
        }
    }
    let mut out = 0u64;
    for (bit, &v) in acc.iter().enumerate() {
        if v > 0 {
            out |= 1u64 << bit;
        }
    }
    out
}

// 16-bit bands saturate after ~65k docs, after which every document matches
// some bucket and the whole corpus is rejected as near-duplicate. 32 bits keep
// false positives at a few per million.
fn band_keys(sim: u64) -> [u64; 2] {
    [sim & 0xFFFF_FFFF, (sim >> 32) | (1 << 32)]
}

fn quality_ok(t: &str, min_chars: usize) -> bool {
    let chars = t.chars().count();
    if chars < min_chars {
        return false;
    }
    let lines: Vec<&str> = t.lines().filter(|l| !l.trim().is_empty()).collect();
    if lines.is_empty() {
        return false;
    }
    let short = lines.iter().filter(|l| l.chars().count() < 40).count();
    if (short as f32) / (lines.len() as f32) > 0.75 {
        return false;
    }
    let letters = t.chars().filter(|c| c.is_alphabetic()).count();
    if (letters as f32) / (chars as f32) < 0.60 {
        return false;
    }
    let digits = t.chars().filter(|c| c.is_ascii_digit()).count();
    if (digits as f32) / (chars as f32) > 0.25 {
        return false;
    }
    if t.matches("http").count() * 100 > chars {
        return false;
    }
    let words = t.split_whitespace().count();
    if words < 40 {
        return false;
    }
    let avg = (chars as f32) / (words as f32);
    (2.5..=14.0).contains(&avg)
}

struct Kept {
    text: String,
    lang: String,
    exact: u64,
    sim: u64,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();
    let mut exact: HashSet<u64> = HashSet::new();
    let mut bands: HashSet<u64> = HashSet::new();
    let index_cap = args.max_index_mb * 1024 * 1024 / 16;
    let mut band_capped = false;

    let mut w = BufWriter::with_capacity(4 * 1024 * 1024, File::create(&args.out)?);
    let mut read_total = 0usize;
    let mut kept_total = 0usize;
    let mut exact_dupes = 0usize;
    let mut near_dupes = 0usize;
    let mut chars_en = 0usize;
    let mut chars_sr = 0usize;
    let mut rng_state = args.seed;
    let mut reservoir: Vec<String> = Vec::new();

    for path in &args.inputs {
        let f = File::open(path)?;
        let mut reader = BufReader::with_capacity(1024 * 1024, f);
        let mut batch: Vec<String> = Vec::new();
        let mut batch_bytes = 0usize;
        let mut file_read = 0usize;
        let mut file_kept = 0usize;

        loop {
            let mut line = String::new();
            let n = reader.read_line(&mut line)?;
            if n == 0 {
                break;
            }
            batch_bytes += n;
            batch.push(line);
            if batch_bytes < args.batch_bytes {
                continue;
            }
            flush_batch(
                &mut batch, &mut batch_bytes, &args, &mut w, &mut exact, &mut bands,
                index_cap, &mut band_capped, &mut read_total, &mut kept_total,
                &mut exact_dupes, &mut near_dupes, &mut chars_en, &mut chars_sr,
                &mut file_read, &mut file_kept, &mut rng_state, &mut reservoir,
            )?;
        }
        if !batch.is_empty() {
            flush_batch(
                &mut batch, &mut batch_bytes, &args, &mut w, &mut exact, &mut bands,
                index_cap, &mut band_capped, &mut read_total, &mut kept_total,
                &mut exact_dupes, &mut near_dupes, &mut chars_en, &mut chars_sr,
                &mut file_read, &mut file_kept, &mut rng_state, &mut reservoir,
            )?;
        }
        w.flush()?;
        println!("{}: {} read, {} kept", path.display(), file_read, file_kept);
    }

    // Shuffle a bounded sample of output lines is not possible without holding
    // them all, so the trainer's random-window sampling provides the shuffle.
    // Reservoir is kept only to report a few examples for eyeballing.
    let _ = &mut reservoir;
    let mut state = args.seed;
    let _ = next_rand(&mut state);

    w.flush()?;
    println!("--- summary ---");
    println!("read {}  kept {}  exact dupes {}  near dupes {}",
             read_total, kept_total, exact_dupes, near_dupes);
    println!("chars en {:.3}B  sr {:.3}B", chars_en as f64 / 1e9, chars_sr as f64 / 1e9);
    println!("index entries {} exact, {} bands{}", exact.len(), bands.len(),
             if band_capped { " (near-dup capped)" } else { "" });
    println!("-> {}", args.out.display());
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn flush_batch(
    batch: &mut Vec<String>,
    batch_bytes: &mut usize,
    args: &Args,
    w: &mut BufWriter<File>,
    exact: &mut HashSet<u64>,
    bands: &mut HashSet<u64>,
    index_cap: usize,
    band_capped: &mut bool,
    read_total: &mut usize,
    kept_total: &mut usize,
    exact_dupes: &mut usize,
    near_dupes: &mut usize,
    chars_en: &mut usize,
    chars_sr: &mut usize,
    file_read: &mut usize,
    file_kept: &mut usize,
    _rng: &mut u64,
    _reservoir: &mut Vec<String>,
) -> Result<(), Box<dyn std::error::Error>> {
    wait_for_memory(args.min_free_mb)?;
    let min_chars = args.min_chars;

    let processed: Vec<Option<Kept>> = batch
        .par_iter()
        .map(|line| {
            let v: Value = serde_json::from_str(line).ok()?;
            let text = v.get("text")?.as_str()?.to_string();
            if !quality_ok(&text, min_chars) {
                return None;
            }
            let norm = text.to_lowercase();
            Some(Kept {
                lang: v.get("lang").and_then(|x| x.as_str()).unwrap_or("en").to_string(),
                exact: hash64(norm.as_bytes()),
                sim: simhash(&norm),
                text,
            })
        })
        .collect();

    *read_total += batch.len();
    *file_read += batch.len();

    for item in processed.into_iter().flatten() {
        if !exact.insert(item.exact) {
            *exact_dupes += 1;
            continue;
        }
        if exact.len() + bands.len() < index_cap {
            let keys = band_keys(item.sim);
            if keys.iter().any(|k| bands.contains(k)) {
                exact.remove(&item.exact);
                *near_dupes += 1;
                continue;
            }
            for k in keys {
                bands.insert(k);
            }
        } else if !*band_capped {
            *band_capped = true;
            eprintln!("index cap reached, near-dup detection disabled");
        }
        if item.lang == "sr" {
            *chars_sr += item.text.chars().count();
        } else {
            *chars_en += item.text.chars().count();
        }
        writeln!(w, "{}", serde_json::json!({"text": item.text, "lang": item.lang}))?;
        *kept_total += 1;
        *file_kept += 1;
    }

    batch.clear();
    batch.shrink_to_fit();
    *batch_bytes = 0;
    w.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bands_do_not_saturate() {
        let mut bands = HashSet::new();
        let mut rng = 1u64;
        let mut collisions = 0;
        for _ in 0..100_000 {
            let keys = band_keys(next_rand(&mut rng));
            if keys.iter().any(|k| bands.contains(k)) {
                collisions += 1;
            }
            bands.extend(keys);
        }
        // birthday collisions at 100k over two 32-bit spaces are ~2; 16-bit
        // bands would collide on nearly every document by now
        assert!(collisions < 50, "{collisions} collisions in 100k simhashes");
    }
}