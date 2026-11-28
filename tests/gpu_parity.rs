#![cfg(windows)]

use std::path::Path;
use std::process::{Command, Output};

const CASES: &[(&str, &[&str])] = &[
    ("first.yae", &["0", "7", "10", "40"]),
    ("gcd.yae", &["0", "462", "1071", "12345"]),
    ("fibonacci.yae", &["0", "10", "20", "47", "48"]),
    ("collatz.yae", &["0", "1", "7", "27", "6171"]),
];

#[test]
#[ignore = "requires Windows, a supported NVIDIA GPU, CUDA Toolkit and Python"]
fn rust_matches_python_on_all_four_atlases() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));

    for (atlas, inputs) in CASES {
        let run_args = ["run", atlas];
        let python = Command::new("python")
            .current_dir(root)
            .args(["-B", "yae.py"])
            .args(run_args)
            .args(*inputs)
            .output()
            .expect("could not launch Python");
        let rust = Command::new(env!("CARGO_BIN_EXE_yae"))
            .current_dir(root)
            .args(run_args)
            .args(*inputs)
            .output()
            .expect("could not launch Rust runner");
        let python_stdout = successful_stdout("Python", atlas, &python);
        let rust_stdout = successful_stdout("Rust", atlas, &rust);
        let python_rows: Vec<_> = python_stdout.lines().collect();
        let rust_rows: Vec<_> = rust_stdout.lines().collect();
        assert_eq!(python_rows.len(), inputs.len(), "{atlas}: missing rows");
        assert_eq!(rust_rows, python_rows, "{atlas}: GPU results differ");
        println!("{atlas}\n{rust_stdout}");
    }
}

fn successful_stdout<'a>(runner: &str, atlas: &str, output: &'a Output) -> &'a str {
    assert!(
        output.status.success(),
        "{runner} failed for {atlas}: {}\n{}",
        String::from_utf8_lossy(&output.stderr),
        String::from_utf8_lossy(&output.stdout)
    );
    std::str::from_utf8(&output.stdout).expect("runner returned invalid UTF-8")
}
