#[path = "../galagern/yae1.rs"]
mod oracle;
use std::fs;

struct Case {
    name: &'static str,
    bytes: Vec<u8>,
    expected: [u32; 3],
}

fn cases() -> Vec<Case> {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let mut cases: Vec<_> = [
        ("first.yae", [0, 20, 8]),
        ("gcd.yae", [0, 7, 27]),
        ("fibonacci.yae", [0, 13, 91]),
        ("collatz.yae", [0, 16, 225]),
    ]
    .into_iter()
    .map(|(name, expected)| Case {
        name,
        bytes: fs::read(root.join(name)).unwrap(),
        expected,
    })
    .collect();
    for (name, cell, expected) in [
        ("register", [10u32, 4], [5, 7, 1]),
        ("zero", [9, 0], [6, 7, 1]),
        ("budget", [6, 0], [1, 7, 4096]),
        ("address", [6, 9], [3, 7, 1]),
        ("opcode", [14, 0], [4, 7, 1]),
    ] {
        let mut bytes = b"YAE1".to_vec();
        for word in [1, 1, cell[0], cell[1]] {
            bytes.extend(word.to_le_bytes());
        }
        cases.push(Case {
            name,
            bytes,
            expected,
        });
    }
    cases
}

fn cells(case: &Case) -> Vec<[u32; 2]> {
    case.bytes[12..]
        .chunks_exact(8)
        .map(|p| {
            [
                u32::from_le_bytes(p[..4].try_into().unwrap()),
                u32::from_le_bytes(p[4..].try_into().unwrap()),
            ]
        })
        .collect()
}

#[test]
fn cpu_oracle_matches_golden_cases() {
    for case in cases() {
        let cells = cells(&case);
        assert_eq!(
            oracle::evaluate(7, |pc| cells.get(pc).copied()),
            case.expected,
            "{}",
            case.name
        );
    }
}

#[cfg(windows)]
#[test]
#[ignore = "requires NVIDIA CUDA and Galagern Rust PTX"]
fn cuda_and_dao_match_golden_cases() {
    use std::{
        fmt::Write as _,
        io::Write as _,
        process::{Command, Stdio},
    };
    let temp = tempfile::tempdir().unwrap();
    let mut script = String::from("作址生 @根 程序\n作数列 1 7 1 0\n");
    let cases = cases();
    for case in &cases {
        let path = temp.path().join(case.name);
        fs::write(&path, &case.bytes).unwrap();
        let cuda = Command::new(env!("CARGO_BIN_EXE_yae"))
            .arg("run")
            .arg(path)
            .arg("7")
            .output()
            .unwrap();
        let [status, value, steps] = case.expected;
        assert_eq!(
            cuda.status.code(),
            Some(i32::from(status != 0)),
            "{}",
            case.name
        );
        let message = [
            "ok",
            "step limit",
            "bad header",
            "invalid cell address",
            "unknown opcode",
            "invalid register",
            "division by zero",
        ][status as usize];
        assert_eq!(
            String::from_utf8_lossy(&cuda.stdout).trim(),
            format!("7 -> {value} ({steps} steps, {message})")
        );
        let cells = cells(case);
        let mut data = String::new();
        for plane in 0..2 {
            for cell in &cells {
                for byte in cell[plane].to_le_bytes() {
                    write!(data, "{byte:02x}").unwrap();
                }
            }
        }
        writeln!(
            script,
            "作图置 @根木 {} 令:u32,参:u32 {data}\n算图行 @根木\n查数果 0 1",
            cells.len()
        )
        .unwrap();
    }
    let mut dao = Command::new(env!("CARGO_BIN_EXE_yae"))
        .args(["galagern", "通盘开"])
        .arg(temp.path().join("matrix.gal"))
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    dao.stdin
        .take()
        .unwrap()
        .write_all(script.as_bytes())
        .unwrap();
    let out = dao.wait_with_output().unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8(out.stdout).unwrap();
    let lines: Vec<_> = stdout.lines().collect();
    assert_eq!(lines.len(), 2 + cases.len() * 3, "{stdout}");
    for (i, case) in cases.iter().enumerate() {
        let row: serde_json::Value = serde_json::from_str(lines[4 + i * 3]).unwrap();
        assert_eq!(
            row["数据"][0],
            serde_json::json!(case.expected),
            "{}",
            case.name
        );
    }
}
