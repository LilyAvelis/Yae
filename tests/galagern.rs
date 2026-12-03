#![cfg(windows)]

use std::{
    io::Write,
    process::{Command, Stdio},
};

#[test]
#[ignore = "requires Windows and CUDA with compute_120 support"]
fn galagern_executes_and_resumes_in_one_gpu_session() {
    let mut child = Command::new(env!("CARGO_BIN_EXE_yae"))
        .arg("galagern")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("start Galagern");
    let commands = concat!(
        "作图样|作图链|作图行 16|查物述\n",
        "作图样|作态再 1\n",
        "查物述\n",
        "作态再 3|查物述\n",
        "查物述\n",
        "作图样|作图链|作图行 0|查态值\n",
        "作图样|作图链|作图行 1 -> 晨\n",
        "作态再 $晨 15 -> 暮\n",
        "查态值 $晨\n",
        "查态值 $暮\n",
        "查态值 $不存在\n",
        "作态再 $暮 1 -> 晨\n",
        "查态值 $晨\n",
    );
    child
        .stdin
        .take()
        .unwrap()
        .write_all(commands.as_bytes())
        .expect("write DAO commands");
    let output = child.wait_with_output().expect("wait for Galagern");
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let output = String::from_utf8(output.stdout).expect("UTF-8 results");
    assert_eq!(
        output.lines().collect::<Vec<_>>(),
        [
            r#"{"type":"State","objects":2,"tick":16}"#,
            r#"{"error":2}"#,
            r#"{"type":"State","objects":2,"tick":16}"#,
            r#"{"type":"State","objects":2,"tick":19}"#,
            r#"{"type":"State","objects":2,"tick":19}"#,
            r#"[{"id":1,"value":1},{"id":2,"value":2}]"#,
            r#"{"type":"State","objects":2,"tick":1}"#,
            r#"{"type":"State","objects":2,"tick":16}"#,
            r#"[{"id":1,"value":2},{"id":2,"value":1}]"#,
            r#"[{"id":1,"value":1},{"id":2,"value":2}]"#,
            r#"{"error":5}"#,
            r#"{"error":6}"#,
            r#"[{"id":1,"value":2},{"id":2,"value":1}]"#,
        ]
    );
}
