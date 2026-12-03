#![cfg(windows)]

#[allow(dead_code)]
#[path = "../galagern/abi.rs"]
mod abi;
#[path = "../galagern/package.rs"]
mod package;
#[path = "../galagern/spiral_program.rs"]
mod spiral_program;

use self::package::{Operation, Package};
use std::{
    fmt::Write as _,
    fs,
    io::Write,
    path::Path,
    process::{Command, Output, Stdio},
};

#[test]
#[ignore = "requires the Rust PTX build and a Windows CUDA device with compute_120 support"]
fn dao_spiral_program_is_addressed_and_restored() {
    const TARGET: &str = "@根木";
    const PROGRAM: &str = "@根木木";
    const TIMES: [u32; 5] = [0, 250, 1500, 34_999, u32::MAX];
    const PLANE_BYTES: usize = abi::DESKTOP_WAVE_SIDE * abi::DESKTOP_WAVE_SIDE;
    let temp = tempfile::tempdir().unwrap();
    let volume = temp.path().join("Spiral.gal");
    let mut nodes = spiral_program::spiral();
    let mut commands = format!(
        "作址生 @根 幻景\n作址生 {TARGET} 波程\n{}\n",
        spiral_program::install_command(PROGRAM, &nodes)
    );
    for millis in TIMES {
        writeln!(
            commands,
            "作图波 {TARGET} {millis}\n查址读 {TARGET}\n算图程 {PROGRAM} {TARGET} {millis}\n查址读 {TARGET}"
        ).unwrap();
    }
    commands.push_str("通盘存\n");
    let first = replies(dao_session(&volume, &commands), 0);
    let lines = first.lines().collect::<Vec<_>>();
    assert_eq!(lines.len(), 3 + TIMES.len() * 4 + 1, "{first}");
    assert_eq!(string_field(lines[1], "地址"), PROGRAM);
    let decode = |line| {
        let hex = string_field(line, "数据");
        (0..hex.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&hex[i..i + 2], 16).unwrap())
            .collect::<Vec<_>>()
    };
    for (pair, time) in lines[3..lines.len() - 1].chunks_exact(4).zip(TIMES) {
        assert_eq!(pair[0], pair[2]);
        assert_eq!(string_field(pair[1], "Deva"), string_field(pair[3], "Deva"));
        let builtin = decode(pair[1]);
        let graph = decode(pair[3]);
        assert_eq!(graph.len(), PLANE_BYTES * 4);
        for (cell, (a, b)) in builtin.into_iter().zip(graph).enumerate() {
            assert!(
                a.abs_diff(b) <= 1,
                "at {time} ms, byte {cell}: {a} versus {b}"
            );
        }
    }

    // Change the stored height node to a constant, then install an invalid edge
    // at the same address. Both changes must invalidate the cached GPU plan.
    let height = nodes.iter_mut().find(|node| node.output == 1).unwrap();
    height.op = spiral_program::format::Op::Constant;
    height.parameter = 7.0f32.to_bits();
    let changed = spiral_program::install_command(PROGRAM, &nodes);
    nodes[2].left = 2;
    let invalid = spiral_program::install_command(PROGRAM, &nodes);
    let second = replies(
        dao_session(
            &volume,
            &format!(
                "查址述 {PROGRAM}\n算图程 {PROGRAM} {TARGET} 1500\n查址读 {TARGET}\n{changed}\n算图程 {PROGRAM} {TARGET} 1500\n查址读 {TARGET}\n{invalid}\n算图程 {PROGRAM} {TARGET} 1500\n查址读 {TARGET}\n"
            ),
        ),
        1,
    );
    let second = second.lines().collect::<Vec<_>>();
    assert_eq!(second.len(), 9);
    assert_eq!(
        string_field(second[0], "Deva"),
        string_field(lines[1], "Deva")
    );
    assert_eq!(
        string_field(second[2], "数据"),
        string_field(lines[14], "数据")
    );
    assert!(
        decode(second[5])[..PLANE_BYTES]
            .iter()
            .all(|&height| height == 7)
    );
    assert_eq!(second[7], r#"{"错误":1}"#);
    assert_eq!(second[5], second[8]);
}

fn dao_session(volume: &Path, script: &str) -> Output {
    let mut child = Command::new(env!("CARGO_BIN_EXE_yae"))
        .args(["galagern", "通盘开"])
        .arg(volume)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("start Galagern");
    child
        .stdin
        .take()
        .unwrap()
        .write_all(script.as_bytes())
        .expect("write DAO commands");
    child.wait_with_output().expect("wait for Galagern")
}

fn replies(output: Output, expected_code: i32) -> String {
    assert_eq!(
        output.status.code(),
        Some(expected_code),
        "Galagern stdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );
    String::from_utf8(output.stdout).expect("UTF-8 DAO replies")
}

fn string_field<'a>(reply: &'a str, key: &str) -> &'a str {
    let (_, value) = reply
        .split_once(&format!("\"{key}\":\""))
        .unwrap_or_else(|| panic!("missing {key} in {reply}"));
    value.split_once('"').expect("closed JSON string").0
}

#[test]
#[ignore = "requires the Rust PTX build and a Windows CUDA device with compute_120 support"]
fn dao_wave_writes_native_planes_in_place() {
    const SIDE: usize = abi::DESKTOP_WAVE_SIDE;
    let temp = tempfile::tempdir().expect("create temporary volume directory");
    let volume = temp.path().join("Wave.gal");
    let output = replies(
        dao_session(
            &volume,
            concat!(
                "作址生 @根 幻景\n",
                "作图波 @根木 0\n查址读 @根木\n",
                "作图波 @根木 250\n查址读 @根木\n",
                "作图波 @根木 34999\n查址读 @根木\n",
                "作图波 @根木 -1\n查址读 @根木\n",
                "作图波 @根木木 123\n查址读 @根木\n",
                "通盘存\n",
            ),
        ),
        1,
    );
    let lines: Vec<_> = output.lines().collect();
    assert_eq!(lines.len(), 12, "{output}");
    let deva = string_field(lines[0], "Deva");
    for (frame, millis) in [0, 250, 34_999].into_iter().enumerate() {
        assert_eq!(lines[1 + frame * 2], r#"{"格":576}"#);
        let reply = lines[2 + frame * 2];
        assert_eq!(string_field(reply, "Deva"), deva);
        assert!(
            reply.contains(&format!("\"版本\":{},", frame + 2)),
            "{reply}"
        );
        assert!(reply.contains(concat!(
            r#""尺寸":[24,24],"层":[{"名":"高","型":"u8"},{"名":"红","型":"u8"},"#,
            r#"{"名":"绿","型":"u8"},{"名":"蓝","型":"u8"}]"#,
        )));
        let data = string_field(reply, "数据");
        assert_eq!(data.len(), SIDE * SIDE * 4 * 2);
        for index in 0..SIDE * SIDE {
            let expected = wave_cpu(index, millis);
            for (plane, reference) in expected.into_iter().enumerate() {
                let offset = (plane * SIDE * SIDE + index) * 2;
                let actual = u8::from_str_radix(&data[offset..offset + 2], 16).unwrap();
                assert!(
                    actual.abs_diff(reference) <= 1,
                    "{millis} ms, cell {index}, plane {plane}: {actual} vs {reference}"
                );
            }
        }
    }
    assert_ne!(
        string_field(lines[2], "数据"),
        string_field(lines[4], "数据")
    );
    assert_eq!(lines[7], r#"{"错误":1}"#);
    assert_eq!(lines[8], lines[6]);
    assert_eq!(lines[9], r#"{"错误":2}"#);
    assert_eq!(lines[10], lines[6]);
    assert_eq!(
        replies(dao_session(&volume, "查址读 @根木\n"), 0).trim_end(),
        lines[6],
    );
}

fn wave_cpu(index: usize, millis: u32) -> [u8; 4] {
    const SIDE: usize = abi::DESKTOP_WAVE_SIDE;
    let center = (SIDE as f32 - 1.0) * 0.5;
    let x = (index % SIDE) as f32 - center;
    let z = (index / SIDE) as f32 - center;
    let seconds = millis as f32 * 0.001;
    let radius = x.hypot(z);
    let phase = 1.02 * radius - 2.0 * z.atan2(x) - 3.1 * seconds;
    let crest = phase.cos();
    let ripple = (0.39 * (x + z) + 2.2 * seconds).sin();
    let envelope = (radius / 3.0).min(1.0);
    let mix = 0.5 + 0.5 * (phase + 0.7).sin() * envelope;
    let glow = (0.7 + crest * 0.25 * envelope).clamp(0.0, 1.0);
    [
        (86.0 + 49.0 * crest * envelope + 23.0 * ripple) as u8,
        ((113.0 - 83.0 * mix) * glow) as u8,
        ((76.0 + 160.0 * mix) * glow) as u8,
        ((246.0 - 24.0 * mix) * glow) as u8,
    ]
}

#[test]
#[ignore = "requires the Rust PTX build and a Windows CUDA device with compute_120 support"]
fn dao_math_keeps_inputs_and_results_in_native_planes() {
    let temp = tempfile::tempdir().expect("create temporary volume directory");
    let volume = temp.path().join("Math.gal");
    let output = replies(
        dao_session(
            &volume,
            concat!(
                "作址生 @根 程序\n",
                "作图置 @根木 2x2 令:u32,参:u32 0100000003000000020000000000000001000000000000000200000000000000\n",
                "作数列 3 7 3 3\n",
                "算图行 @根木\n",
                "查数果 0 3\n",
                "算图行 @根木 值\n",
                "查数果 0 3\n",
                "作址生 @根木 后段\n",
                "作图置 @根木木 2 令:u32,参:u32 01000000000000000300000000000000\n",
                "算图批 @根木 @根木木\n",
                "查数果 0 3\n",
                "算图批 @根木 @根火\n",
                "查数果 0 3\n",
                "作亮层 4\n",
                "算亮和\n",
                "查亮点 3 2\n",
                "算亮显\n",
                "查亮点 3 2\n",
            ),
        ),
        1,
    );
    let lines: Vec<_> = output.lines().collect();
    assert_eq!(lines.len(), 18, "{output}");
    assert_eq!(lines[4], r#"{"数据":[[0,20,8],[0,22,4],[0,28,4]]}"#);
    assert_eq!(lines[6], r#"{"数据":[[0,42,4],[0,46,4],[0,58,4]]}"#);
    assert_eq!(lines[9], r#"{"数":3,"阶段":2,"层":["态","值","步"]}"#);
    assert_eq!(lines[10], r#"{"数据":[[0,23,2],[0,25,2],[0,31,2]]}"#);
    assert_eq!(lines[12], lines[10], "{output}");
    assert_eq!(lines[15], r#"{"亮":16}"#);
    assert_eq!(lines[17], r#"{"亮":8}"#);
}

#[test]
#[ignore = "requires the Rust PTX build and a Windows CUDA device with compute_120 support"]
fn galagern_os_shares_and_restores_native_dao_objects() {
    let temp = tempfile::tempdir().expect("create temporary volume directory");
    let volume = temp.path().join("Galagern OS.gal");
    let reader = Package::assemble(
        "看者",
        &[
            Operation::Wait("色表"),
            Operation::Histogram,
            Operation::ExpectDenied,
            Operation::Exit,
        ],
    )
    .expect("assemble reader");
    let writer = Package::assemble(
        "写者",
        &[
            Operation::Publish {
                label: "色表",
                reader: "看者",
                data: &[0, 2, 2, 1, 2, 0],
            },
            Operation::Exit,
        ],
    )
    .expect("assemble writer");
    let first = replies(
        dao_session(
            &volume,
            &format!(
                concat!(
                    "作址生 @根 档案\n",
                    "作址系 @根木 字节 48656c6c6f\n",
                    "作址标 @根木 \"档案 乙\"\n",
                    "查址读 @根木\n",
                    "{}\n",
                    "{}\n",
                    "作程行 看者 写者\n",
                    "查程迹\n",
                    "查址找 @根 色表\n",
                    "作址生 @根木 图片\n",
                    "作图置 @根木木 2x2x2 红:u8,绿:u8,蓝:u8 ",
                    "010203040506070810111213141516172021222324252627\n",
                    "作图添 @根木木 亮:u16 0a0014001e00280032003c0046005000\n",
                    "查图形 @根木木\n",
                    "查图点 @根木木 1 0 1\n",
                    "read @根木\n",
                    "通盘存\n",
                ),
                reader.install_command(),
                writer.install_command(),
            ),
        ),
        1,
    );
    let lines: Vec<_> = first.lines().collect();
    assert_eq!(lines.len(), 16, "{first}");
    let [
        created,
        bound,
        renamed,
        object,
        reader,
        writer,
        run,
        trace,
        table,
        image,
        rgb,
        with_luminance,
        shape,
        pixel,
        rejected,
        saved,
    ] = lines.as_slice()
    else {
        unreachable!()
    };

    let deva = string_field(created, "Deva");
    assert_eq!(deva.chars().count(), 41);
    assert!(created.contains("\"版本\":1"), "{created}");
    for reply in [bound, renamed, object] {
        assert_eq!(string_field(reply, "地址"), "@根木");
        assert_eq!(string_field(reply, "Deva"), deva);
        assert!(reply.contains("\"版本\":2"), "{reply}");
    }
    assert_eq!(string_field(renamed, "名称"), "档案 乙");
    assert_eq!(string_field(object, "数据"), "48656c6c6f");
    assert_eq!(string_field(object, "文字"), "Hello");
    assert_eq!(string_field(reader, "名称"), "看者");
    assert_eq!(string_field(writer, "名称"), "写者");
    assert!(run.contains("\"拒写\":1,\"直方图\":[2,1,3]"), "{run}");
    assert!(run.contains("\"完成\":2,\"失败\":0"), "{run}");
    let mut events = *trace;
    for event in ["等待", "发布", "唤醒", "计数", "拒写"] {
        let (_, after) = events
            .split_once(&format!("\"事件\":\"{event}\""))
            .unwrap_or_else(|| panic!("missing or misordered {event} in {trace}"));
        events = after;
    }
    let image_id = string_field(image, "Deva");
    for (reply, version) in [(image, 1), (rgb, 2), (with_luminance, 3)] {
        assert_eq!(string_field(reply, "地址"), "@根木木");
        assert_eq!(string_field(reply, "Deva"), image_id);
        assert!(reply.contains(&format!("\"版本\":{version},")), "{reply}");
    }
    assert_eq!(
        *shape,
        concat!(
            r#"{"格式":"Yae","尺寸":[2,2,2],"层":["#,
            r#"{"名":"红","型":"u8"},{"名":"绿","型":"u8"},"#,
            r#"{"名":"蓝","型":"u8"},{"名":"亮","型":"u16"}]}"#,
        ),
    );
    assert_eq!(
        *pixel,
        concat!(
            r#"{"层":[{"名":"红","型":"u8","值":6},"#,
            r#"{"名":"绿","型":"u8","值":21},{"名":"蓝","型":"u8","值":37},"#,
            r#"{"名":"亮","型":"u16","值":60}]}"#,
        ),
    );
    assert_eq!(**rejected, format!("{{\"错误\":{}}}", abi::UNKNOWN_COMMAND));
    assert!(saved.contains("\"保存\":true"), "{saved}");

    let original = fs::read(&volume).expect("read saved volume");
    assert!(original.starts_with(&abi::VOLUME_MAGIC));
    let table_path = string_field(table, "地址");
    let second = replies(
        dao_session(
            &volume,
            &format!(
                "查址读 @根木\n查址读 {table_path}\n查程迹\n作程行 看者\n\
                 查址述 @根木木\n查图形 @根木木\n查图点 @根木木 1 0 1\n"
            ),
        ),
        0,
    );
    let lines: Vec<_> = second.lines().collect();
    assert_eq!(lines.len(), 7, "{second}");
    assert_eq!(lines[0], *object);
    assert_eq!(string_field(lines[1], "地址"), table_path);
    assert_eq!(string_field(lines[1], "Deva"), string_field(table, "Deva"));
    assert_eq!(string_field(lines[1], "数据"), "000202010200");
    assert_eq!(lines[2], "{\"轨迹\":[]}");
    assert!(
        lines[3].contains("\"拒写\":1,\"直方图\":[2,1,3]"),
        "{second}"
    );
    assert_eq!(lines[4], *with_luminance);
    assert_eq!(lines[5], *shape);
    assert_eq!(lines[6], *pixel);

    let corrupt = temp.path().join("corrupt.gal");
    let mut tampered = original.clone();
    *tampered.last_mut().expect("nonempty volume") ^= 1;
    fs::write(&corrupt, &tampered).expect("write corrupted copy");
    let output = dao_session(&corrupt, "");
    assert!(!output.status.success(), "corrupted volume booted");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains(&format!("卷无法加载，错误 {}", abi::BAD_VOLUME)),
        "{stderr}"
    );
    assert_eq!(fs::read(&corrupt).expect("read corrupted copy"), tampered);
    assert_eq!(fs::read(&volume).expect("read original volume"), original);
}
