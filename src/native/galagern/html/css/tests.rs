use super::super::css_font::Atlas;
use super::scene::MAX_TILE_ENTRIES;
use super::*;
use crate::{cuda::native::Context, native::galagern::os};
use rayon::prelude::*;
use std::{hint::black_box, time::Instant};

#[test]
fn css_scroll_reverses_at_the_current_position() {
    let mut state = ScrollState {
        from: 0,
        to: 0,
        start: 0,
        offset: 0,
    };
    state.update(Some(210), 10);
    assert_eq!(state.offset, 0);
    let before_turn = state.position(50);
    assert!((1..210).contains(&before_turn));
    state.update(Some(0), 50);
    assert_eq!(state.offset, before_turn);
    assert!((1..before_turn).contains(&state.position(90)));
    assert_eq!(state.position(50 + SCROLL_MS), 0);
}

fn fill(rect: [i32; 4], clip: [i32; 4], color: u32) -> Paint {
    Paint {
        rect,
        clip,
        color,
        kind: 0,
        data: [0; 2],
    }
}

#[test]
fn css_layer_applies_group_opacity_after_children_blend() {
    let rect = [0, 0, 1, 1];
    let ops = Prepared::new(
        Scene {
            width: WIDTH as u32,
            height: HEIGHT as u32,
            commands: vec![fill(rect, rect, 0x800000ff), fill(rect, rect, 0x8000ff00)],
        },
        0,
        DEFAULT_FRAME,
    )
    .unwrap();
    let children = PaintLists {
        tiles_x: TILES_X,
        commands: &ops.commands,
        offsets: &ops.offsets,
        indices: &ops.indices,
        coverage: &[],
        images: &[],
    };
    let rgba = children.raster::<false>(0, 0);
    assert_eq!(rgba, 0xc0008040);
    let bg = PaintLists {
        tiles_x: TILES_X,
        commands: &[],
        offsets: &[0, 0],
        indices: &[],
        coverage: &[],
        images: &[],
    };
    let group = LayerState {
        x: 0,
        y: 0,
        width: 1,
        height: 1,
        clip: rect,
        order: 0,
        motion: Motion::STILL,
    };
    assert_eq!(
        bg.animated_pixel(0, 0, &group, (0, 128), &[rgba]),
        0xff9fdfbf
    );
    assert_eq!(bg.animated_pixel(0, 0, &group, (0, 0), &[rgba]), 0xffffffff);
    let reverse = Motion {
        start: 10,
        duration: 100,
        from: 64,
        to: -32,
        alpha_from: 0,
        alpha_to: 255,
    };
    assert_eq!(reverse.sample(5), (64, 0));
    assert_eq!(reverse.sample(60), (16, 128));
    assert_eq!(reverse.sample(111), (-32, 255));
}

#[test]
#[ignore = "requires CUDA; verifies state after actual DOM paint table growth, shrink and capacity fallback"]
fn css_static_patch_matches_fresh_gpu_frames() {
    let ctx = Context::open(0).unwrap();
    let (session, _) = os::html_module(&ctx).unwrap();
    let font = Resident::load(&session, &Atlas::windows().unwrap().encode()).unwrap();
    let source = include_str!("../../../../../demos/galagern-html/fixtures/js-dom.html");
    let updated = source
        .replacen(
            "id=\"details\" class=\"details\"",
            "id=\"details\" class=\"details expanded\" style=\"width:190px\"",
            1,
        )
        .replacen(
            "Сводка с пирса.",
            "После вечернего обхода ветер стих. Запись перенесена в журнал наблюдений.",
            1,
        );
    let prepare = |s: &str| {
        Prepared::compile_dom(
            &scraper::Html::parse_document(s),
            &font.metrics,
            font.bytes,
            None,
            DEFAULT_FRAME,
        )
        .unwrap()
    };
    let base = prepare(source);
    let changed = prepare(&updated);
    let mut page = Page::upload_mutable(&session, &font, &base).unwrap();
    let read = |page: &Page| {
        page.render(0).unwrap();
        session.wait_stream().unwrap();
        page.pixels().unwrap()
    };
    let before = read(&page);
    assert!(page.patch_static(&base, &changed).unwrap());
    let after = read(&page);
    assert_ne!(before, after);
    let full = (changed.commands.len() + changed.offsets.len() + changed.indices.len()) * 4;
    let (ranges, bytes) = page.last_patch();
    println!("js-dom actual mutation ranges={ranges} table_bytes={bytes} full={full}");
    assert!(bytes > 0 && bytes < full);
    let fresh = Page::upload(&session, &font, &changed).unwrap();
    assert!(after == read(&fresh));
    assert!(!page.patch_static(&base, &changed).unwrap());
    assert!(page.patch_static(&changed, &changed).unwrap());
    assert_eq!(page.last_patch(), (0, 0));
    assert!(page.patch_static(&changed, &base).unwrap());
    assert!(read(&page) == before);
    let groups = prepare(
        "<body style='margin:0'><div id='tail' style='height:920px;background:#baf'></div>",
    );
    assert!(page.patch_static(&base, &groups).unwrap());
    assert_eq!(page.info()[1], 920);
    page.render(100).unwrap();
    session.wait_stream().unwrap();
    let last = page.pixels().unwrap();
    assert_eq!(last[0], 0xffffaabb);
    assert_eq!(page.hit_test(10, 800, 100, 0), Some("tail"));
    let too_tall = prepare("<div style='height:50000px'></div>");
    assert!(!page.patch_static(&groups, &too_tall).unwrap());
    assert_eq!(page.info()[1], 920);
    page.render(100).unwrap();
    session.wait_stream().unwrap();
    assert!(page.pixels().unwrap() == last);
}

#[test]
#[ignore = "requires CUDA; profiles CPU layout and resident scene updates without a window"]
fn css_profiles_sparse_and_dense_scene_changes() {
    use super::super::css_layout::{LayoutStage, profile_dom};

    let context = Context::open(0).unwrap();
    let (session, _) = os::html_module(&context).unwrap();
    let font = Resident::load(&session, &Atlas::windows().unwrap().encode()).unwrap();
    let html = |changed| {
        use std::fmt::Write;
        let mut html = String::from(
            "<style>body{margin:0}.card{width:300px;height:24px;background:#ededed}</style>",
        );
        for i in 0..96 {
            let style = if i < changed {
                " style='background:#cedded;width:308px'"
            } else {
                ""
            };
            write!(html, "<div class=card{style}>Card {i}</div>").unwrap();
        }
        html
    };
    let base = Prepared::compile(html(0).as_bytes(), &font.metrics, font.bytes).unwrap();
    for changed in [1, 24, 96] {
        let mut mark = Instant::now();
        let doc = scraper::Html::parse_document(&html(changed));
        let parse = mark.elapsed();
        mark = Instant::now();
        let mut stages = [0.; 3];
        let (scene, _) = profile_dom(&doc, DEFAULT_FRAME, &font.metrics, |stage| {
            stages[match stage {
                LayoutStage::Stylesheets => 0,
                LayoutStage::StyleTree => 1,
                LayoutStage::Geometry => 2,
            }] = mark.elapsed().as_secs_f64() * 1e6;
            mark = Instant::now();
        })
        .unwrap();
        let changed_scene = Prepared::new(scene, font.bytes, DEFAULT_FRAME).unwrap();
        let paint_and_pack = mark.elapsed();
        let mut page = Page::upload_mutable(&session, &font, &base).unwrap();
        mark = Instant::now();
        let patched = page.patch_static(&base, &changed_scene).unwrap();
        if !patched {
            page = Page::upload_mutable(&session, &font, &changed_scene).unwrap();
        }
        let update = mark.elapsed();
        let (_, device_ms, _) = session.timed(|| page.render(0)).unwrap();
        let render = device_ms * 1000.;
        let (_, bytes) = page.last_patch();
        let expected = Page::upload(&session, &font, &changed_scene).unwrap();
        expected.render(0).unwrap();
        assert!(page.pixels().unwrap() == expected.pixels().unwrap());
        println!(
            "cards=96 changed={changed} parse_us={:.2} stylesheets_us={:.2} style_tree_us={:.2} geometry_us={:.2} paint_pack_us={:.2} update_us={:.2} device_raster_us={render:.2} patched={patched} patch_bytes={bytes} tracked_vram_bytes={}",
            parse.as_secs_f64() * 1e6,
            stages[0],
            stages[1],
            stages[2],
            paint_and_pack.as_secs_f64() * 1e6,
            update.as_secs_f64() * 1e6,
            page.info()[3]
        );
    }
}

#[test]
#[ignore = "requires CUDA; compares resident animation to independently composed captured static frames"]
fn css_animation_card_gpu_parity() {
    let ctx = Context::open(0).unwrap();
    let (session, _) = os::html_module(&ctx).unwrap();
    let packet = Atlas::windows().unwrap().encode();
    let font = Resident::load(&session, &packet).unwrap();
    let html = include_str!("../../../../../demos/galagern-html/fixtures/js-motion.html");
    let dom = scraper::Html::parse_document(html);
    let prepared = Prepared::compile_dom(
        &dom,
        &font.metrics,
        font.bytes,
        Some("motion-card"),
        DEFAULT_FRAME,
    )
    .unwrap();
    let state = prepared.layer.as_ref().unwrap().state;
    let p = Page::upload(&session, &font, &prepared).unwrap();
    let static_frame = |source: &str| {
        let prep = Prepared::compile(source.as_bytes(), &font.metrics, font.bytes).unwrap();
        let page = Page::upload(&session, &font, &prep).unwrap();
        page.render(0).unwrap();
        session.wait_stream().unwrap();
        page.pixels().unwrap()
    };
    let original = static_frame(html);
    let background = static_frame(&html.replace(
        "id=\"motion-card\"",
        "id=\"motion-card\" style=\"display:none\"",
    ));
    assert_eq!(p.hit_test(100, 320, 0, 0), Some("play"));
    assert_eq!(
        p.hit_test(state.x + 10, state.y + 10, 0, 0),
        Some("motion-card")
    );
    p.start_animation(
        "motion-card",
        Animation {
            start_ms: 0,
            duration_ms: 400,
            offsets: [0, 96],
            opacity: [1., 0.5],
        },
    )
    .unwrap();
    let at = |x: i32, y: i32| y as usize * WIDTH + x as usize;
    let mut total = 0;
    for (tick, shift, alpha) in [
        (0, 0, 255u32),
        (200, 48, 191),
        (400, 96, 128),
        (725, 96, 128),
    ] {
        p.render_at(0, tick).unwrap();
        session.wait_stream().unwrap();
        let pixels = p.pixels().unwrap();
        assert_eq!(
            p.hit_test(state.x + shift + 10, state.y + 10, 0, tick),
            Some("motion-card")
        );
        if shift > 0 {
            assert_ne!(
                p.hit_test(state.x + 8, state.y + 8, 0, tick),
                Some("motion-card")
            )
        }
        let mut max_error = 0;
        let mut nonexact = 0;
        let mut changed = 0;
        for y in 0..HEIGHT as i32 {
            for x in 0..WIDTH as i32 {
                let base = background[at(x, y)];
                let inside = x - shift >= state.x
                    && x - shift < state.x + state.width as i32
                    && y >= state.y
                    && y < state.y + state.height as i32
                    && within(state.clip, x, y);
                let reference = if inside {
                    original[at(x - shift, y)]
                } else {
                    base
                };
                let actual = pixels[at(x, y)];
                let mut err = 0;
                for ch in [0u32, 8, 16] {
                    let expected = (((base >> ch) & 255) * (255 - alpha)
                        + ((reference >> ch) & 255) * alpha
                        + 127)
                        / 255;
                    err = err.max(((actual >> ch) & 255).abs_diff(expected));
                }
                nonexact += usize::from(err > 0);
                max_error = max_error.max(err);
                changed += usize::from(actual != original[at(x, y)]);
            }
        }
        println!(
            "motion tick={tick} shift={shift} max_channel_error={max_error} nonexact={nonexact} changed_from_static={changed}"
        );
        assert!(
            max_error <= 1,
            "group composition must match full-frame reference to one quantization step"
        );
        if shift > 0 {
            assert!(changed > 1000)
        }
        total += pixels.len();
    }
    let overlay = r##"<style>body{margin:0}.stage{position:relative;width:90px;height:40px;overflow:hidden;background:#000}.card{width:50px;height:30px;background:red}.top{position:absolute;left:40px;top:0;width:10px;height:30px;background:blue}</style><div class=stage><div id=m class=card></div><div id=top class=top></div></div>"##;
    let prep = Prepared::compile_dom(
        &scraper::Html::parse_document(overlay),
        &font.metrics,
        font.bytes,
        Some("m"),
        DEFAULT_FRAME,
    )
    .unwrap();
    let page = Page::upload(&session, &font, &prep).unwrap();
    page.start_animation(
        "m",
        Animation {
            start_ms: 0,
            duration_ms: 400,
            offsets: [0, 64],
            opacity: [1., 0.5],
        },
    )
    .unwrap();
    page.render_at(0, 200).unwrap();
    session.wait_stream().unwrap();
    let px = page.pixels().unwrap();
    assert_eq!(px[at(45, 10)], 0xffff0000);
    assert_eq!(page.hit_test(45, 10, 0, 200), Some("top"));
    assert_eq!(px[at(12, 10)], 0xff000000);
    assert_eq!(px[at(55, 10)], 0xff000000 | 191);
    println!("motion verified {total} pixels + foreground order, clipping, hit tests");
}

#[test]
#[ignore = "Nsight CUDA API audit; only one export after the final resident tick"]
fn css_animation_resident_trace() {
    let ctx = Context::open(0).unwrap();
    let (session, _) = os::html_module(&ctx).unwrap();
    let font = Resident::load(&session, &Atlas::windows().unwrap().encode()).unwrap();
    let doc = scraper::Html::parse_document(include_str!(
        "../../../../../demos/galagern-html/fixtures/js-motion.html"
    ));
    let prep = Prepared::compile_dom(
        &doc,
        &font.metrics,
        font.bytes,
        Some("motion-card"),
        DEFAULT_FRAME,
    )
    .unwrap();
    let page = Page::upload(&session, &font, &prep).unwrap();
    page.start_animation(
        "motion-card",
        Animation {
            start_ms: 0,
            duration_ms: 400,
            offsets: [0, 96],
            opacity: [1., 0.5],
        },
    )
    .unwrap();
    for tick in 0..64 {
        page.render_at(0, tick * 7).unwrap();
        session.wait_stream().unwrap();
    }
    assert_eq!(page.pixels().unwrap().len(), WIDTH * HEIGHT);
}

#[test]
fn css_renderer_tiles_preserve_paint_order_and_clip() {
    let scene = Scene {
        width: WIDTH as u32,
        height: HEIGHT as u32,
        commands: vec![
            fill([0, 0, 64, 64], [0, 0, 64, 64], 0xff_ff_00_00),
            fill([0, 0, 64, 64], [31, 31, 33, 33], 0x80_00_00_ff),
        ],
    };
    let packed = Prepared::new(scene, 0, DEFAULT_FRAME).unwrap();
    let lists = PaintLists {
        tiles_x: TILES_X,
        commands: &packed.commands,
        offsets: &packed.offsets,
        indices: &packed.indices,
        coverage: &[],
        images: &[],
    };
    assert_eq!(lists.pixel(31, 31), 0xff_7f_00_80);
    assert_eq!(lists.pixel(32, 32), 0xff_7f_00_80);
    assert_eq!(lists.pixel(33, 32), 0xff_ff_00_00);
    assert_eq!(lists.pixel(64, 64), 0xff_ff_ff_ff);
    let crowded = Scene {
        width: WIDTH as u32,
        height: HEIGHT as u32,
        commands: (0..=MAX_TILE_ENTRIES)
            .map(|_| fill([0, 0, 1, 1], [0, 0, 1, 1], 0xff_00_00_00))
            .collect(),
    };
    assert!(Prepared::new(crowded, 0, DEFAULT_FRAME).is_err());
    let bad_atlas = Scene {
        width: WIDTH as u32,
        height: HEIGHT as u32,
        commands: vec![Paint {
            kind: 1,
            data: [96, 4 | (4 << 16)],
            ..fill([0, 0, 4, 4], [0, 0, 4, 4], 0xff_00_00_00)
        }],
    };
    assert!(Prepared::new(bad_atlas, 100, DEFAULT_FRAME).is_err());
}

#[test]
#[ignore = "requires a CUDA device, suitable for a CUDA API trace"]
fn css_renderer_scroll_keeps_buffers_resident() {
    let context = Context::open(0).unwrap();
    let (session, _) = os::html_module(&context).unwrap();
    let packet = Atlas::windows().unwrap().encode();
    let font = Resident::load(&session, &packet).unwrap();
    let html = include_bytes!("../../../../../demos/galagern-html/fixtures/css-dashboard.html");
    let prepared = Prepared::compile(html, &font.metrics, font.bytes).unwrap();
    let page = Page::upload(&session, &font, &prepared).unwrap();
    for i in 0..64 {
        page.render(i * 83 % (prepared.height - HEIGHT as u32 + 1))
            .unwrap();
        session.wait_stream().unwrap();
    }
    // A single, explicit export after all 64 frames makes readback
    // distinguishable from the resident render calls in the trace.
    assert_eq!(page.pixels().unwrap().len(), WIDTH * HEIGHT);
}

#[test]
#[ignore = "requires a CUDA device, run in release for timing"]
fn css_renderer_cuda_matches_cpu() {
    let baseline = super::super::affinity::Baseline::new(16).unwrap();
    let context = Context::open(0).unwrap();
    let (session, module) = os::html_module(&context).unwrap();
    let packet = Atlas::windows().unwrap().encode();
    let (_, coverage) = Atlas::decode(&packet).unwrap();
    let font = Resident::load(&session, &packet).unwrap();
    let fixtures: [(&str, &[u8]); 4] = [
        (
            "dashboard",
            include_bytes!("../../../../../demos/galagern-html/fixtures/css-dashboard.html"),
        ),
        (
            "release",
            include_bytes!("../../../../../demos/galagern-html/fixtures/css-release.html"),
        ),
        (
            "js-motion-css",
            include_bytes!("../../../../../demos/galagern-html/fixtures/js-motion.html"),
        ),
        (
            "js-dom-css",
            include_bytes!("../../../../../demos/galagern-html/fixtures/js-dom.html"),
        ),
    ];
    let mut serial = vec![0; WIDTH * HEIGHT];
    let mut parallel = vec![0; WIDTH * HEIGHT];
    println!(
        "css_cpu_baseline cores={:?} cuda_module={module} shared_font_bytes={}",
        baseline.cpu_ids, font.bytes
    );
    for (name, html) in fixtures {
        let prepared = Prepared::compile(html, &font.metrics, font.bytes).unwrap();
        let page = Page::upload(&session, &font, &prepared).unwrap();
        let lists = PaintLists {
            tiles_x: TILES_X,
            commands: &prepared.commands,
            offsets: &prepared.offsets,
            indices: &prepared.indices,
            coverage,
            images: &[],
        };
        let mut timings = Vec::new();
        let room = prepared.height - HEIGHT as u32;
        for i in 0..34 {
            let offset = i * 31 % (room + 1);
            let shade_row = |(y, row): (usize, &mut [u32])| {
                for (x, pixel) in row.iter_mut().enumerate() {
                    *pixel = lists.pixel(x, y + offset as usize);
                }
            };
            let pin = baseline.pin_serial().unwrap();
            let start = Instant::now();
            serial
                .chunks_exact_mut(WIDTH)
                .enumerate()
                .for_each(shade_row);
            let single = start.elapsed();
            drop(pin);
            let start = Instant::now();
            baseline.pool.install(|| {
                parallel
                    .par_chunks_exact_mut(WIDTH)
                    .enumerate()
                    .for_each(shade_row);
            });
            let multi = start.elapsed();
            let start = Instant::now();
            page.render(black_box(offset)).unwrap();
            session.wait_stream().unwrap();
            let gpu = start.elapsed();
            let actual = page.pixels().unwrap();
            assert!(serial == parallel, "CPU reference at y={offset}");
            assert_eq!(
                actual.iter().zip(&parallel).position(|(a, b)| a != b),
                None,
                "{name} GPU pixel mismatch at y={offset}",
            );
            if i >= 3 {
                timings.push([single, multi, gpu]);
            }
        }
        let percentile = |column: usize, n: usize| {
            let mut values: Vec<_> = timings.iter().map(|sample| sample[column]).collect();
            values.sort_unstable();
            values[(values.len() * n).div_ceil(100) - 1].as_secs_f64() * 1000.0
        };
        println!(
            "css_paint {name} html_bytes={} height={} commands={} vram_bytes={} pixels={} verified_frames=34 samples=31 ms_p50_p95=cpu1:{:.3}/{:.3},cpu{}:{:.3}/{:.3},gpu:{:.3}/{:.3}",
            html.len(),
            prepared.height,
            page.command_count,
            page.resident_bytes,
            WIDTH * HEIGHT,
            percentile(0, 50),
            percentile(0, 95),
            baseline.cpu_ids.len(),
            percentile(1, 50),
            percentile(1, 95),
            percentile(2, 50),
            percentile(2, 95),
        );
    }
}
