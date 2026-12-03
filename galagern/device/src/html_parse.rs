//! Device-only parser for an explicit, balanced HTML body. Each worker owns
//! tokens whose first byte lies in its 1 KiB tile. Group summaries carry the
//! surviving open elements and unmatched close count; composing those summaries
//! supplies preorder offsets and the exact opening stack at every tile boundary.
use crate::html_atlas::{
    BACKGROUND, DEPTH, END, KIND, NO_PARENT, PARENT, TEXT_LEN, TEXT_RANK, TEXT_START,
};
use core::{
    ptr, slice,
    sync::atomic::{AtomicU32, Ordering},
};

const TILE: usize = 1024;
const GROUP: usize = 64;
const DEPTH_LIMIT: usize = 32;
const HEADER: usize = 16;
const RECORD: usize = 144;
const PREFIX: usize = 72;
const TOKEN_LIMIT: usize = 64 * 1024;
const SYNTAX: u32 = 1;
const CAPACITY: u32 = 2;
type R<T> = Result<T, u32>;

unsafe fn fail(meta: *mut u32, status: u32) {
    unsafe { (*meta.cast::<AtomicU32>()).fetch_max(status, Ordering::Relaxed) };
}
unsafe fn failed(meta: *mut u32) -> bool {
    unsafe { (*meta.cast::<AtomicU32>()).load(Ordering::Relaxed) != 0 }
}
fn space(b: u8) -> bool {
    matches!(b, b' ' | b'\n' | b'\r' | b'\t' | 12)
}
fn trim(mut s: &[u8]) -> &[u8] {
    while s.first().is_some_and(|&b| space(b)) {
        s = &s[1..];
    }
    while s.last().is_some_and(|&b| space(b)) {
        s = &s[..s.len() - 1];
    }
    s
}
fn number(b: u8) -> Option<u32> {
    match b {
        b'0'..=b'9' => Some((b - b'0') as u32),
        b'a'..=b'f' => Some((b - b'a' + 10) as u32),
        b'A'..=b'F' => Some((b - b'A' + 10) as u32),
        _ => None,
    }
}
fn style(value: &[u8]) -> R<u32> {
    let mut color = 0;
    for rule in value.split(|&b| b == b';') {
        let rule = trim(rule);
        if rule.is_empty() {
            continue;
        }
        let sep = rule.iter().position(|&b| b == b':').ok_or(SYNTAX)?;
        if !matches!(trim(&rule[..sep]), b"background" | b"background-color") {
            return Err(SYNTAX);
        }
        let hex = trim(&rule[sep + 1..]).strip_prefix(b"#").ok_or(SYNTAX)?;
        if !matches!(hex.len(), 3 | 6) {
            return Err(SYNTAX);
        }
        let mut rgb = [0u8; 4];
        rgb[3] = 255;
        for i in 0..3 {
            rgb[i] = if hex.len() == 3 {
                number(hex[i]).ok_or(SYNTAX)? * 17
            } else {
                number(hex[2 * i]).ok_or(SYNTAX)? * 16 + number(hex[2 * i + 1]).ok_or(SYNTAX)?
            } as u8;
        }
        color = u32::from_le_bytes(rgb);
    }
    Ok(color)
}
// Distinct tag codes allow exact cross-tile close matching even for tags with the same render kind.
const BODY: u32 = 10;
const MAIN: u32 = 11;
const DIV: u32 = 12;
const UL: u32 = 13;
const OL: u32 = 14;
const SPAN: u32 = 15;
const STRONG: u32 = 16;
const EM: u32 = 17;
const ARTICLE: u32 = 18;
const H4: u32 = 19;
const H5: u32 = 20;
const H6: u32 = 21;
const CARD: u32 = 22;
const HTML: u32 = 23;
const HEAD: u32 = 24;
const TITLE: u32 = 25;
const META: u32 = 26;
fn tag_id(name: &[u8]) -> R<u32> {
    Ok(match name {
        b"body" => BODY,
        b"main" => MAIN,
        b"div" => DIV,
        b"ul" => UL,
        b"ol" => OL,
        b"span" => SPAN,
        b"strong" => STRONG,
        b"em" => EM,
        b"article" => ARTICLE,
        b"section" => 7,
        b"card" => CARD,
        b"h1" => 2,
        b"h2" => 3,
        b"h3" => 4,
        b"h4" => H4,
        b"h5" => H5,
        b"h6" => H6,
        b"p" => 5,
        b"li" => 6,
        b"a" => 8,
        b"html" => HTML,
        b"head" => HEAD,
        b"title" => TITLE,
        b"meta" => META,
        _ => return Err(SYNTAX),
    })
}
fn kind(tag: u32) -> u32 {
    match tag {
        ARTICLE | CARD => 7,
        H4 | H5 | H6 => 4,
        2..=8 => tag,
        _ => 0,
    }
}
fn child_ok(parent: u32, child: u32) -> bool {
    let inline = matches!(child, SPAN | STRONG | EM | 8);
    if child == 6 {
        return matches!(parent, UL | OL);
    }
    match parent {
        UL | OL | 8 => false,
        2..=5 | H4 | H5 | H6 | SPAN | STRONG | EM => inline,
        _ => true,
    }
}
#[derive(Clone, Copy)]
struct Tag {
    id: u32,
    close: bool,
    color: u32,
    after: usize,
}
fn tag(data: &[u8], at: usize) -> R<Tag> {
    // Bound every inner scan, including whitespace and unterminated attribute names.
    let rest = &data[at + 1..data.len().min(at + 2 + TOKEN_LIMIT)];
    let mut i = usize::from(rest.first() == Some(&b'/'));
    let close = i != 0;
    let start = i;
    while i < rest.len() && (rest[i].is_ascii_lowercase() || rest[i].is_ascii_digit()) {
        i += 1;
    }
    let id = tag_id(&rest[start..i])?;
    let mut color = 0;
    let mut saw_style = false;
    loop {
        if i >= rest.len() || i > TOKEN_LIMIT {
            return Err(SYNTAX);
        }
        if rest[i] == b'>' {
            return Ok(Tag {
                id,
                close,
                color,
                after: at + i + 2,
            });
        }
        if !space(rest[i]) {
            return Err(SYNTAX);
        }
        while i < rest.len() && space(rest[i]) {
            i += 1;
        }
        if rest.get(i) == Some(&b'>') {
            continue;
        }
        if close {
            return Err(SYNTAX);
        }
        let key = i;
        while i < rest.len()
            && (rest[i].is_ascii_lowercase() || rest[i] == b'-' || rest[i].is_ascii_digit())
        {
            i += 1;
        }
        let name = &rest[key..i];
        if !(matches!(
            name,
            b"style" | b"class" | b"id" | b"href" | b"lang" | b"charset"
        ) || name.starts_with(b"data-"))
        {
            return Err(SYNTAX);
        }
        if rest.get(i) != Some(&b'=') {
            return Err(SYNTAX);
        }
        i += 1;
        let quote = *rest.get(i).ok_or(SYNTAX)?;
        if !matches!(quote, b'"' | b'\'') {
            return Err(SYNTAX);
        }
        i += 1;
        let start = i;
        while i < rest.len() && i <= TOKEN_LIMIT && rest[i] != quote {
            if matches!(rest[i], b'<' | b'>' | 0) || !rest[i].is_ascii() {
                return Err(SYNTAX);
            }
            i += 1;
        }
        if rest.get(i) != Some(&quote) {
            return Err(SYNTAX);
        }
        if name == b"style" {
            if saw_style {
                return Err(SYNTAX);
            }
            saw_style = true;
            color = style(&rest[start..i])?;
        }
        i += 1;
    }
}
fn skip_space(s: &[u8], mut i: usize) -> usize {
    while i < s.len() && space(s[i]) {
        i += 1
    }
    i
}
fn wrapper(s: &[u8], at: usize) -> R<Tag> {
    if s.get(at) != Some(&b'<') {
        return Err(SYNTAX);
    }
    tag(s, at)
}
fn boundaries(data: &[u8]) -> R<[u32; 3]> {
    // Limit envelope work in the single opening kernel; content is handled in parallel.
    let first = &data[..data.len().min(16384)];
    let mut i = skip_space(first, 0);
    if first[i..].starts_with(b"<!doctype html>") {
        i = skip_space(first, i + 15)
    }
    let mut t = wrapper(first, i)?;
    let document = t.id == HTML && !t.close;
    if document {
        i = skip_space(first, t.after);
        t = wrapper(first, i)?;
    }
    if document && t.id == HEAD && !t.close {
        i = skip_space(first, t.after);
        loop {
            let item = wrapper(first, i)?;
            i = skip_space(first, item.after);
            match (item.id, item.close) {
                (HEAD, true) => break,
                (META, false) => {}
                (TITLE, false) => {
                    let end = i + first[i..].iter().position(|&b| b == b'<').ok_or(SYNTAX)?;
                    core::str::from_utf8(&first[i..end]).map_err(|_| SYNTAX)?;
                    let closing = wrapper(first, end)?;
                    if closing.id != TITLE || !closing.close {
                        return Err(SYNTAX);
                    }
                    i = skip_space(first, closing.after);
                }
                _ => return Err(SYNTAX),
            }
        }
        t = wrapper(first, i)?;
    }
    if t.id != BODY || t.close {
        return Err(SYNTAX);
    }
    let mut tail = data.len();
    let limit = tail.saturating_sub(16384);
    while tail > limit && space(data[tail - 1]) {
        tail -= 1;
    }
    let closing = if document {
        b"</body></html>".as_slice()
    } else {
        b"</body>".as_slice()
    };
    if !data[..tail].ends_with(closing) {
        return Err(SYNTAX);
    }
    let end = tail - closing.len();
    if end < t.after {
        return Err(SYNTAX);
    }
    // HTML5 merges trailing outer whitespace into the preceding body text node.
    // Accept the disjoint suffix when it forms a new node; reject a merge spanning markup.
    if tail < data.len() && data[end - 1] != b'>' {
        return Err(SYNTAX);
    }
    Ok([i as u32, end as u32, tail as u32])
}

fn entity(source: &[u8]) -> R<(char, usize)> {
    let end = source
        .iter()
        .take(16)
        .position(|&b| b == b';')
        .ok_or(SYNTAX)?;
    let e = &source[1..end];
    let c = match e {
        b"amp" => '&',
        b"lt" => '<',
        b"gt" => '>',
        b"quot" => '"',
        b"apos" => '\'',
        b"eacute" => 'é',
        b"nbsp" => '\u{a0}',
        _ => {
            let mut digits = e.strip_prefix(b"#").ok_or(SYNTAX)?;
            let radix = if let Some(hex) = digits
                .strip_prefix(b"x")
                .or_else(|| digits.strip_prefix(b"X"))
            {
                digits = hex;
                16
            } else {
                10
            };
            if digits.is_empty() {
                return Err(SYNTAX);
            }
            let mut value = 0u32;
            for &b in digits {
                let d = number(b).filter(|&v| v < radix).ok_or(SYNTAX)?;
                value = value
                    .checked_mul(radix)
                    .and_then(|v| v.checked_add(d))
                    .ok_or(SYNTAX)?;
            }
            if value == 0 || (0x80..=0x9f).contains(&value) {
                return Err(SYNTAX);
            }
            char::from_u32(value).ok_or(SYNTAX)?
        }
    };
    Ok((c, end + 1))
}
unsafe fn decode(src: &[u8], output: *mut u8) -> R<(u32, bool)> {
    core::str::from_utf8(src).map_err(|_| SYNTAX)?;
    let mut read = 0;
    let mut written = 0;
    let mut visible = false;
    while read < src.len() {
        let b = src[read];
        read += 1;
        match b {
            b'&' => {
                let (c, size) = entity(&src[read - 1..])?;
                read += size - 1;
                let mut buf = [0; 4];
                let bytes = c.encode_utf8(&mut buf).as_bytes();
                if !output.is_null() {
                    unsafe {
                        ptr::copy_nonoverlapping(bytes.as_ptr(), output.add(written), bytes.len())
                    };
                }
                written += bytes.len();
                visible |= !c.is_ascii() || !space(c as u8);
            }
            0 | b'>' => return Err(SYNTAX),
            _ => {
                let byte = if b == b'\r' {
                    if src.get(read) == Some(&b'\n') {
                        read += 1;
                    }
                    b'\n'
                } else {
                    b
                };
                if !output.is_null() {
                    unsafe { output.add(written).write(byte) }
                }
                written += 1;
                visible |= !space(byte);
            }
        }
    }
    Ok((written as u32, visible))
}

#[derive(Clone, Copy, Default)]
struct Measures {
    nodes: u32,
    bytes: u32,
    lines: u32,
    texts: u32,
}
impl Measures {
    fn add(&mut self, r: Self) {
        self.nodes += r.nodes;
        self.bytes += r.bytes;
        self.lines += r.lines;
        self.texts += r.texts;
    }
}
#[derive(Clone, Copy, Default)]
struct Open {
    node: u32,
    tag: u32,
}
#[derive(Clone, Copy)]
struct State {
    m: Measures,
    pop: u32,
    n: usize,
    stack: [Open; DEPTH_LIMIT],
}
impl State {
    fn new() -> Self {
        Self {
            m: Measures::default(),
            pop: 0,
            n: 0,
            stack: [Open::default(); DEPTH_LIMIT],
        }
    }
    fn push(&mut self, o: Open) -> R<()> {
        if self.n == DEPTH_LIMIT {
            return Err(CAPACITY);
        }
        self.stack[self.n] = o;
        self.n += 1;
        Ok(())
    }
    fn pop(&mut self) -> Option<Open> {
        if self.n == 0 {
            self.pop += 1;
            None
        } else {
            self.n -= 1;
            Some(self.stack[self.n])
        }
    }
    unsafe fn save(&self, p: *mut u32) {
        unsafe {
            p.write(self.m.nodes);
            p.add(1).write(self.m.bytes);
            p.add(2).write(self.m.lines);
            p.add(3).write(self.m.texts);
            p.add(4).write(self.pop);
            p.add(5).write(self.n as u32);
            for (i, s) in self.stack[..self.n].iter().enumerate() {
                p.add(8 + i * 2).write(s.node);
                p.add(9 + i * 2).write(s.tag);
            }
        }
    }
    unsafe fn load(p: *const u32) -> Self {
        let mut s = Self::new();
        unsafe {
            s.m = Measures {
                nodes: *p,
                bytes: *p.add(1),
                lines: *p.add(2),
                texts: *p.add(3),
            };
            s.pop = *p.add(4);
            s.n = *p.add(5) as usize;
            for i in 0..s.n {
                s.stack[i] = Open {
                    node: *p.add(8 + i * 2),
                    tag: *p.add(9 + i * 2),
                };
            }
        }
        s
    }
    fn append(&mut self, r: &Self) -> R<()> {
        let removed = self.n.min(r.pop as usize);
        self.n -= removed;
        self.pop += r.pop - removed as u32;
        for e in &r.stack[..r.n] {
            self.push(Open {
                node: self.m.nodes + e.node,
                tag: e.tag,
            })?;
        }
        self.m.add(r.m);
        Ok(())
    }
}
#[derive(Clone, Copy)]
struct Output {
    atlas: *mut u32,
    stride: usize,
    pool: *mut u8,
    lines: *mut u32,
}
impl Output {
    fn count_only() -> Self {
        Self {
            atlas: ptr::null_mut(),
            stride: 0,
            pool: ptr::null_mut(),
            lines: ptr::null_mut(),
        }
    }
    fn enabled(self) -> bool {
        !self.atlas.is_null()
    }
    unsafe fn set(self, field: usize, node: u32, value: u32) {
        unsafe {
            self.atlas
                .add(field * self.stride + node as usize)
                .write(value)
        };
    }
    unsafe fn node(self, s: &State, k: u32, color: u32, len: u32) {
        let n = s.m.nodes;
        unsafe {
            self.set(
                PARENT,
                n,
                if s.n == 0 {
                    NO_PARENT
                } else {
                    s.stack[s.n - 1].node
                },
            );
            self.set(DEPTH, n, s.n as u32);
            self.set(TEXT_START, n, s.m.bytes);
            self.set(TEXT_LEN, n, len);
            self.set(KIND, n, k);
            self.set(BACKGROUND, n, color);
            self.set(TEXT_RANK, n, s.m.texts);
            if k == 1 {
                self.set(END, n, n + 1)
            }
        }
    }
}

unsafe fn tile(data: &[u8], bounds: [usize; 3], tile: usize, s: &mut State, out: Output) -> R<()> {
    let [body, end, tail] = bounds;
    let a = tile * TILE;
    let stop = (a + TILE).min(data.len());
    let mut i = a;
    while i < stop {
        if i < body {
            i = body;
            continue;
        }
        if i >= end && i < tail {
            i = tail;
            continue;
        }
        let limit = if i < end { end } else { data.len() };
        if data[i] == b'<' {
            let t = tag(&data[..limit], i)?;
            if matches!(t.id, HTML | HEAD | META | TITLE)
                || (t.id == BODY && (i != body || t.close))
            {
                return Err(SYNTAX);
            }
            if t.close {
                let open = s.pop();
                if let Some(open) = open {
                    if open.tag != t.id {
                        return Err(SYNTAX);
                    }
                    if out.enabled() {
                        unsafe { out.set(END, open.node, s.m.nodes) }
                    }
                } else if out.enabled() {
                    return Err(SYNTAX);
                }
            } else {
                if out.enabled() {
                    if s.n != 0 && !child_ok(s.stack[s.n - 1].tag, t.id) {
                        return Err(SYNTAX);
                    }
                    if t.id == 8 && s.stack[..s.n].iter().any(|o| o.tag == 8) {
                        return Err(SYNTAX);
                    }
                    unsafe { out.node(s, kind(t.id), t.color, 0) };
                }
                s.push(Open {
                    node: s.m.nodes,
                    tag: t.id,
                })?;
                s.m.nodes += 1;
            }
            i = t.after;
            continue;
        }
        if i == tail || (i > 0 && data[i - 1] == b'>') {
            let max_end = (i + TOKEN_LIMIT + 1).min(limit);
            let stop_text = data[i..max_end]
                .iter()
                .position(|&b| b == b'<')
                .map_or(max_end, |n| i + n);
            if stop_text - i > TOKEN_LIMIT {
                return Err(CAPACITY);
            }
            let target = if out.enabled() {
                unsafe { out.pool.add(s.m.bytes as usize) }
            } else {
                ptr::null_mut()
            };
            let (len, visible) = unsafe { decode(&data[i..stop_text], target) }?;
            if out.enabled() {
                if s.n == 0 {
                    return Err(SYNTAX);
                }
                unsafe { out.node(s, 1, 0, len) };
                if visible {
                    unsafe { out.lines.add(s.m.lines as usize).write(s.m.nodes) };
                }
            }
            s.m.add(Measures {
                nodes: 1,
                bytes: len,
                lines: u32::from(visible),
                texts: 1,
            });
            i = stop_text;
            continue;
        }
        i += 1;
    }
    Ok(())
}
fn ntiles(len: u32) -> usize {
    (len as usize).div_ceil(TILE).max(1)
}
unsafe fn record(s: *mut u32, i: usize) -> *mut u32 {
    unsafe { s.add(HEADER + i * RECORD) }
}
unsafe fn bounds(s: *const u32) -> [usize; 3] {
    unsafe { [*s as usize, *s.add(1) as usize, *s.add(2) as usize] }
}
#[unsafe(no_mangle)]
unsafe extern "ptx-kernel" fn yae_html_parse_init(
    raw: *const u8,
    len: u32,
    s: *mut u32,
    meta: *mut u32,
) {
    unsafe {
        for i in 0..4 {
            meta.add(i).write(0)
        }
    }
    if len == 0 || len > 64 * 1024 * 1024 {
        unsafe { fail(meta, CAPACITY) };
        return;
    }
    match boundaries(unsafe { slice::from_raw_parts(raw, len as usize) }) {
        Ok(b) => unsafe { ptr::copy_nonoverlapping(b.as_ptr(), s, 3) },
        Err(e) => unsafe { fail(meta, e) },
    }
}
#[unsafe(no_mangle)]
unsafe extern "ptx-kernel" fn yae_html_parse_tiles(
    raw: *const u8,
    len: u32,
    s: *mut u32,
    meta: *mut u32,
) {
    let i = crate::intrinsics::thread_index();
    if i >= ntiles(len) || unsafe { failed(meta) } {
        return;
    }
    let mut state = State::new();
    let result = unsafe {
        tile(
            slice::from_raw_parts(raw, len as usize),
            bounds(s),
            i,
            &mut state,
            Output::count_only(),
        )
    };
    match result {
        Ok(()) => unsafe { state.save(record(s, i)) },
        Err(e) => unsafe { fail(meta, e) },
    }
}
unsafe fn compose(
    s: *mut u32,
    start: usize,
    end: usize,
    mut state: State,
    expand: bool,
) -> R<State> {
    for i in start..end {
        let p = unsafe { record(s, i) };
        if expand {
            unsafe { state.save(p.add(PREFIX)) }
        }
        state.append(&unsafe { State::load(p) })?;
    }
    Ok(state)
}
#[unsafe(no_mangle)]
unsafe extern "ptx-kernel" fn yae_html_parse_groups(s: *mut u32, tiles: u32, meta: *mut u32) {
    let g = crate::intrinsics::thread_index();
    let t = tiles as usize;
    if g >= t.div_ceil(GROUP) || unsafe { failed(meta) } {
        return;
    }
    let result = unsafe { compose(s, g * GROUP, ((g + 1) * GROUP).min(t), State::new(), false) };
    match result {
        Ok(state) => unsafe { state.save(record(s, t + g)) },
        Err(e) => unsafe { fail(meta, e) },
    }
}
#[unsafe(no_mangle)]
unsafe extern "ptx-kernel" fn yae_html_parse_prefix(
    s: *mut u32,
    tiles: u32,
    stride: u32,
    pool_cap: u32,
    line_cap: u32,
    meta: *mut u32,
) {
    if unsafe { failed(meta) } {
        return;
    }
    let t = tiles as usize;
    let result = unsafe { compose(s, t, t + t.div_ceil(GROUP), State::new(), true) };
    match result {
        Ok(state) => {
            if state.pop != 0
                || state.n != 1
                || state.stack[0].node != 0
                || state.stack[0].tag != BODY
            {
                unsafe { fail(meta, SYNTAX) };
                return;
            }
            if state.m.nodes >= stride || state.m.bytes > pool_cap || state.m.lines > line_cap {
                unsafe { fail(meta, CAPACITY) };
                return;
            }
            unsafe {
                meta.add(1).write(state.m.nodes);
                meta.add(2).write(state.m.bytes);
                meta.add(3).write(state.m.lines);
                s.add(3).write(state.m.texts);
            }
        }
        Err(e) => unsafe { fail(meta, e) },
    }
}
#[unsafe(no_mangle)]
unsafe extern "ptx-kernel" fn yae_html_parse_expand(s: *mut u32, tiles: u32, meta: *mut u32) {
    let g = crate::intrinsics::thread_index();
    let t = tiles as usize;
    if g >= t.div_ceil(GROUP) || unsafe { failed(meta) } {
        return;
    }
    let state = unsafe { State::load(record(s, t + g).add(PREFIX)) };
    if let Err(e) = unsafe { compose(s, g * GROUP, ((g + 1) * GROUP).min(t), state, true) } {
        unsafe { fail(meta, e) }
    }
}
#[unsafe(no_mangle)]
unsafe extern "ptx-kernel" fn yae_html_parse_emit(
    raw: *const u8,
    len: u32,
    s: *mut u32,
    atlas: *mut u32,
    stride: u32,
    pool: *mut u8,
    lines: *mut u32,
    meta: *mut u32,
) {
    let i = crate::intrinsics::thread_index();
    if i >= ntiles(len) || unsafe { failed(meta) } {
        return;
    }
    let out = Output {
        atlas,
        stride: stride as usize,
        pool,
        lines,
    };
    if i == 0 {
        unsafe {
            let n = *meta.add(1);
            out.set(END, 0, n);
            for plane in 0..8 {
                out.set(plane, n, 0)
            }
            out.set(TEXT_START, n, *meta.add(2));
            out.set(TEXT_RANK, n, *s.add(3));
        }
    }
    let mut state = unsafe { State::load(record(s, i).add(PREFIX)) };
    if let Err(e) = unsafe {
        tile(
            slice::from_raw_parts(raw, len as usize),
            bounds(s),
            i,
            &mut state,
            out,
        )
    } {
        unsafe { fail(meta, e) }
    }
}
