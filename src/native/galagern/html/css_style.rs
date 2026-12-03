//! A bounded author stylesheet cascade. Selectors are matched by scraper;
//! relational pseudo-classes and dynamic states are outside this renderer.
use super::super::css_font::{Family, FamilyList};
use super::ExternalStyles;
use cssparser::{Delimiter, ParseError, Parser, Token, parse_important};
use scraper::{ElementRef, Html, Selector};
use std::borrow::Cow;
use taffy::{prelude::*, style::Overflow};

#[derive(Clone, Copy, PartialEq)]
pub(super) enum Align {
    Start,
    Center,
    End,
}
#[derive(Clone, Copy, PartialEq)]
pub(super) struct Font {
    pub size: f32,
    pub rise: f32,
    pub tracking: f32,
    pub leading: f32,
    pub line_px: bool,
    pub color: u32,
    pub families: FamilyList,
    pub bold: bool,
    pub italic: bool,
    pub align: Align,
    pub pre: bool,
    pub nowrap: bool,
    pub anywhere: bool,
}
impl Default for Font {
    fn default() -> Self {
        Self {
            size: 16.,
            rise: 0.,
            tracking: 0.,
            leading: 1.25,
            line_px: false,
            color: 0xff202020,
            families: FamilyList::default(),
            bold: false,
            italic: false,
            align: Align::Start,
            pre: false,
            nowrap: false,
            anywhere: false,
        }
    }
}
impl Font {
    pub fn line(self) -> f32 {
        if self.line_px {
            self.leading
        } else {
            self.leading * self.size
        }
    }
}
#[derive(Clone)]
pub(super) struct Styled {
    pub layout: Style,
    pub font: Font,
    pub inline: bool,
    pub background: u32,
    pub gradient: Option<u32>,
    pub border: Option<u32>,
    solid_border: bool,
    pub radius: u32,
    pub clip_x: bool,
    pub clip_y: bool,
}
impl Styled {
    fn element(tag: &str, font: Font) -> Self {
        let inline = matches!(
            tag,
            "span"
                | "a"
                | "strong"
                | "b"
                | "em"
                | "i"
                | "small"
                | "code"
                | "label"
                | "br"
                | "sub"
                | "sup"
        );
        let mut s = Self {
            layout: Style {
                display: Display::Block,
                box_sizing: BoxSizing::ContentBox,
                border: Rect {
                    left: length(3.),
                    right: length(3.),
                    top: length(3.),
                    bottom: length(3.),
                },
                ..Style::default()
            },
            font,
            inline,
            background: 0,
            gradient: None,
            border: None,
            solid_border: false,
            radius: 0,
            clip_x: false,
            clip_y: false,
        };
        match tag {
            "body" => {
                s.layout.margin = Rect {
                    left: length(8.),
                    right: length(8.),
                    top: length(8.),
                    bottom: length(8.),
                }
            }
            "strong" | "b" => s.font.bold = true,
            "em" | "i" => s.font.italic = true,
            "code" => s.font.families = FamilyList::single(Family::Consolas),
            "small" => s.font.size *= 0.83,
            "sub" | "sup" => {
                s.font.rise += s.font.size * if tag == "sub" { -0.21 } else { 0.36 };
                s.font.size *= 0.73;
            }
            "pre" => {
                s.font.families = FamilyList::single(Family::Consolas);
                s.font.pre = true;
                s.font.nowrap = true;
            }
            "h1" | "h2" | "h3" | "h4" | "h5" | "h6" => {
                let factor = match tag {
                    "h1" => 2.,
                    "h2" => 1.5,
                    "h3" => 1.17,
                    "h4" => 1.,
                    "h5" => 0.83,
                    _ => 0.67,
                };
                s.font.size *= factor;
                s.font.bold = true;
                s.layout.margin.top = length(s.font.size * 0.67);
                s.layout.margin.bottom = s.layout.margin.top;
            }
            "p" => {
                s.layout.margin.top = length(font.size);
                s.layout.margin.bottom = length(font.size);
            }
            _ => {}
        }
        s
    }
}
type Decl = (String, String, bool);
struct Rule {
    selectors: Vec<(Selector, u32)>,
    decls: Vec<Decl>,
}
pub(super) struct Sheets {
    rules: Vec<Rule>,
    selector_count: usize,
    applied: std::cell::Cell<usize>,
}
type Parsed<T> = Result<T, ParseError<()>>;
fn raw<'i>(p: &mut Parser<'i>) -> Parsed<&'i str> {
    let pos = p.position();
    while p.next_including_whitespace_and_comments().is_ok() {}
    Ok(p.slice_from(pos).trim())
}
fn declarations(p: &mut Parser<'_>) -> Result<Vec<Decl>, String> {
    let mut list = Vec::new();
    let mut count = 0;
    while !p.is_exhausted() {
        let result = p.parse_until_before(Delimiter::Semicolon, |v| -> Parsed<Decl> {
            let name = v.expect_ident_cloned()?.to_ascii_lowercase();
            v.expect_colon()?;
            let value = v
                .parse_until_before(Delimiter::Bang, raw)?
                .to_ascii_lowercase();
            let important = v.try_parse(parse_important).is_ok();
            v.expect_exhausted()?;
            Ok((name, value, important))
        });
        if let Ok(d) = result {
            list.push(d)
        }
        let _ = p.try_parse(|p| p.expect_semicolon());
        count += 1;
        if count > 256 {
            return Err("CSS declaration block exceeds 256 declarations".into());
        }
    }
    Ok(list)
}
fn specificity(input: &str) -> Option<u32> {
    if input.len() > 256 {
        return None;
    }
    let mut p = Parser::new(input);
    let mut score = 0;
    let mut class_next = false;
    let mut pseudo_next = false;
    let mut tokens = 0;
    while let Ok(t) = p.next() {
        tokens += 1;
        if tokens > 32 {
            return None;
        }
        match t {
            Token::IDHash(_) => score += 1 << 16,
            Token::Delim('.') => class_next = true,
            Token::Colon => pseudo_next = true,
            Token::Ident(name) if pseudo_next => {
                if !matches!(
                    &**name,
                    "root" | "first-child" | "last-child" | "only-child" | "empty"
                ) {
                    return None;
                }
                pseudo_next = false;
                score += 1 << 8;
            }
            Token::Ident(_) if class_next => {
                score += 1 << 8;
                class_next = false;
            }
            Token::Ident(_) => score += 1,
            Token::SquareBracketBlock => score += 1 << 8,
            Token::Delim('*' | '>') => {}
            _ => return None,
        }
    }
    Some(score)
}
impl Sheets {
    pub fn from(
        doc: &Html,
        node_count: usize,
        external: Option<&ExternalStyles<'_>>,
    ) -> Result<Self, String> {
        let mut rules = Vec::new();
        let mut selector_count = 0;
        let mut css_bytes = 0;
        let (byte_limit, selector_limit, workload_limit) = if external.is_some() {
            (768 * 1024, 4096, 24_000_000)
        } else {
            (256 * 1024, 512, 6_000_000)
        };
        for elem in doc.select(&Selector::parse("style, link[rel][href]").unwrap()) {
            if elem
                .attr("type")
                .is_some_and(|t| !t.is_empty() && !t.eq_ignore_ascii_case("text/css"))
            {
                continue;
            }
            if elem.attr("media").is_some_and(|m| {
                !m.split(',').any(|query| {
                    matches!(
                        query.trim().to_ascii_lowercase().as_str(),
                        "" | "all" | "screen"
                    )
                })
            }) {
                continue;
            }
            let text = if elem.value().name() == "style" {
                Cow::Owned(elem.text().collect::<String>())
            } else {
                let rel = elem.attr("rel").unwrap();
                if elem.attr("disabled").is_some()
                    || !rel
                        .split_ascii_whitespace()
                        .any(|r| r.eq_ignore_ascii_case("stylesheet"))
                    || rel
                        .split_ascii_whitespace()
                        .any(|r| r.eq_ignore_ascii_case("alternate"))
                {
                    continue;
                }
                let Some(css) = external.and_then(|styles| styles.get(elem.attr("href").unwrap()))
                else {
                    continue;
                };
                Cow::Borrowed(*css)
            };
            css_bytes += text.len();
            if css_bytes > byte_limit {
                return Err("CSS stylesheets exceed the byte limit".into());
            }
            let mut parser = Parser::new(&text);
            while !parser.is_exhausted() {
                let pre = parser
                    .parse_until_before(Delimiter::CurlyBracketBlock | Delimiter::Semicolon, raw)
                    .map_err(|_| "invalid stylesheet")?;
                let Ok(t) = parser.next() else { break };
                if !matches!(t, Token::CurlyBracketBlock) {
                    continue;
                }
                if pre.starts_with('@') {
                    let _ = parser.parse_nested_block(raw);
                    continue;
                }
                let mut sel_parser = Parser::new(pre);
                let selectors = sel_parser.parse_comma_separated(|p| -> Parsed<(Selector, u32)> {
                    let sel = raw(p)?;
                    let specificity = specificity(sel).ok_or_else(ParseError::unexpected_token)?;
                    Ok((
                        Selector::parse(sel).map_err(|_| ParseError::unexpected_token())?,
                        specificity,
                    ))
                });
                let Ok(selectors) = selectors else {
                    let _ = parser.parse_nested_block(raw);
                    continue;
                };
                let decls = match parser
                    .parse_nested_block(|p| declarations(p).map_err(ParseError::<String>::custom))
                {
                    Ok(decls) => decls,
                    Err(_) if external.is_some() => continue,
                    Err(e) => return Err(format!("CSS declaration limit: {e:?}")),
                };
                selector_count += selectors.len();
                if selector_count > selector_limit
                    || node_count.saturating_mul(selector_count) > workload_limit
                {
                    return Err("CSS selector workload exceeds its limit".into());
                }
                rules.push(Rule { selectors, decls });
            }
        }
        Ok(Self {
            rules,
            selector_count,
            applied: std::cell::Cell::new(0),
        })
    }
    pub fn style(&self, e: ElementRef<'_>, inherit: Font) -> Result<Styled, String> {
        let mut s = Styled::element(e.value().name(), inherit);
        let mut cascade = Vec::with_capacity(self.selector_count.min(32));
        for (order, rule) in self.rules.iter().enumerate() {
            if let Some(spec) = rule
                .selectors
                .iter()
                .filter(|(sel, _)| sel.matches(&e))
                .map(|(_, sp)| *sp)
                .max()
            {
                cascade.push((spec, order, &rule.decls))
            }
        }
        cascade.sort_unstable_by_key(|r| (r.0, r.1));
        let inline = if let Some(source) = e.attr("style") {
            if source.len() > 16384 {
                return Err("inline CSS exceeds 16 KiB".into());
            }
            declarations(&mut Parser::new(source))?
        } else {
            Vec::new()
        };
        cascade.push((u32::MAX, usize::MAX, &inline));
        let applied = self.applied.get() + cascade.iter().map(|(_, _, d)| d.len()).sum::<usize>();
        if applied > 3_000_000 {
            return Err("CSS cascade exceeds 3 million declarations".into());
        }
        self.applied.set(applied);
        for priority in [false, true] {
            for (_, _, list) in &cascade {
                for (prop, value, important) in *list {
                    if *important == priority {
                        apply(&mut s, prop, value, inherit);
                    }
                }
            }
        }
        if !s.solid_border {
            s.layout.border = Rect {
                left: zero(),
                right: zero(),
                top: zero(),
                bottom: zero(),
            };
        }
        Ok(s)
    }
}
fn number(s: &str) -> Option<f32> {
    s.trim()
        .parse::<f32>()
        .ok()
        .filter(|v| v.is_finite() && v.abs() <= 262144.)
}
fn px(s: &str) -> Option<f32> {
    if s.trim() == "0" {
        Some(0.)
    } else {
        number(s.trim().strip_suffix("px")?)
    }
}
fn dim(s: &str) -> Option<Dimension> {
    if s == "auto" {
        Some(auto())
    } else if let Some(v) = s.strip_suffix('%') {
        Some(percent(number(v)? / 100.))
    } else {
        Some(length(px(s)?))
    }
}
fn lp(s: &str) -> Option<LengthPercentage> {
    if let Some(v) = s.strip_suffix('%') {
        Some(percent(number(v)? / 100.))
    } else {
        Some(length(px(s)?))
    }
}
fn lpa(s: &str) -> Option<LengthPercentageAuto> {
    if s == "auto" {
        Some(auto())
    } else if let Some(v) = s.strip_suffix('%') {
        Some(percent(number(v)? / 100.))
    } else {
        Some(length(px(s)?))
    }
}
fn sides<T: Copy>(s: &str, parse: fn(&str) -> Option<T>) -> Option<Rect<T>> {
    let mut v = s.split_ascii_whitespace();
    let a = parse(v.next()?)?;
    let b = v.next().map(parse).unwrap_or(Some(a))?;
    let c = v.next().map(parse).unwrap_or(Some(a))?;
    let d = v.next().map(parse).unwrap_or(Some(b))?;
    if v.next().is_some() {
        None
    } else {
        Some(Rect {
            top: a,
            right: b,
            bottom: c,
            left: d,
        })
    }
}
pub(super) fn color(s: &str) -> Option<u32> {
    let s = s.trim();
    let mut rgba = [0, 0, 0, 255];
    if let Some(hex) = s.strip_prefix('#') {
        if !hex.is_ascii() {
            return None;
        }
        match hex.len() {
            3 | 4 => {
                for (i, b) in hex.bytes().enumerate() {
                    rgba[i] = (b as char).to_digit(16)? as u8 * 17
                }
            }
            6 | 8 => {
                for i in 0..hex.len() / 2 {
                    rgba[i] = u8::from_str_radix(&hex[2 * i..2 * i + 2], 16).ok()?
                }
            }
            _ => return None,
        }
    } else if let Some(tuple) = s
        .strip_prefix("rgb(")
        .or_else(|| s.strip_prefix("rgba("))
        .and_then(|v| v.strip_suffix(')'))
    {
        let parts: Vec<_> = tuple
            .split(|c: char| c == ',' || c == '/' || c.is_ascii_whitespace())
            .filter(|s| !s.is_empty())
            .collect();
        if !(3..=4).contains(&parts.len()) {
            return None;
        }
        for (i, p) in parts.iter().enumerate() {
            let v = if let Some(n) = p.strip_suffix('%') {
                number(n)? * 2.55
            } else if i == 3 {
                number(p)? * 255.
            } else {
                number(p)?
            };
            rgba[i] = v.round().clamp(0., 255.) as u8;
        }
    } else {
        return Some(match s {
            "transparent" => 0,
            "black" => 0xff000000,
            "white" => 0xffffffff,
            "red" => 0xff0000ff,
            "green" => 0xff008000,
            "blue" => 0xffff0000,
            "yellow" => 0xff00ffff,
            "gray" | "grey" => 0xff808080,
            "orange" => 0xff00a5ff,
            "navy" => 0xff800000,
            "purple" => 0xff800080,
            "teal" => 0xff808000,
            _ => return None,
        });
    }
    Some(u32::from_le_bytes(rgba))
}
fn align_items(v: &str) -> Option<AlignItems> {
    Some(match v {
        "start" => AlignItems::Start,
        "end" => AlignItems::End,
        "flex-start" => AlignItems::FlexStart,
        "flex-end" => AlignItems::FlexEnd,
        "center" => AlignItems::Center,
        "stretch" => AlignItems::Stretch,
        "baseline" => AlignItems::Baseline,
        _ => return None,
    })
}
fn align_content(v: &str) -> Option<AlignContent> {
    Some(match v {
        "start" => AlignContent::Start,
        "end" => AlignContent::End,
        "flex-start" => AlignContent::FlexStart,
        "flex-end" => AlignContent::FlexEnd,
        "center" => AlignContent::Center,
        "stretch" => AlignContent::Stretch,
        "space-around" => AlignContent::SpaceAround,
        "space-evenly" => AlignContent::SpaceEvenly,
        "space-between" => AlignContent::SpaceBetween,
        _ => return None,
    })
}
// Split at top-level spaces or commas, preserving rgb()/minmax() arguments.
fn parts(s: &str, comma: bool) -> Vec<&str> {
    let mut out = Vec::new();
    let mut depth = 0u32;
    let mut start = 0;
    for (i, c) in s.char_indices() {
        match c {
            '(' => depth += 1,
            ')' => depth = depth.saturating_sub(1),
            _ => {}
        }
        if depth == 0
            && (if comma {
                c == ','
            } else {
                c.is_ascii_whitespace()
            })
        {
            let item = s[start..i].trim();
            if !item.is_empty() {
                out.push(item)
            }
            start = i + c.len_utf8();
        }
    }
    let item = s[start..].trim();
    if !item.is_empty() {
        out.push(item)
    }
    out
}
fn track(s: &str) -> Option<TrackSizingFunction> {
    if s == "auto" {
        return Some(auto());
    }
    if let Some(v) = s.strip_suffix("fr") {
        return Some(fr(number(v)?.max(0.)));
    }
    if let Some(v) = s.strip_suffix('%') {
        return Some(percent(number(v)? / 100.));
    }
    if let Some(pair) = s.strip_prefix("minmax(").and_then(|s| s.strip_suffix(')')) {
        let (a, b) = pair.split_once(',')?;
        let min = if a.trim() == "auto" {
            auto()
        } else {
            length(px(a)?.max(0.))
        };
        let max = if let Some(v) = b.trim().strip_suffix("fr") {
            fr(number(v)?.max(0.))
        } else {
            length(px(b)?.max(0.))
        };
        return Some(minmax(min, max));
    }
    Some(length(px(s)?.max(0.)))
}
fn tracks(s: &str) -> Option<Vec<GridTemplateComponent<String>>> {
    let mut out = Vec::new();
    for item in parts(s, false) {
        if let Some(rep) = item
            .strip_prefix("repeat(")
            .and_then(|v| v.strip_suffix(')'))
        {
            let (n, values) = rep.split_once(',')?;
            let n = n.trim().parse::<usize>().ok()?;
            if !(1..=64).contains(&n) {
                return None;
            }
            let fixed = parts(values, false)
                .into_iter()
                .map(track)
                .collect::<Option<Vec<_>>>()?;
            if fixed.is_empty() || n * fixed.len() + out.len() > 64 {
                return None;
            }
            for _ in 0..n {
                out.extend(fixed.iter().map(|t| (*t).into()));
            }
        } else {
            out.push(track(item)?.into())
        }
        if out.len() > 64 {
            return None;
        }
    }
    Some(out)
}
fn placement(v: &str) -> Option<GridPlacement<String>> {
    if v == "auto" {
        Some(auto())
    } else if let Some(n) = v.strip_prefix("span ") {
        let n = n.trim().parse::<u16>().ok()?;
        if !(1..=64).contains(&n) {
            return None;
        }
        Some(span(n))
    } else {
        let n = v.trim().parse::<i16>().ok()?;
        if n == 0 || n.unsigned_abs() > 64 {
            return None;
        }
        Some(line(n))
    }
}
fn families(value: &str) -> Option<FamilyList> {
    let names = Parser::new(value)
        .parse_comma_separated(|item| -> Parsed<Option<Family>> {
            let name = if let Ok(quoted) = item.try_parse(|p| p.expect_string_cloned()) {
                quoted.to_string()
            } else {
                let mut words = item.expect_ident_cloned()?.to_string();
                while !item.is_exhausted() {
                    words.push(' ');
                    words.push_str(&item.expect_ident_cloned()?);
                }
                match words.as_str() {
                    "system-ui" | "sans-serif" => return Ok(Some(Family::Segoe)),
                    "serif" => return Ok(Some(Family::Georgia)),
                    "monospace" => return Ok(Some(Family::Consolas)),
                    _ => words,
                }
            };
            Ok(Family::named(&name))
        })
        .ok()?;
    let mut list = FamilyList::empty();
    for family in names.into_iter().flatten() {
        list.push(family);
    }
    Some(list)
}

fn apply(s: &mut Styled, key: &str, v: &str, parent: Font) -> Option<()> {
    let l = &mut s.layout;
    match key {
        "display" => {
            let (display, inline) = match v {
                "block" => (Display::Block, false),
                "inline" => (Display::Block, true),
                "inline-block" => (Display::Block, false),
                "flex" | "inline-flex" => (Display::Flex, false),
                "grid" | "inline-grid" => (Display::Grid, false),
                "none" => (Display::None, false),
                _ => return None,
            };
            l.display = display;
            s.inline = inline;
        }
        "box-sizing" => {
            l.box_sizing = match v {
                "content-box" => BoxSizing::ContentBox,
                "border-box" => BoxSizing::BorderBox,
                _ => return None,
            }
        }
        "width" => l.size.width = dim(v)?,
        "height" => l.size.height = dim(v)?,
        "min-width" => l.min_size.width = dim(v)?,
        "min-height" => l.min_size.height = dim(v)?,
        "max-width" => l.max_size.width = dim(v)?,
        "max-height" => l.max_size.height = dim(v)?,
        "padding" => l.padding = sides(v, lp)?,
        "padding-top" => l.padding.top = lp(v)?,
        "padding-right" => l.padding.right = lp(v)?,
        "padding-bottom" => l.padding.bottom = lp(v)?,
        "padding-left" => l.padding.left = lp(v)?,
        "margin" => l.margin = sides(v, lpa)?,
        "margin-top" => l.margin.top = lpa(v)?,
        "margin-right" => l.margin.right = lpa(v)?,
        "margin-bottom" => l.margin.bottom = lpa(v)?,
        "margin-left" => l.margin.left = lpa(v)?,
        "row-gap" => l.gap.height = lp(v)?,
        "column-gap" => l.gap.width = lp(v)?,
        "gap" => {
            let vals = parts(v, false);
            if !(1..=2).contains(&vals.len()) {
                return None;
            }
            let h = lp(vals[0])?;
            let w = lp(vals.last()?)?;
            l.gap = Size {
                width: w,
                height: h,
            };
        }
        "flex-direction" => {
            l.flex_direction = match v {
                "row" => FlexDirection::Row,
                "column" => FlexDirection::Column,
                "row-reverse" => FlexDirection::RowReverse,
                "column-reverse" => FlexDirection::ColumnReverse,
                _ => return None,
            }
        }
        "flex-wrap" => {
            l.flex_wrap = match v {
                "wrap" => FlexWrap::Wrap,
                "nowrap" => FlexWrap::NoWrap,
                "wrap-reverse" => FlexWrap::WrapReverse,
                _ => return None,
            }
        }
        "flex-grow" => l.flex_grow = number(v)?.max(0.),
        "flex-shrink" => l.flex_shrink = number(v)?.max(0.),
        "flex-basis" => l.flex_basis = dim(v)?,
        "flex" => {
            let vals = parts(v, false);
            let (g, sh, b) = match vals.as_slice() {
                ["none"] => (0., 0., auto()),
                ["auto"] => (1., 1., auto()),
                [g] => (number(g)?, 1., percent(0.)),
                [g, sh, b] => (number(g)?, number(sh)?, dim(b)?),
                [g, sh] if number(sh).is_some() => (number(g)?, number(sh)?, percent(0.)),
                [g, b] => (number(g)?, 1., dim(b)?),
                _ => return None,
            };
            l.flex_grow = g.max(0.);
            l.flex_shrink = sh.max(0.);
            l.flex_basis = b;
        }
        "align-items" => l.align_items = Some(align_items(v)?),
        "align-self" => l.align_self = align_items(v),
        "justify-items" => l.justify_items = Some(align_items(v)?),
        "justify-self" => l.justify_self = align_items(v),
        "align-content" => l.align_content = Some(align_content(v)?),
        "justify-content" => l.justify_content = Some(align_content(v)?),
        "grid-template-columns" => l.grid_template_columns = tracks(v)?,
        "grid-template-rows" => l.grid_template_rows = tracks(v)?,
        "grid-column" | "grid-row" => {
            let (a, b) = v.split_once('/').unwrap_or((v, "auto"));
            let placement = Line {
                start: placement(a.trim())?,
                end: placement(b.trim())?,
            };
            if key == "grid-column" {
                l.grid_column = placement
            } else {
                l.grid_row = placement
            }
        }
        "grid-auto-rows" => l.grid_auto_rows = vec![track(v)?],
        "grid-auto-columns" => l.grid_auto_columns = vec![track(v)?],
        "position" => {
            l.position = match v {
                "static" | "relative" => Position::Relative,
                "absolute" => Position::Absolute,
                _ => return None,
            }
        }
        "inset" => l.inset = sides(v, lpa)?,
        "top" => l.inset.top = lpa(v)?,
        "right" => l.inset.right = lpa(v)?,
        "bottom" => l.inset.bottom = lpa(v)?,
        "left" => l.inset.left = lpa(v)?,
        "overflow" | "overflow-x" | "overflow-y" => {
            let ov = match v {
                "visible" => Overflow::Visible,
                "hidden" | "auto" | "scroll" => Overflow::Hidden,
                "clip" => Overflow::Clip,
                _ => return None,
            };
            if key != "overflow-y" {
                s.clip_x = ov != Overflow::Visible;
                l.overflow.x = ov
            }
            if key != "overflow-x" {
                s.clip_y = ov != Overflow::Visible;
                l.overflow.y = ov
            }
        }
        "background" | "background-color" | "background-image" => {
            if let Some(value) = color(v) {
                s.background = value;
                if key == "background" {
                    s.gradient = None;
                }
            } else if let Some(g) = v
                .strip_prefix("linear-gradient(")
                .and_then(|v| v.strip_suffix(')'))
            {
                let p = parts(g, true);
                let (a, b) = match p.as_slice() {
                    [a, b] => (*a, *b),
                    ["to bottom" | "180deg", a, b] => (*a, *b),
                    _ => return None,
                };
                let colors = (color(a)?, color(b)?);
                s.background = colors.0;
                s.gradient = Some(colors.1);
            } else if v == "none" && key != "background-color" {
                s.gradient = None;
                if key == "background" {
                    s.background = 0
                }
            } else {
                return None;
            }
        }
        "border" => {
            if v == "none" || v == "0" {
                s.solid_border = false;
                l.border = sides(if v == "none" { "3px" } else { "0" }, lp)?;
                s.border = None;
            } else {
                let vals = parts(v, false);
                if !vals.contains(&"solid") {
                    return None;
                }
                s.solid_border = true;
                let width = vals.iter().find_map(|v| px(v)).unwrap_or(3.).max(0.);
                s.border = vals.iter().find_map(|v| color(v));
                l.border = Rect {
                    top: length(width),
                    right: length(width),
                    bottom: length(width),
                    left: length(width),
                };
            }
        }
        "border-width" => l.border = sides(v, lp)?,
        "border-style" => {
            s.solid_border = match v {
                "solid" => true,
                "none" | "hidden" => false,
                _ => return None,
            }
        }
        "border-top-width" => l.border.top = lp(v)?,
        "border-right-width" => l.border.right = lp(v)?,
        "border-bottom-width" => l.border.bottom = lp(v)?,
        "border-left-width" => l.border.left = lp(v)?,
        "border-color" => s.border = Some(color(v)?),
        "border-radius" => s.radius = px(v)?.max(0.).round() as u32,
        "letter-spacing" => {
            s.font.tracking = if v == "normal" {
                0.
            } else {
                px(v)?.clamp(-128., 256.)
            }
        }
        "font-size" => {
            let p = if let Some(n) = v.strip_suffix("em") {
                parent.size * number(n)?
            } else if let Some(n) = v.strip_suffix('%') {
                parent.size * number(n)? / 100.
            } else {
                px(v)?
            };
            s.font.size = p.clamp(1., 256.);
        }
        "line-height" => {
            if v == "normal" {
                s.font.leading = 1.25;
                s.font.line_px = false;
            } else if let Some(p) = px(v) {
                s.font.leading = p.clamp(1., 1024.);
                s.font.line_px = true;
            } else {
                s.font.leading = number(v)?.clamp(0.25, 8.);
                s.font.line_px = false;
            }
        }
        "font-family" => {
            s.font.families = match v {
                "inherit" => parent.families,
                "initial" => FamilyList::default(),
                _ => families(v)?,
            };
        }
        "font-style" => {
            s.font.italic = match v {
                "inherit" => parent.italic,
                "normal" => false,
                "italic" | "oblique" => true,
                _ => return None,
            };
        }
        "font-weight" => {
            s.font.bold = match v {
                "inherit" => parent.bold,
                "normal" => false,
                "bold" | "bolder" => true,
                _ => number(v)? >= 600.,
            }
        }
        "color" => s.font.color = color(v)?,
        "text-align" => {
            s.font.align = match v {
                "left" | "start" => Align::Start,
                "center" => Align::Center,
                "right" | "end" => Align::End,
                _ => return None,
            }
        }
        "white-space" => {
            let (pre, nowrap) = match v {
                "normal" => (false, false),
                "nowrap" => (false, true),
                "pre" => (true, true),
                "pre-wrap" => (true, false),
                _ => return None,
            };
            s.font.pre = pre;
            s.font.nowrap = nowrap;
        }
        "overflow-wrap" | "word-break" => {
            s.font.anywhere = matches!(v, "anywhere" | "break-word" | "break-all")
        }
        _ => return None,
    }
    Some(())
}
