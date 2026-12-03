//! Layout is computed in the isolated worker. The output contains drawing
//! coordinates and colors only; URLs, scripts and external fonts are never opened.
#[path = "css_style.rs"]
mod style;
use self::style::{Align, Font, Sheets, Styled};
use super::css::{Bindings, HitBox, ImageCell, LayerPaint, LinkBox, Paint, Scene};
use super::css_font::{Glyph as GlyphMask, Metrics};
use scraper::{ElementRef, Html, Node};
use std::collections::HashMap;
use taffy::prelude::*;

const MAX_NODES: usize = 20_000;
const MAX_COMMANDS: usize = 100_000;
const MAX_HEIGHT: i32 = 262_144;
fn error(e: taffy::TaffyError) -> String {
    format!("CSS layout: {e:?}")
}

#[derive(Clone, Copy)]
struct Glyph {
    ch: char,
    font: Font,
    bg: u32,
    mask: GlyphMask,
    ascent: u16,
    descent: u16,
    link: Option<usize>,
}
impl Glyph {
    fn combining(self) -> bool {
        self.ch == '\u{0301}'
    }

    fn advance(self) -> f32 {
        if self.combining() {
            0.
        } else {
            (f32::from(self.mask.advance) * self.mask.scale(self.font.size) + self.font.tracking)
                .max(0.1)
        }
    }

    fn line_bounds(self) -> (f32, f32) {
        let scale = self.mask.scale(self.font.size);
        let ascent = f32::from(self.ascent) * scale;
        let descent = f32::from(self.descent) * scale;
        let half_leading = (self.font.line() - ascent - descent) * 0.5;
        (
            ascent + half_leading + self.font.rise,
            descent + half_leading - self.font.rise,
        )
    }
}
#[derive(Default)]
struct Text {
    glyphs: Vec<Glyph>,
}
struct TextLine {
    start: usize,
    end: usize,
    width: f32,
    height: f32,
    baseline: f32,
}
impl Text {
    fn append(
        &mut self,
        ch: char,
        font: Font,
        bg: u32,
        fonts: &Metrics,
        budget: &mut usize,
        link: Option<usize>,
    ) -> Result<(), String> {
        if *budget >= MAX_COMMANDS {
            return Err("CSS text exceeds 100000 glyph cells".into());
        }
        let (mask, ascent, descent) = fonts.glyph(font.families, font.bold, font.italic, ch);
        self.glyphs.push(Glyph {
            ch,
            font,
            bg,
            mask,
            ascent,
            descent,
            link,
        });
        *budget += 1;
        Ok(())
    }
    fn add(
        &mut self,
        source: &str,
        font: Font,
        bg: u32,
        fonts: &Metrics,
        budget: &mut usize,
        link: Option<usize>,
    ) -> Result<(), String> {
        for mut c in source.chars() {
            if matches!(c, ' ' | '\t' | '\n' | '\r' | '\u{c}') && !font.pre {
                c = ' ';
                if self
                    .glyphs
                    .last()
                    .is_none_or(|g| matches!(g.ch, ' ' | '\n'))
                {
                    continue;
                }
            } else if c == '\t' && font.pre {
                for _ in 0..4 {
                    self.append(' ', font, bg, fonts, budget, link)?
                }
                continue;
            }
            self.append(c, font, bg, fonts, budget, link)?;
        }
        Ok(())
    }
    // Both Taffy measurement and glyph placement consume the same line breaks.
    fn wrap(&self, limit: f32, mut line: impl FnMut(TextLine)) -> Size<f32> {
        let mut i = 0;
        let mut size = Size::<f32>::ZERO;
        let chars = &self.glyphs;
        while i < chars.len() {
            let start = i;
            let (mut width, mut trailing, mut last_break) = (0f32, 0f32, None);
            while i < chars.len() {
                let g = chars[i];
                if g.ch == '\n' {
                    break;
                }
                let next = width + g.advance();
                if next > limit && !g.font.nowrap && !g.combining() && i > start {
                    if g.ch == ' ' && !g.font.pre {
                        break;
                    }
                    if let Some((after, w)) = last_break {
                        i = after;
                        trailing = w;
                        break;
                    }
                    if g.font.anywhere {
                        break;
                    }
                }
                width = next;
                i += 1;
                if g.ch == ' ' && !g.font.pre {
                    last_break = Some((i, trailing))
                } else {
                    trailing = width
                }
            }
            let mut end = i;
            while end > start && chars[end - 1].ch == ' ' && !chars[end - 1].font.pre {
                end -= 1;
            }
            let (ascent, descent) = chars[start..end]
                .iter()
                .map(|g| g.line_bounds())
                .fold(chars[start].line_bounds(), |a, b| {
                    (a.0.max(b.0), a.1.max(b.1))
                });
            let height = ascent + descent;
            line(TextLine {
                start,
                end,
                width: trailing,
                height,
                baseline: ascent,
            });
            size.width = size.width.max(trailing);
            size.height += height;
            if i < chars.len() && chars[i].ch == '\n' {
                i += 1;
            }
            while i < chars.len() && chars[i].ch == ' ' && !chars[i].font.pre {
                i += 1;
            }
        }
        size
    }
}
#[derive(Clone, Copy, Default)]
struct Decoration {
    fill: u32,
    gradient: Option<u32>,
    border: u32,
    radius: u32,
    clip_x: bool,
    clip_y: bool,
}
struct Content {
    deco: Decoration,
    text: Option<Text>,
    element: bool,
    name: Option<String>,
    image: Option<ImageCell>,
}
struct Builder<'a> {
    interactive: bool,
    sheet: &'a Sheets,
    fonts: &'a Metrics,
    tree: TaffyTree<Content>,
    glyphs: usize,
    canvas: Option<(u32, Option<u32>)>,
    capped_wrap: Vec<NodeId>,
    images: Option<&'a HashMap<String, ImageCell>>,
    hrefs: Vec<String>,
}
impl Builder<'_> {
    fn flush(&mut self, flow: &mut Text, children: &mut Vec<NodeId>) -> Result<(), String> {
        while flow
            .glyphs
            .last()
            .is_some_and(|g| g.ch == ' ' && !g.font.pre)
        {
            flow.glyphs.pop();
        }
        if flow.glyphs.is_empty() {
            return Ok(());
        }
        let content = Content {
            deco: Decoration::default(),
            text: Some(std::mem::take(flow)),
            element: false,
            name: None,
            image: None,
        };
        children.push(
            self.tree
                .new_leaf_with_context(
                    Style {
                        display: Display::Block,
                        ..Default::default()
                    },
                    content,
                )
                .map_err(error)?,
        );
        Ok(())
    }
    fn gather(
        &mut self,
        el: ElementRef<'_>,
        css: &Styled,
        inline_bg: u32,
        flow: &mut Text,
        children: &mut Vec<NodeId>,
        parent_link: Option<usize>,
    ) -> Result<(), String> {
        let link = if self.images.is_some() && el.value().name() == "a" {
            el.attr("href")
                .filter(|href| !href.is_empty() && href.len() <= 2048)
                .map(|href| {
                    self.hrefs.push(href.to_owned());
                    self.hrefs.len() - 1
                })
        } else {
            parent_link
        };
        for node in el.children() {
            if let Node::Text(t) = node.value() {
                flow.add(
                    t.as_ref(),
                    css.font,
                    inline_bg,
                    self.fonts,
                    &mut self.glyphs,
                    link,
                )?;
                continue;
            }
            let Some(child) = ElementRef::wrap(node) else {
                continue;
            };
            let tag = child.value().name();
            if matches!(
                tag,
                "head"
                    | "script"
                    | "style"
                    | "link"
                    | "meta"
                    | "noscript"
                    | "template"
                    | "iframe"
                    | "object"
                    | "embed"
                    | "svg"
                    | "canvas"
                    | "video"
                    | "audio"
                    | "source"
            ) || child.attr("hidden").is_some()
                || tag == "img" && self.image(child).is_none()
            {
                continue;
            }
            let next = self.sheet.style(child, css.font)?;
            if next.layout.display == Display::None {
                continue;
            }
            if tag == "br" {
                flow.append(
                    '\n',
                    next.font,
                    inline_bg,
                    self.fonts,
                    &mut self.glyphs,
                    link,
                )?;
                continue;
            }
            if css.layout.display == Display::Block && next.inline {
                let bg = if next.background == 0 {
                    inline_bg
                } else {
                    next.background
                };
                self.gather(child, &next, bg, flow, children, link)?;
            } else {
                self.flush(flow, children)?;
                children.push(self.element(child, next, link)?);
            }
        }
        Ok(())
    }
    fn image(&self, el: ElementRef<'_>) -> Option<ImageCell> {
        if el.value().name() == "img" {
            self.images?.get(el.attr("src")?).copied()
        } else {
            None
        }
    }

    fn element(
        &mut self,
        el: ElementRef<'_>,
        mut s: Styled,
        link: Option<usize>,
    ) -> Result<NodeId, String> {
        if s.layout.display == Display::None {
            return self.tree.new_leaf(s.layout).map_err(error);
        }
        let mut deco = Decoration {
            fill: s.background,
            gradient: s.gradient,
            border: s.border.unwrap_or(s.font.color),
            radius: s.radius,
            clip_x: s.clip_x,
            clip_y: s.clip_y,
        };
        if self.canvas.is_none()
            && matches!(el.value().name(), "html" | "body")
            && (deco.fill >> 24 != 0 || deco.gradient.is_some())
        {
            // Propagated backgrounds paint once over the entire scroll canvas.
            self.canvas = Some((deco.fill, deco.gradient));
            deco.fill = 0;
            deco.gradient = None;
        }
        let mut children = Vec::new();
        let mut flow = Text::default();
        let image = self.image(el);
        if let Some(image) = image {
            let dimension = |name, default| {
                el.attr(name)
                    .and_then(|v| v.parse::<u32>().ok())
                    .filter(|v| (1..=1024).contains(v))
                    .unwrap_or(default) as f32
            };
            if s.layout.size.width.is_auto() {
                s.layout.size.width = length(dimension("width", image.width));
            }
            if s.layout.size.height.is_auto() {
                s.layout.size.height = length(dimension("height", image.height));
            }
        }
        self.gather(el, &s, 0, &mut flow, &mut children, link)?;
        self.flush(&mut flow, &mut children)?;
        let capped_wrap = s.layout.display == Display::Flex
            && s.layout.flex_wrap != FlexWrap::NoWrap
            && matches!(
                s.layout.flex_direction,
                FlexDirection::Row | FlexDirection::RowReverse
            )
            && !s.layout.max_size.width.is_auto()
            && s.layout.size.width.into_option().is_none();
        let id = self
            .tree
            .new_with_children(s.layout, &children)
            .map_err(error)?;
        if capped_wrap {
            self.capped_wrap.push(id);
        }
        self.tree
            .set_node_context(
                id,
                Some(Content {
                    deco,
                    text: None,
                    element: true,
                    name: if self.interactive {
                        el.attr("id").filter(|s| !s.is_empty()).map(str::to_owned)
                    } else {
                        None
                    },
                    image,
                }),
            )
            .map_err(error)?;
        Ok(id)
    }
}
type Bounds = [i32; 4];
fn intersect(a: Bounds, b: Bounds) -> Bounds {
    [
        a[0].max(b[0]),
        a[1].max(b[1]),
        a[2].min(b[2]),
        a[3].min(b[3]),
    ]
}
fn positive(r: Bounds) -> bool {
    r[0] < r[2] && r[1] < r[3]
}
struct Painter {
    scale: [f32; 2],
    interactive: bool,
    layer_id: Option<String>,
    bindings: Bindings,
    commands: Vec<Paint>,
    bottom: i32,
}
impl Painter {
    fn pixel_rect(&self, rect: Bounds) -> Bounds {
        std::array::from_fn(|i| {
            (rect[i] as f32 * self.scale[i % 2])
                .round()
                .clamp(-1_000_000., 1_000_000.) as i32
        })
    }

    fn push(
        &mut self,
        kind: u32,
        rect: Bounds,
        clip: Bounds,
        color: u32,
        mut data: [u32; 2],
    ) -> Result<(), String> {
        data[0] = (data[0] as f32 * self.scale[0]).round() as u32;
        if kind == 2 {
            data[1] = (data[1] as f32 * self.scale[0]).round() as u32;
        }
        self.push_pixels(
            kind,
            self.pixel_rect(rect),
            self.pixel_rect(clip),
            color,
            data,
        )
    }

    fn push_pixels(
        &mut self,
        kind: u32,
        rect: Bounds,
        clip: Bounds,
        color: u32,
        data: [u32; 2],
    ) -> Result<(), String> {
        if !positive(intersect(rect, clip))
            || (color >> 24 == 0 && (kind != 3 || data[1] >> 24 == 0))
        {
            return Ok(());
        }
        if self.commands.len() >= MAX_COMMANDS {
            return Err("CSS exceeds 100000 paint commands".into());
        }
        self.commands.push(Paint {
            rect,
            clip,
            color,
            kind,
            data,
        });
        Ok(())
    }
    fn text(
        &mut self,
        text: &Text,
        left: i32,
        top: i32,
        width: f32,
        clip: Bounds,
    ) -> Result<(), String> {
        let mut y = top as f32;
        let mut result = Ok(());
        text.wrap(width, |line| {
            if result.is_err() {
                return;
            }
            let chars = &text.glyphs[line.start..line.end];
            let align = chars.first().map_or(Align::Start, |g| g.font.align);
            let add = match align {
                Align::Start => 0.,
                Align::Center => (width - line.width) / 2.,
                Align::End => width - line.width,
            };
            let start = left as f32 + add;
            let mut x = start;
            // Group contiguous inline backgrounds to avoid seams at glyph edges.
            let mut i = 0;
            while i < chars.len() {
                let color = chars[i].bg;
                let link = chars[i].link;
                let x0 = x;
                while i < chars.len() && chars[i].bg == color && chars[i].link == link {
                    x += chars[i].advance();
                    i += 1;
                }
                let rect = [
                    x0.round() as i32,
                    y.round() as i32,
                    x.round() as i32,
                    (y + line.height).round() as i32,
                ];
                if let Some(href) = link {
                    let rect = self.pixel_rect(rect);
                    let clip = self.pixel_rect(clip);
                    if positive(intersect(rect, clip)) {
                        self.bindings.links.push(LinkBox { href, rect, clip });
                    }
                }
                if color >> 24 != 0 {
                    result = self.push(0, rect, clip, color, [0, 0]);
                    if result.is_err() {
                        return;
                    }
                }
            }
            x = start;
            let mut last_center = None;
            for &g in chars {
                if g.mask.has_ink() {
                    let scale = g.mask.scale(g.font.size);
                    let width = f32::from(g.mask.width) * scale;
                    let origin = x + f32::from(g.mask.left) * scale;
                    let glyph_x = if g.combining() {
                        last_center.map_or(origin, |center| center - width * 0.5)
                    } else {
                        last_center = Some(origin + width * 0.5);
                        origin
                    };
                    let glyph_y = y + line.baseline - g.font.rise - f32::from(g.mask.top) * scale;
                    let [sx, sy] = self.scale;
                    let px = (glyph_x * sx).round() as i32;
                    let py = (glyph_y * sy).round() as i32;
                    // Snap the origin and size independently so the same
                    // glyph is not stretched by its position in a line.
                    let w = (width * sx).round().max(1.) as i32;
                    let h = (f32::from(g.mask.height) * scale * sy).round().max(1.) as i32;
                    result = self.push_pixels(
                        1,
                        [px, py, px.saturating_add(w), py.saturating_add(h)],
                        self.pixel_rect(clip),
                        g.font.color,
                        g.mask.paint_data(),
                    );
                    if result.is_err() {
                        return;
                    }
                } else if !g.combining() {
                    last_center = None;
                }
                x += g.advance();
            }
            y += line.height;
        });
        result
    }
    fn node(
        &mut self,
        tree: &TaffyTree<Content>,
        id: NodeId,
        origin: (i32, i32),
        clip: Bounds,
        parent_owner: Option<usize>,
        inside_layer: bool,
    ) -> Result<(), String> {
        if tree.style(id).map_err(error)?.display == Display::None {
            return Ok(());
        }
        let l = tree.layout(id).map_err(error)?;
        let (x, y) = (
            origin.0.saturating_add(l.location.x.round() as i32),
            origin.1.saturating_add(l.location.y.round() as i32),
        );
        let r = [
            x,
            y,
            x.saturating_add(l.size.width.round() as i32),
            y.saturating_add(l.size.height.round() as i32),
        ];
        // Enforce the height limit before clipping to the backing canvas.
        if r[3] > MAX_HEIGHT && clip[3] >= MAX_HEIGHT {
            return Err("CSS layout exceeds 262144 px".into());
        }
        self.bottom = self.bottom.max(r[3].min(clip[3]));
        let ctx = tree.get_node_context(id);
        let element_name = ctx.and_then(|c| c.name.as_deref());
        let target = self
            .layer_id
            .as_deref()
            .is_some_and(|s| Some(s) == element_name);
        let moving = inside_layer || target;
        if target && (inside_layer || self.bindings.layer.is_some()) {
            return Err("duplicate CSS animation target".into());
        }
        let entry = self.commands.len();
        let parent_clip = clip;
        // Internal clipping belongs to the moving subtree. Its ancestor's clip
        // is applied in destination coordinates by the compositor/hit test.
        let clip = if target {
            [-1_000_000, clip[1], 1_000_000, clip[3]]
        } else {
            clip
        };
        let owner = if let Some(name) = element_name {
            if name.len() > 256 {
                return Err("interactive element id exceeds 256 bytes".into());
            }
            self.bindings.names.push(name.to_owned());
            Some(self.bindings.names.len() - 1)
        } else {
            parent_owner
        };
        if self.interactive && ctx.is_some_and(|c| c.element) {
            self.bindings.boxes.push(HitBox {
                owner,
                rect: self.pixel_rect(r),
                clip: self.pixel_rect(clip),
                moving,
            });
        }
        let d = ctx.map_or(Decoration::default(), |c| c.deco);
        if let Some(end) = d.gradient {
            self.push(3, r, clip, d.fill, [d.radius, end])?;
        } else {
            self.push(0, r, clip, d.fill, [d.radius, 0])?;
        }
        if let Some(image) = ctx.and_then(|c| c.image) {
            self.push_pixels(
                4,
                self.pixel_rect(r),
                self.pixel_rect(clip),
                0xffff_ffff,
                [image.offset, image.width | (image.height << 16)],
            )?;
        }
        let border = [l.border.top, l.border.right, l.border.bottom, l.border.left]
            .map(|b| b.round() as i32);
        if border.iter().all(|v| *v == border[0]) {
            if border[0] > 0 {
                self.push(2, r, clip, d.border, [d.radius, border[0] as u32])?;
            }
        } else {
            for (w, edge) in border.into_iter().zip([
                [x, y, r[2], y + border[0]],
                [r[2] - border[1], y, r[2], r[3]],
                [x, r[3] - border[2], r[2], r[3]],
                [x, y, x + border[3], r[3]],
            ]) {
                if w > 0 {
                    self.push(0, edge, clip, d.border, [0, 0])?
                }
            }
        }
        let mut child_clip = clip;
        if d.clip_x {
            child_clip[0] = clip[0].max(x + border[3]);
            child_clip[2] = clip[2].min(r[2] - border[1])
        }
        if d.clip_y {
            child_clip[1] = clip[1].max(y + border[0]);
            child_clip[3] = clip[3].min(r[3] - border[2])
        }
        if positive(child_clip) {
            if let Some(text) = ctx.and_then(|c| c.text.as_ref()) {
                // Use the layout's subpixel width for line breaks. Rounding
                // an auto-width box down can move its final word to a new line.
                self.text(text, x, y, tree.unrounded_layout(id).size.width, child_clip)?;
            }
            for child in tree.children(id).map_err(error)? {
                self.node(tree, child, (x, y), child_clip, owner, moving)?;
            }
        }
        if target {
            let commands = self.commands.split_off(entry);
            self.bindings.layer = Some(LayerPaint {
                id: element_name.unwrap().to_owned(),
                order: entry,
                clip: self.pixel_rect(parent_clip),
                commands,
            });
        }
        Ok(())
    }
}
fn layout(
    tree: &mut TaffyTree<Content>,
    viewport: NodeId,
    width: u32,
    height: u32,
) -> Result<(), String> {
    tree.compute_layout_with_measure(
        viewport,
        Size {
            width: AvailableSpace::Definite(width as f32),
            height: AvailableSpace::Definite(height as f32),
        },
        |known, available, _, ctx, _| {
            let Some(text) = ctx.and_then(|c| c.text.as_ref()) else {
                return Size {
                    width: known.width.unwrap_or(0.),
                    height: known.height.unwrap_or(0.),
                };
            };
            let limit = known.width.unwrap_or(match available.width {
                AvailableSpace::Definite(v) => v,
                AvailableSpace::MinContent => 0.,
                AvailableSpace::MaxContent => f32::INFINITY,
            });
            let size = text.wrap(limit, |_| {});
            Size {
                width: known.width.unwrap_or(size.width),
                height: known.height.unwrap_or(size.height),
            }
        },
    )
    .map_err(error)
}
pub(super) fn compile(
    html: &[u8],
    width: u32,
    height: u32,
    fonts: &Metrics,
) -> Result<Scene, String> {
    if html.len() > 4 * 1024 * 1024 {
        return Err("CSS document exceeds 4 MiB".into());
    }
    let doc =
        Html::parse_document(std::str::from_utf8(html).map_err(|_| "CSS document must be UTF-8")?);
    Ok(compile_dom(&doc, [width, height], [width, height], fonts, None, false)?.0)
}

pub(super) fn compile_dom(
    doc: &Html,
    layout_size: [u32; 2],
    raster: [u32; 2],
    fonts: &Metrics,
    layer_id: Option<&str>,
    interactive: bool,
) -> Result<(Scene, Bindings), String> {
    compile_with_resources(doc, layout_size, raster, fonts, layer_id, interactive, None)
}

pub(super) type ExternalStyles<'a> = HashMap<&'a str, &'a str>;

pub(super) struct Resources<'a, 'src> {
    pub images: &'a HashMap<String, ImageCell>,
    pub styles: &'a ExternalStyles<'src>,
}

#[derive(Clone, Copy)]
pub(super) enum LayoutStage {
    Stylesheets,
    StyleTree,
    Geometry,
}

struct LayoutInput<'a, 'src> {
    doc: &'a Html,
    layout_size: [u32; 2],
    raster: [u32; 2],
    fonts: &'a Metrics,
    layer_id: Option<&'a str>,
    interactive: bool,
    resources: Option<Resources<'a, 'src>>,
}

pub(super) fn compile_with_resources(
    doc: &Html,
    layout_size: [u32; 2],
    raster: [u32; 2],
    fonts: &Metrics,
    layer_id: Option<&str>,
    interactive: bool,
    resources: Option<Resources<'_, '_>>,
) -> Result<(Scene, Bindings), String> {
    compile_layout(
        LayoutInput {
            doc,
            layout_size,
            raster,
            fonts,
            layer_id,
            interactive,
            resources,
        },
        |_| {},
    )
}

#[cfg(test)]
pub(super) fn profile_dom(
    doc: &Html,
    frame: [u32; 2],
    fonts: &Metrics,
    stage: impl FnMut(LayoutStage),
) -> Result<(Scene, Bindings), String> {
    compile_layout(
        LayoutInput {
            doc,
            layout_size: frame,
            raster: frame,
            fonts,
            layer_id: None,
            interactive: true,
            resources: None,
        },
        stage,
    )
}

fn compile_layout(
    input: LayoutInput<'_, '_>,
    mut stage: impl FnMut(LayoutStage),
) -> Result<(Scene, Bindings), String> {
    let LayoutInput {
        doc,
        layout_size,
        raster,
        fonts,
        layer_id,
        interactive,
        resources,
    } = input;
    let [width, height] = layout_size;
    if width == 0 || height == 0 || width > 16384 || height > MAX_HEIGHT as u32 {
        return Err("invalid CSS viewport".into());
    }
    if layer_id.is_some_and(|s| s.is_empty() || s.len() > 256) {
        return Err("invalid CSS animation target id".into());
    }
    let mut count = 0;
    for node in doc.tree.nodes() {
        count += 1;
        if count > MAX_NODES {
            return Err("CSS document exceeds 20000 DOM nodes".into());
        }
        if node.ancestors().take(65).count() > 64 {
            return Err("CSS DOM depth exceeds 64".into());
        }
    }
    let sheet = Sheets::from(doc, count, resources.as_ref().map(|assets| assets.styles))?;
    stage(LayoutStage::Stylesheets);
    let mut b = Builder {
        interactive,
        sheet: &sheet,
        fonts,
        tree: TaffyTree::new(),
        glyphs: 0,
        canvas: None,
        capped_wrap: Vec::new(),
        images: resources.map(|assets| assets.images),
        hrefs: Vec::new(),
    };
    let el = doc.root_element();
    let s = sheet.style(el, Font::default())?;
    let root = b.element(el, s, None)?;
    let viewport = b
        .tree
        .new_with_children(
            Style {
                display: Display::Block,
                size: Size {
                    width: length(width as f32),
                    height: length(height as f32),
                },
                ..Default::default()
            },
            &[root],
        )
        .map_err(error)?;
    stage(LayoutStage::StyleTree);
    layout(&mut b.tree, viewport, width, height)?;
    // Taffy 0.10.1 collects wrapped lines against the parent's definite width
    // when an auto/percentage width is clamped by max-width. Resolve that
    // used width first, then collect lines with the actual inner constraint.
    let mut relayout = false;
    for id in b.capped_wrap {
        let Some(parent) = b.tree.parent(id) else {
            continue;
        };
        let containing = b.tree.layout(parent).map_err(error)?.content_box_width();
        let node = b.tree.layout(id).map_err(error)?;
        let mut style = b.tree.style(id).map_err(error)?.clone();
        let used = if style.box_sizing == BoxSizing::BorderBox {
            node.size.width
        } else {
            node.content_box_width()
        };
        let max = style
            .max_size
            .width
            .into_option()
            .unwrap_or_else(|| style.max_size.width.value() * containing);
        if containing > node.size.width && (max - used).abs() <= 1. {
            style.size.width = length(used);
            b.tree.set_style(id, style).map_err(error)?;
            relayout = true;
        }
    }
    if relayout {
        layout(&mut b.tree, viewport, width, height)?;
    }
    stage(LayoutStage::Geometry);
    let mut p = Painter {
        scale: [
            raster[0] as f32 / width as f32,
            raster[1] as f32 / height as f32,
        ],
        interactive,
        layer_id: layer_id.map(str::to_owned),
        bindings: Bindings {
            hrefs: b.hrefs,
            ..Bindings::default()
        },
        commands: Vec::new(),
        bottom: height as i32,
    };
    p.node(
        &b.tree,
        viewport,
        (0, 0),
        [0, 0, width as i32, MAX_HEIGHT],
        None,
        false,
    )?;
    if layer_id.is_some() && p.bindings.layer.is_none() {
        return Err("animation target is missing or has no independent layout box".into());
    }
    let bottom = (p.bottom as f32 * p.scale[1]).round() as i32;
    for command in &mut p.commands {
        command.clip[3] = command.clip[3].min(bottom);
    }
    if let Some((fill, gradient)) = b.canvas {
        if p.commands.len() == MAX_COMMANDS {
            return Err("CSS exceeds 100000 paint commands".into());
        }
        if let Some(layer) = p.bindings.layer.as_mut() {
            layer.order += 1;
        }
        let rect = [0, 0, raster[0] as i32, bottom];
        p.commands.insert(
            0,
            Paint {
                rect,
                clip: rect,
                color: fill,
                kind: if gradient.is_some() { 3 } else { 0 },
                data: [0, gradient.unwrap_or(0)],
            },
        );
    }
    Ok((
        Scene {
            width: raster[0],
            height: bottom as u32,
            commands: p.commands,
        },
        p.bindings,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn compile(html: &[u8], width: u32, height: u32) -> Result<Scene, String> {
        super::compile(html, width, height, &Metrics::test_pattern())
    }

    #[test]
    fn repeated_cyrillic_glyph_keeps_its_size_at_native_dpi() {
        let doc =
            Html::parse_document("<style>body{margin:0;font-size:13px}</style><p>мммммммм</p>");
        for (frame, expected) in [([1200, 820], [7, 13]), ([2100, 1435], [13, 23])] {
            let (scene, _) = compile_dom(
                &doc,
                [1200, 820],
                frame,
                &Metrics::test_pattern(),
                None,
                false,
            )
            .unwrap();
            let glyphs: Vec<_> = scene
                .commands
                .iter()
                .filter(|paint| paint.kind == 1)
                .collect();
            assert_eq!(glyphs.len(), 8);
            assert_eq!([scene.width, scene.height], frame);
            for glyph in glyphs {
                let [left, top, right, bottom] = glyph.rect;
                assert_eq!([right - left, bottom - top], expected);
            }
        }
    }

    #[test]
    fn grid_tracks_gap_box_model_and_cascade() {
        let html=br##"<style>
        body{margin:0}.grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px;padding:8px}
        .card{height:40px;background:#ddeeff;box-sizing:border-box;border:2px solid #000}
        #first{background:#ff00aa!important}.grid > .card { color:#0088ff }
        </style><main class=grid><div id=first class=card style="background:white">A</div><div class=card>B</div></main>"##;
        let s = compile(html, 320, 120).unwrap();
        let card = s
            .commands
            .iter()
            .find(|p| p.kind == 0 && p.color == 0xffaa00ff)
            .unwrap();
        assert_eq!(card.rect, [8, 8, 152, 48]);
        assert!(
            s.commands
                .iter()
                .any(|p| p.kind == 2 && p.rect == [168, 8, 312, 48] && p.data[1] == 2)
        );
        assert!(
            s.commands
                .iter()
                .any(|p| p.kind == 1 && p.data[0] == 'A' as u32 && p.color == 0xffff8800)
        );
    }

    #[test]
    fn inherited_text_wraps_and_overflow_clips_paint() {
        let html = br##"<style>body{margin:0;font-size:18px;line-height:24px;color:#234567}
        .window{width:53px;height:30px;overflow:hidden}.tail{height:150px}</style>
        <div class=window>one <span>two</span> three</div><div class=tail></div>"##;
        let s = compile(html, 200, 50).unwrap();
        assert_eq!(s.height, 180);
        let t = s
            .commands
            .iter()
            .find(|p| p.kind == 1 && p.data[0] == 't' as u32)
            .unwrap();
        assert_eq!(t.rect, [0, 27, 10, 45]);
        assert_eq!(t.clip, [0, 0, 53, 30]);
        assert_eq!(t.color, 0xff674523);
    }

    #[test]
    fn flex_wrap_uses_real_child_width_and_gap() {
        let s=compile(br##"<style>body{margin:0}.list{display:flex;flex-wrap:wrap;width:110px;gap:8px}
        .item{width:48px;height:20px; background:#123456}</style><div class=list><span class=item></span><span class=item></span><span class=item></span></div>"##,320,100).unwrap();
        let rects: Vec<_> = s
            .commands
            .iter()
            .filter(|p| p.color == 0xff563412)
            .map(|p| p.rect)
            .collect();
        assert_eq!(rects, [[0, 0, 48, 20], [56, 0, 104, 20], [0, 28, 48, 48]]);
    }

    #[test]
    fn capped_auto_width_wraps_flex_items_at_their_preferred_text_width() {
        let s=compile(br##"<style>body{margin:0;font-size:16px;line-height:24px}
            .tags{display:flex;flex-wrap:wrap;max-width:130px;gap:4px}
            .tag{padding:1px 5px;background:#aabbcc}</style>
            <div class=tags><span class=tag>ab cd</span><span class=tag>ef gh</span><span class=tag>ij kl</span></div>"##,320,100).unwrap();
        let rects: Vec<_> = s
            .commands
            .iter()
            .filter(|p| p.color == 0xffccbbaa)
            .map(|p| p.rect)
            .collect();
        assert_eq!(rects, [[0, 0, 54, 26], [58, 0, 113, 26], [0, 30, 54, 56]]);
        let lines: Vec<_> = s
            .commands
            .iter()
            .filter(|p| p.kind == 1)
            .map(|p| p.rect[1])
            .collect();
        assert_eq!(lines, [5, 5, 5, 5, 5, 5, 5, 5, 35, 35, 35, 35]);
    }

    #[test]
    fn unsupported_rules_leave_following_author_rules_and_single_canvas_fill_intact() {
        let s = compile(
            br##"<style>@media print{body{color:red}} a:hover{color:red}
            body{margin:0;background:#11223380}
            .box{height:30px;background:#445566;border-width:2px;border-style:none}
            </style><div class=box></div>"##,
            100,
            100,
        )
        .unwrap();
        assert_eq!(
            s.commands.iter().filter(|p| p.color == 0x80332211).count(),
            1
        );
        assert!(
            s.commands
                .iter()
                .any(|p| p.color == 0xff665544 && p.rect == [0, 0, 100, 30])
        );
        assert!(!s.commands.iter().any(|p| p.kind == 2));
    }

    #[test]
    fn external_styles_follow_document_order_and_keep_author_links() {
        let doc = Html::parse_document(
            r##"<!doctype html>
            <style>body{margin:0}.tile{width:80px;height:30px;background:#ff0000}</style>
            <link rel=stylesheet href="tile.css?v=1">
            <style>.tile{height:40px}</style>
            <link rel=stylesheet media=print href="print.css">
            <section class=tile><a href="next.html#details">Next</a></section>"##,
        );
        let styles = ExternalStyles::from([
            ("tile.css?v=1", ".tile{height:60px;background:#112233}"),
            ("print.css", ".tile{display:none}"),
        ]);
        let images = HashMap::new();
        let (scene, bindings) = compile_with_resources(
            &doc,
            [200, 100],
            [200, 100],
            &Metrics::test_pattern(),
            None,
            true,
            Some(Resources {
                images: &images,
                styles: &styles,
            }),
        )
        .unwrap();
        assert!(
            scene
                .commands
                .iter()
                .any(|p| p.color == 0xff332211 && p.rect == [0, 0, 80, 40])
        );
        assert_eq!(bindings.hrefs, ["next.html#details"]);
        assert!(bindings.links.iter().any(|hit| hit.href == 0));
    }

    #[test]
    fn rejects_excessive_depth_extent_and_paint_count() {
        let deep = format!("{}x{}", "<div>".repeat(65), "</div>".repeat(65));
        assert!(compile(deep.as_bytes(), 1200, 820).is_err());
        let tall=b"<body style='margin:0'><div style='height:262144px'></div><div style='height:1px'></div>";
        assert!(compile(tall, 1200, 820).is_err());
        let text = format!(
            "<body style='font-weight:bold;overflow-wrap:anywhere;line-height:1px;font-size:2px'>{}</body>",
            "A".repeat(100_001)
        );
        assert!(compile(text.as_bytes(), 1200, 820).is_err());
    }
}
