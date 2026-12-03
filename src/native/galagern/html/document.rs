//! HTML5 body projection. No script, stylesheets, networking, or layout are run.
//! Input must be UTF-8 and at most 64 MiB. Malformed markup is repaired by the
//! HTML5 tree builder. We preserve all text, including whitespace and pre text.
//! Script/style/template/noscript and elements bearing `hidden` are omitted with
//! their descendants. CSS visibility and CSS background syntax beyond a literal
//! #RGB or #RRGGBB inline declaration are deliberately not interpreted.
//! The input limit and output node cap bound the projection, but the HTML5 parser
//! builds a separate tree first and its peak memory can be several times the input.

use super::atlas::DomNode;
use scraper::{Html, Node};

pub(super) const MAX_INPUT_BYTES: usize = 64 * 1024 * 1024;
pub(super) const MAX_NODES: usize = 2_000_000;
const NO_PARENT: u32 = u32::MAX;

pub struct Document {
    pub nodes: Vec<DomNode>,
    pub text: Vec<u8>,
    /// Non-whitespace text node indices in DOM order for the reading layout.
    pub text_nodes: Vec<u32>,
}

fn color(style: &str) -> u32 {
    let mut result = 0;
    for declaration in style.split(';') {
        let Some((property, value)) = declaration.split_once(':') else {
            continue;
        };
        let property = property.trim();
        if !property.eq_ignore_ascii_case("background")
            && !property.eq_ignore_ascii_case("background-color")
        {
            continue;
        }
        let value = value.trim();
        let Some(hex) = value.strip_prefix('#') else {
            continue;
        };
        let bytes = hex.as_bytes();
        let nibble = |b: u8| (b as char).to_digit(16).map(|v| v as u8);
        let rgb = match bytes.len() {
            3 => match (nibble(bytes[0]), nibble(bytes[1]), nibble(bytes[2])) {
                (Some(r), Some(g), Some(b)) => Some([r * 17, g * 17, b * 17]),
                _ => None,
            },
            6 => match (
                nibble(bytes[0]),
                nibble(bytes[1]),
                nibble(bytes[2]),
                nibble(bytes[3]),
                nibble(bytes[4]),
                nibble(bytes[5]),
            ) {
                (Some(a), Some(b), Some(c), Some(d), Some(e), Some(f)) => {
                    Some([a * 16 + b, c * 16 + d, e * 16 + f])
                }
                _ => None,
            },
            _ => None,
        };
        if let Some([r, g, b]) = rgb {
            result = u32::from_le_bytes([r, g, b, 255]);
        }
    }
    result
}

fn element_kind(name: &str) -> u32 {
    match name {
        "h1" => 2,
        "h2" => 3,
        "h3" | "h4" | "h5" | "h6" => 4,
        "p" => 5,
        "li" => 6,
        "section" | "article" | "card" => 7,
        "a" => 8,
        "pre" => 9,
        _ => 0,
    }
}

pub fn parse(input: &[u8]) -> Result<Document, String> {
    if input.len() > MAX_INPUT_BYTES {
        return Err("HTML input exceeds 64 MiB".into());
    }
    let input = std::str::from_utf8(input).map_err(|_| "HTML input must be UTF-8")?;
    let html = Html::parse_document(input);
    // The HTML5 document parser synthesizes a body when it is absent.
    let body = html
        .tree
        .nodes()
        .find(|node| {
            node.value().as_element().is_some_and(|el| {
                el.name() == "body" && &*el.name.ns == "http://www.w3.org/1999/xhtml"
            })
        })
        .ok_or_else(|| "HTML parser did not produce a body".to_string())?;
    let mut document = Document {
        nodes: Vec::new(),
        text: Vec::new(),
        text_nodes: Vec::new(),
    };
    // Each exit frame closes the preorder interval after all descendants.
    let mut stack = vec![(body, false, NO_PARENT, 0u32)];
    while let Some((node, exiting, parent, depth)) = stack.pop() {
        if exiting {
            document.nodes[parent as usize].end = document.nodes.len() as u32;
            continue;
        }
        let (kind, background, node_text) = match node.value() {
            Node::Element(el) => {
                if matches!(el.name(), "script" | "style" | "template" | "noscript")
                    || (parent != NO_PARENT && el.attr("hidden").is_some())
                {
                    continue;
                }
                (
                    element_kind(el.name()),
                    el.attr("style").map(color).unwrap_or(0),
                    None,
                )
            }
            Node::Text(text) => (1, 0, Some(text.as_ref() as &str)),
            _ => continue,
        };
        if document.nodes.len() >= MAX_NODES {
            return Err("HTML exceeds 2 million projected nodes".into());
        }
        let index = document.nodes.len() as u32;
        let text_start = u32::try_from(document.text.len()).map_err(|_| "HTML text too large")?;
        let text_len = if let Some(value) = node_text {
            let new_len = document
                .text
                .len()
                .checked_add(value.len())
                .ok_or("HTML text too large")?;
            if new_len > u32::MAX as usize {
                return Err("HTML text too large".into());
            }
            document.text.extend_from_slice(value.as_bytes());
            if value
                .bytes()
                .any(|b| !matches!(b, b' ' | b'\t' | b'\n' | 0x0C | b'\r'))
            {
                document.text_nodes.push(index);
            }
            value.len() as u32
        } else {
            0
        };
        document.nodes.push(DomNode {
            parent,
            end: index + 1,
            depth,
            text_start,
            text_len,
            kind,
            background,
        });
        if node_text.is_none()
            && !(parent == NO_PARENT
                && node
                    .value()
                    .as_element()
                    .is_some_and(|el| el.attr("hidden").is_some()))
        {
            let child_depth = depth.checked_add(1).ok_or("HTML nesting too deep")?;
            stack.push((node, true, index, depth));
            for child in node.children().rev() {
                stack.push((child, false, index, child_depth));
            }
        }
    }
    Ok(document)
}
