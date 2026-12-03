//! A local document and the limited mutations available to the script VM.

use cssparser::{Delimiter, ParseError, Parser};
use ego_tree::NodeId;
use html5ever::{Attribute, QualName, ns};
use scraper::{
    ElementRef, Html, Node, Selector,
    node::{Element, Text},
};
use std::collections::HashMap;

const MAX_DOM_NODES: usize = 20_000;
pub(super) const MAX_KEY_BYTES: usize = 128;
const MAX_TEXT_BYTES: usize = 32 * 1024;
const MAX_INLINE_BYTES: usize = 16 * 1024;
const MAX_SCRIPTS: usize = 16;
const MAX_SOURCE_BYTES: usize = 128 * 1024;
const MAX_HOST_CALLS: usize = 256;

#[derive(Clone)]
pub(super) struct Motion {
    pub id: String,
    pub duration: u32,
    pub from_x: i32,
    pub to_x: i32,
    pub from_opacity: f32,
    pub to_opacity: f32,
}

pub(super) struct Document {
    html: Html,
    nodes: Vec<NodeId>,
    ids: HashMap<String, u32>,
    pending: Option<Html>,
    motion: Option<Motion>,
    host_calls: usize,
}

impl Document {
    pub fn parse(bytes: &[u8]) -> Result<Self, String> {
        let text = std::str::from_utf8(bytes).map_err(|_| "Scripted HTML must be UTF-8")?;
        let html = Html::parse_document(text);
        if html.tree.nodes().take(MAX_DOM_NODES + 1).count() > MAX_DOM_NODES {
            return Err("Scripted document exceeds its node budget".into());
        }
        let body = Selector::parse("body").expect("fixed selector");
        let mut nodes = Vec::new();
        let mut ids = HashMap::new();
        for element in html
            .select(&body)
            .flat_map(|body| body.descendants().filter_map(ElementRef::wrap))
        {
            if matches!(
                element.value().name(),
                "script" | "style" | "link" | "template"
            ) {
                continue;
            }
            nodes.push(element.id());
            if let Some(id) = element.value().id().filter(|id| valid_key(id)) {
                ids.entry(id.to_owned()).or_insert(nodes.len() as u32);
            }
        }
        Ok(Self {
            html,
            nodes,
            ids,
            pending: None,
            motion: None,
            host_calls: 0,
        })
    }

    pub fn scripts(&self) -> Result<Vec<String>, String> {
        let selector = Selector::parse("script").expect("fixed selector");
        let mut scripts = Vec::new();
        let mut bytes = 0;
        for element in self.html.select(&selector) {
            if element.attr("src").is_some()
                || !matches!(
                    element.attr("type").unwrap_or("").trim(),
                    "" | "text/javascript" | "application/javascript"
                )
            {
                continue;
            }
            let script = element.text().collect::<String>();
            bytes += script.len();
            if bytes > MAX_SOURCE_BYTES || scripts.len() >= MAX_SCRIPTS {
                return Err("Inline scripts exceed the source budget".into());
            }
            scripts.push(script);
        }
        Ok(scripts)
    }

    pub fn initial_layer(&self) -> Result<Option<String>, String> {
        let hint = Selector::parse("[data-yae-animate]").expect("fixed selector");
        let mut layers = self.html.select(&hint);
        let Some(layer) = layers.next() else {
            return Ok(None);
        };
        let id = layer
            .value()
            .id()
            .filter(|id| valid_key(id))
            .ok_or("An animation layer needs an element ID")?;
        if layers.next().is_some() {
            return Err("One prepared animation layer is supported per document".into());
        }
        Ok(Some(id.into()))
    }

    pub fn current(&self) -> &Html {
        self.pending.as_ref().unwrap_or(&self.html)
    }

    pub fn changed(&self) -> bool {
        self.pending.is_some()
    }

    pub fn element_count(&self) -> usize {
        self.nodes.len()
    }

    pub fn begin(&mut self) {
        self.pending = None;
        self.motion = None;
        self.host_calls = 0;
    }

    pub fn commit(&mut self) {
        if let Some(next) = self.pending.take() {
            self.html = next;
        }
        self.motion = None;
    }

    pub fn host_call(&mut self) -> Result<(), String> {
        if self.host_calls >= MAX_HOST_CALLS {
            return Err("DOM call budget exceeded".into());
        }
        self.host_calls += 1;
        Ok(())
    }

    pub fn find_id(&self, id: &str) -> Option<u32> {
        self.ids.get(id).copied()
    }

    pub fn query(&self, selector: &str) -> Result<Option<u32>, String> {
        if let Some(id) = selector.strip_prefix('#') {
            if valid_selector_name(id) {
                return Ok(self.find_id(id));
            }
        } else {
            let class = selector.strip_prefix('.');
            let value = class.unwrap_or(selector);
            if valid_selector_name(value) {
                return Ok(self.nodes.iter().enumerate().find_map(|(index, id)| {
                    let element = self.current().tree.get(*id)?.value().as_element()?;
                    let matches = match class {
                        Some(class) => element.classes().any(|name| name == class),
                        None => element.name().eq_ignore_ascii_case(value),
                    };
                    matches.then_some(index as u32 + 1)
                }));
            }
        }
        Err("Only a simple tag, class, or ID selector is supported".into())
    }

    fn node_id(&self, handle: u32) -> Result<NodeId, String> {
        handle
            .checked_sub(1)
            .and_then(|i| self.nodes.get(i as usize).copied())
            .ok_or_else(|| "Unknown element handle".into())
    }

    fn element(&self, handle: u32) -> Result<ElementRef<'_>, String> {
        self.current()
            .tree
            .get(self.node_id(handle)?)
            .and_then(ElementRef::wrap)
            .ok_or_else(|| "Unknown element".into())
    }

    fn update(&mut self) -> &mut Html {
        self.pending.get_or_insert_with(|| self.html.clone())
    }

    pub fn read_text(&self, handle: u32) -> Result<String, String> {
        let element = self.element(handle)?;
        let mut text = String::new();
        for segment in element.text() {
            if text.len() + segment.len() > MAX_TEXT_BYTES {
                return Err("Element text exceeds the script budget".into());
            }
            text.push_str(segment);
        }
        Ok(text)
    }

    pub fn set_text(&mut self, handle: u32, text: &str) -> Result<(), String> {
        if text.len() > MAX_TEXT_BYTES {
            return Err("Text update exceeds the script budget".into());
        }
        let id = self.node_id(handle)?;
        let mut children = self.element(handle)?.children();
        let child = children.next();
        if children.next().is_some() || child.is_some_and(|node| !node.value().is_text()) {
            return Err("Text updates require a text-only element".into());
        }
        if self.read_text(handle)? == text {
            return Ok(());
        }
        let child = child.map(|node| node.id());
        let text = Text { text: text.into() };
        let tree = &mut self.update().tree;
        if let Some(child) = child {
            *tree.get_mut(child).ok_or("Missing text node")?.value() = Node::Text(text);
        } else {
            tree.get_mut(id)
                .ok_or("Missing element")?
                .append(Node::Text(text));
        }
        Ok(())
    }

    pub fn class(&mut self, handle: u32, token: &str, action: &str) -> Result<bool, String> {
        if !valid_key(token) || token.chars().any(char::is_whitespace) {
            return Err("Invalid class token".into());
        }
        let old = self.element(handle)?.attr("class").unwrap_or("");
        let mut classes: Vec<&str> = old.split_ascii_whitespace().collect();
        let contains = classes.contains(&token);
        match action {
            "contains" => return Ok(contains),
            "add" if !contains => classes.push(token),
            "remove" if contains => classes.retain(|class| *class != token),
            "add" | "remove" => return Ok(contains),
            _ => return Err("Unsupported class operation".into()),
        }
        let value = classes.join(" ");
        if value.len() > MAX_INLINE_BYTES {
            return Err("Class list exceeds the script budget".into());
        }
        self.set_attr(handle, "class", &value)?;
        Ok(action == "add")
    }

    pub fn style(&mut self, handle: u32, name: &str, value: &str) -> Result<(), String> {
        if !matches!(name, "width" | "height") || !valid_length(value) {
            return Err(
                "Supported style updates are width and height in px, percent, or auto".into(),
            );
        }
        let old = self.element(handle)?.attr("style").unwrap_or("");
        let new = replace_style(old, name, value);
        if new.len() > MAX_INLINE_BYTES {
            return Err("Inline style exceeds the script budget".into());
        }
        if new != old {
            self.set_attr(handle, "style", &new)?;
        }
        Ok(())
    }

    fn set_attr(&mut self, handle: u32, name: &str, value: &str) -> Result<(), String> {
        let id = self.node_id(handle)?;
        let element = self.element(handle)?;
        let name = QualName::new(None, ns!(), name.into());
        let mut attrs: Vec<_> = element
            .value()
            .attrs
            .iter()
            .filter(|(old, _)| old != &name)
            .map(|(old, value)| Attribute {
                name: old.clone(),
                value: value.as_ref().into(),
            })
            .collect();
        attrs.push(Attribute {
            name,
            value: value.into(),
        });
        let replacement = Element::new(element.value().name.clone(), attrs);
        *self
            .update()
            .tree
            .get_mut(id)
            .ok_or("Missing element")?
            .value() = Node::Element(replacement);
        Ok(())
    }

    pub fn animate(
        &mut self,
        handle: u32,
        values: (u32, i32, i32, f32, f32),
    ) -> Result<(), String> {
        let (duration, from_x, to_x, from_opacity, to_opacity) = values;
        let element = self.element(handle)?;
        let id = element
            .value()
            .id()
            .filter(|id| valid_key(id))
            .ok_or("Animation target needs an element ID")?;
        if self.find_id(id) != Some(handle)
            || !(1..=60_000).contains(&duration)
            || from_x.unsigned_abs() > 4096
            || to_x.unsigned_abs() > 4096
            || !(0. ..=1.).contains(&from_opacity)
            || !(0. ..=1.).contains(&to_opacity)
            || self.motion.is_some()
        {
            return Err("Animation exceeds the local API bounds".into());
        }
        self.motion = Some(Motion {
            id: id.into(),
            duration,
            from_x,
            to_x,
            from_opacity,
            to_opacity,
        });
        Ok(())
    }

    pub fn motion(&mut self) -> Option<Motion> {
        self.motion.take()
    }
}

pub(super) fn valid_key(value: &str) -> bool {
    !value.is_empty() && value.len() <= MAX_KEY_BYTES && !value.chars().any(char::is_control)
}

fn valid_selector_name(value: &str) -> bool {
    valid_key(value)
        && value
            .chars()
            .all(|c| c.is_alphanumeric() || matches!(c, '-' | '_'))
}

fn valid_length(value: &str) -> bool {
    if matches!(value, "auto" | "0") {
        return true;
    }
    if value.len() > 24 {
        return false;
    }
    let number = value.strip_suffix("px").or_else(|| value.strip_suffix('%'));
    number
        .and_then(|number| number.parse::<f32>().ok())
        .is_some_and(|number| (0. ..=16_384.).contains(&number))
}

fn replace_style(style: &str, name: &str, value: &str) -> String {
    let mut parser = Parser::new(style);
    let mut result = String::with_capacity(style.len() + name.len() + value.len() + 2);
    while !parser.is_exhausted() {
        let declaration =
            parser.parse_until_before(Delimiter::Semicolon, |p| -> Result<_, ParseError<()>> {
                let start = p.position();
                let prop = p.try_parse(|p| {
                    p.expect_ident_cloned()
                        .map(|property| property.eq_ignore_ascii_case(name))
                });
                while p.next_including_whitespace_and_comments().is_ok() {}
                Ok((prop.unwrap_or(false), p.slice_from(start).trim()))
            });
        if let Ok((false, segment)) = declaration
            && !segment.is_empty()
        {
            result.push_str(segment);
            result.push(';');
        }
        let _ = parser.try_parse(|p| p.expect_semicolon());
    }
    result.push_str(name);
    result.push(':');
    result.push_str(value);
    result
}
