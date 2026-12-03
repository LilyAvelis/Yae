//! A reading view for the HTML returned by MediaWiki's article endpoint.

use html5ever::{QualName, ns};
use scraper::{
    ElementRef, Html, Node, Selector,
    node::{Element, Text},
};
use std::collections::HashMap;

const STYLES: &str = r#"
html { background: #e6edec; }
body {
  box-sizing: border-box; width: 900px; max-width: 100%; margin: 0 auto;
  padding: 48px 66px 66px; background: #fcfcf7; color: #233839;
  font-family: "Segoe UI", system-ui; font-size: 19px; line-height: 31px;
  overflow-wrap: anywhere;
}
header { margin-bottom: 28px; padding-bottom: 19px; border-bottom: 1px solid #cddbd6; }
header p { color: #526f6c; font-size: 15px; line-height: 22px; margin: 0; }
h1, h2, h3, h4 { font-family: Georgia, serif; font-weight: normal; color: #153a39; }
h1 { margin: 7px 0 0; font-size: 55px; line-height: 68px; }
h2 { margin: 26px 0 12px; font-size: 31px; line-height: 42px; }
h3, h4 { margin: 18px 0 8px; font-size: 24px; line-height: 33px; }
p { margin: 0 0 15px; }
ul, ol { margin: 4px 0 15px; padding-left: 24px; }
li { margin-bottom: 5px; }
a { color: #196b69; }
table, figure, sup.reference, .hatnote, .metadata { display: none; }
"#;

pub(super) fn article(html: &[u8]) -> Result<Html, String> {
    let source = std::str::from_utf8(html).map_err(|_| "The article must be UTF-8")?;
    let mut doc = Html::parse_document(source);
    let body = doc
        .select(&Selector::parse("body.parsoid-body").unwrap())
        .next()
        .ok_or("MediaWiki article body is missing")?
        .id();
    let title: String = doc
        .select(&Selector::parse("head title").unwrap())
        .next()
        .ok_or("MediaWiki article title is missing")?
        .text()
        .flat_map(str::chars)
        .take(160)
        .collect();
    if title.trim().is_empty() {
        return Err("MediaWiki article title is empty".into());
    }
    let head = doc
        .select(&Selector::parse("head").unwrap())
        .next()
        .unwrap()
        .id();
    let styles: Vec<_> = doc
        .select(&Selector::parse("style").unwrap())
        .map(|style| style.id())
        .collect();
    for id in styles {
        doc.tree.get_mut(id).unwrap().detach();
    }
    let items = Selector::parse("ul > li, ol > li").unwrap();
    let mut numbered = HashMap::new();
    let markers: Vec<_> = doc
        .select(&items)
        .filter_map(|item| {
            let list = ElementRef::wrap(item.parent()?)?;
            let marker = if list.value().name() == "ol" {
                let index = numbered.entry(list.id()).or_insert(0);
                *index += 1;
                format!("{index}. ")
            } else {
                "• ".into()
            };
            Some((item.id(), marker))
        })
        .collect();
    for (id, marker) in markers {
        doc.tree.get_mut(id).unwrap().prepend(text(&marker));
    }
    doc.tree
        .get_mut(head)
        .unwrap()
        .append(element("style"))
        .append(text(STYLES));
    let mut body = doc.tree.get_mut(body).unwrap();
    let mut header = body.prepend(element("header"));
    header
        .append(element("p"))
        .append(text("Википедия · Режим чтения"));
    header.append(element("h1")).append(text(title.trim()));
    Ok(doc)
}

fn element(name: &str) -> Node {
    Node::Element(Element::new(
        QualName::new(None, ns!(html), name.into()),
        Vec::new(),
    ))
}

fn text(value: &str) -> Node {
    Node::Text(Text { text: value.into() })
}
