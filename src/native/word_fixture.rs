use std::fmt::Write;

pub(super) const QUERIES: [&str; 7] = [
    "красный",
    "orange",
    "жёлтый",
    "green",
    "синий",
    "indigo",
    "фиолетовый",
];

const SEPARATORS: &[&str] = &[" ", ", ", ". ", " — ", "… ", "\n", " / ", "; ", " 🗂 "];
const VOCABULARY: &[&str] = &[
    "бумага",
    "вода",
    "картотека",
    "небо",
    "маркер",
    "искра",
    "архив",
    "лес",
    "день",
    "лето",
    "вечер",
    "сад",
    "папка",
    "глина",
    "зелёный",
    "окно",
    "карта",
    "ветер",
    "бумажный",
    "камень",
    "книга",
    "пейзаж",
    "город",
    "слепок",
    "стекло",
    "нить",
    "камера",
    "горизонт",
    "погода",
    "река",
    "улица",
    "море",
    "сюжет",
    "файл",
    "лист",
    "зарисовка",
    "чашка",
    "облако",
    "формула",
    "просвет",
    "фонарь",
    "Синий",
    "Красный",
    "жёлтый2",
    "синий_лёд",
    "красныйСнег",
    "фиолетовый7",
    "Blue",
    "Orange",
    "orangeade",
    "green_blue",
    "indigo2",
    "indigo_blue",
    "Indigo",
    "draft",
    "archive",
    "street",
    "reed",
    "tide",
    "frame",
    "shadow",
    "glass",
    "ribbon",
    "paint",
    "map",
    "leaf",
    "ink",
    "branch",
    "stone",
    "folder",
    "screen",
    "cloud",
    "brush",
    "coast",
    "studio",
    "mirror",
    "book",
    "block",
    "window",
    "trail",
    "signal",
    "chart",
    "label",
    "index",
    "canvas",
    "print",
    "lamp",
];

/// Produces exactly `words` tokens. Six colors recur at fixed intervals with mixed
/// frequencies. `indigo` appears only in longer or differently cased tokens.
/// The rest are ordinary words and recurring IDs with a vocabulary of up to 4096 IDs.
pub(super) fn corpus(words: usize) -> String {
    let mut text = String::with_capacity(words.saturating_mul(12));
    for index in 0..words {
        if index != 0 {
            text.push_str(SEPARATORS[(index % SEPARATORS.len() + index / 37) % SEPARATORS.len()]);
        }

        let color = match index {
            i if i % 307 == 3 => Some("orange"),
            i if i % 101 == 7 => Some("фиолетовый"),
            i if i % 41 == 5 => Some("жёлтый"),
            i if i % 23 == 2 => Some("green"),
            i if i % 17 == 1 => Some("красный"),
            i if i % 11 == 0 => Some("синий"),
            _ => None,
        };
        if let Some(color) = color {
            text.push_str(color);
        } else if index % 19 == 13 {
            let id = index.wrapping_mul(47) & 0xfff;
            write!(text, "трек_{id:04x}").expect("formatting into a String cannot fail");
        } else {
            let word = (index % VOCABULARY.len() * 43 + index / 29) % VOCABULARY.len();
            text.push_str(VOCABULARY[word]);
        }
    }
    text
}

fn word_char(character: char) -> bool {
    character.is_alphanumeric() || character == '_'
}

/// Case-sensitive search with UTF-8 byte offsets. A word is a maximal run of
/// Unicode alphanumeric characters or underscores. Queries must be single words.
pub(super) fn scan(text: &str, query: &str) -> Vec<u32> {
    assert!(
        text.len() <= u32::MAX as usize,
        "text exceeds the u32 byte-offset range"
    );
    if query.is_empty() || !query.chars().all(word_char) {
        return Vec::new();
    }

    text.match_indices(query)
        .filter(|&(start, found)| {
            let before = text[..start].chars().next_back();
            let after = text[start + found.len()..].chars().next();
            !before.is_some_and(word_char) && !after.is_some_and(word_char)
        })
        .map(|(start, _)| start as u32)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn byte_offsets_and_unicode_boundaries() {
        let text = "Жё, red! x_red redπ «red» красный red.";
        assert_eq!(scan(text, "red"), vec![6, 25, 46]);
        assert_eq!(
            scan("жёлтый—жёлтый Жёлтый жёлтый2 _жёлтый ２жёлтый", "жёлтый"),
            vec![0, 15]
        );
        assert_eq!(scan("г_1 г _1 (г_1) |г_12", "г_1"), vec![0, 12]);
    }

    #[test]
    fn excludes_substrings_and_invalid_queries() {
        assert_eq!(
            scan(
                "blue_blue bluefish blueberry blue-blue 蓝blue BLUE Blue",
                "blue"
            ),
            vec![29, 34]
        );
        assert_eq!(scan("red\u{301}", "red"), vec![0]);
        assert!(scan("blue-blue", "blue-blue").is_empty());
        assert!(scan("blue", "").is_empty());
    }

    #[test]
    fn corpus_has_exact_token_count_and_intended_color_skew() {
        assert!(corpus(0).is_empty());
        let text = corpus(4096);
        assert_eq!(
            text.split(|c| !word_char(c))
                .filter(|word| !word.is_empty())
                .count(),
            4096
        );
        assert!(text.contains("indigo"));
        assert!(scan(&text, "indigo").is_empty());
        assert!(
            QUERIES
                .iter()
                .filter(|&&word| word != "indigo")
                .all(|word| !scan(&text, word).is_empty())
        );
        assert!(scan(&text, "синий").len() > scan(&text, "orange").len() * 10);
    }
}
