//! Minimal strict JSON parser and serializer using only the Rust standard library.

use std::collections::BTreeMap;
use std::fmt::{self, Write as _};

const MAX_DEPTH: usize = 64;

/// Parsed JSON value.
#[derive(Clone, Debug, PartialEq)]
pub(super) enum JsonValue {
    Null,
    Bool(bool),
    Int(i64),
    Float(f64),
    String(String),
    Array(Vec<Self>),
    Object(BTreeMap<String, Self>),
}

/// JSON parsing or encoding error.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct JsonError(String);

impl fmt::Display for JsonError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for JsonError {}

impl JsonError {
    fn new(message: impl Into<String>) -> Self {
        Self(message.into())
    }
}

/// Parse one complete JSON document.
pub(super) fn parse(input: &str) -> Result<JsonValue, JsonError> {
    let mut parser = Parser::new(input);
    parser.skip_ws();
    let value = parser.parse_value(0)?;
    parser.skip_ws();
    if parser.peek().is_some() {
        return Err(JsonError::new("unexpected trailing characters"));
    }
    Ok(value)
}

/// Serialize a JSON value into compact UTF-8 text.
pub(super) fn encode(value: &JsonValue) -> Result<String, JsonError> {
    let mut out = String::new();
    write_value(value, &mut out)?;
    Ok(out)
}

fn write_value(value: &JsonValue, out: &mut String) -> Result<(), JsonError> {
    match value {
        JsonValue::Null => out.push_str("null"),
        JsonValue::Bool(true) => out.push_str("true"),
        JsonValue::Bool(false) => out.push_str("false"),
        JsonValue::Int(n) => {
            write!(out, "{n}").map_err(|_| JsonError::new("failed to format integer"))?;
        }
        JsonValue::Float(x) => {
            if !x.is_finite() {
                return Err(JsonError::new("non-finite float cannot be encoded as JSON"));
            }
            write!(out, "{x}").map_err(|_| JsonError::new("failed to format float"))?;
        }
        JsonValue::String(s) => write_string(s, out)?,
        JsonValue::Array(items) => {
            out.push('[');
            for (idx, item) in items.iter().enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                write_value(item, out)?;
            }
            out.push(']');
        }
        JsonValue::Object(map) => {
            out.push('{');
            for (idx, (key, val)) in map.iter().enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                write_string(key, out)?;
                out.push(':');
                write_value(val, out)?;
            }
            out.push('}');
        }
    }
    Ok(())
}

fn write_string(text: &str, out: &mut String) -> Result<(), JsonError> {
    out.push('"');
    for ch in text.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0C}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c.is_control() => {
                write!(out, "\\u{:04x}", u32::from(c))
                    .map_err(|_| JsonError::new("failed to escape control char"))?;
            }
            c => out.push(c),
        }
    }
    out.push('"');
    Ok(())
}

struct Parser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Parser<'a> {
    const fn new(input: &'a str) -> Self {
        Self {
            bytes: input.as_bytes(),
            pos: 0,
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn next_byte(&mut self) -> Option<u8> {
        let byte = self.peek()?;
        self.pos = self.pos.saturating_add(1);
        Some(byte)
    }

    fn skip_ws(&mut self) {
        while matches!(self.peek(), Some(b' ' | b'\t' | b'\r' | b'\n')) {
            self.pos = self.pos.saturating_add(1);
        }
    }

    fn expect_literal(&mut self, lit: &[u8]) -> Result<(), JsonError> {
        for &expected in lit {
            if self.next_byte() != Some(expected) {
                return Err(JsonError::new("invalid literal"));
            }
        }
        Ok(())
    }

    fn parse_value(&mut self, depth: usize) -> Result<JsonValue, JsonError> {
        if depth > MAX_DEPTH {
            return Err(JsonError::new("JSON nesting depth exceeded"));
        }
        self.skip_ws();
        match self.peek() {
            Some(b'n') => {
                self.expect_literal(b"null")?;
                Ok(JsonValue::Null)
            }
            Some(b't') => {
                self.expect_literal(b"true")?;
                Ok(JsonValue::Bool(true))
            }
            Some(b'f') => {
                self.expect_literal(b"false")?;
                Ok(JsonValue::Bool(false))
            }
            Some(b'"') => self.parse_string().map(JsonValue::String),
            Some(b'[') => self.parse_array(depth.saturating_add(1)),
            Some(b'{') => self.parse_object(depth.saturating_add(1)),
            Some(b'-' | b'0'..=b'9') => self.parse_number(),
            Some(_) => Err(JsonError::new("unexpected character in JSON value")),
            None => Err(JsonError::new("unexpected end of JSON input")),
        }
    }

    fn parse_array(&mut self, depth: usize) -> Result<JsonValue, JsonError> {
        let _ = self.next_byte();
        let mut items = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            let _ = self.next_byte();
            return Ok(JsonValue::Array(items));
        }
        loop {
            items.push(self.parse_value(depth)?);
            self.skip_ws();
            match self.next_byte() {
                Some(b',') => {}
                Some(b']') => return Ok(JsonValue::Array(items)),
                _ => return Err(JsonError::new("expected ',' or ']' in JSON array")),
            }
        }
    }

    fn parse_object(&mut self, depth: usize) -> Result<JsonValue, JsonError> {
        let _ = self.next_byte();
        let mut map = BTreeMap::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            let _ = self.next_byte();
            return Ok(JsonValue::Object(map));
        }
        loop {
            self.skip_ws();
            if self.peek() != Some(b'"') {
                return Err(JsonError::new("expected string key in JSON object"));
            }
            let key = self.parse_string()?;
            self.skip_ws();
            if self.next_byte() != Some(b':') {
                return Err(JsonError::new("expected ':' after JSON object key"));
            }
            let val = self.parse_value(depth)?;
            map.insert(key, val);
            self.skip_ws();
            match self.next_byte() {
                Some(b',') => {}
                Some(b'}') => return Ok(JsonValue::Object(map)),
                _ => return Err(JsonError::new("expected ',' or '}' in JSON object")),
            }
        }
    }

    fn parse_string(&mut self) -> Result<String, JsonError> {
        let _ = self.next_byte();
        let mut out = String::new();
        loop {
            let start = self.pos;
            while let Some(b) = self.peek() {
                if b == b'"' || b == b'\\' || b < 0x20 {
                    break;
                }
                self.pos = self.pos.saturating_add(1);
            }
            if let Some(chunk) = self.bytes.get(start..self.pos) {
                let text =
                    std::str::from_utf8(chunk).map_err(|_| JsonError::new("invalid UTF-8"))?;
                out.push_str(text);
            }
            match self.next_byte() {
                Some(b'"') => return Ok(out),
                Some(b'\\') => out.push(self.parse_escape()?),
                Some(_) => return Err(JsonError::new("unescaped control character in string")),
                None => return Err(JsonError::new("unterminated JSON string")),
            }
        }
    }

    fn parse_escape(&mut self) -> Result<char, JsonError> {
        match self.next_byte() {
            Some(b'"') => Ok('"'),
            Some(b'\\') => Ok('\\'),
            Some(b'/') => Ok('/'),
            Some(b'b') => Ok('\u{08}'),
            Some(b'f') => Ok('\u{0C}'),
            Some(b'n') => Ok('\n'),
            Some(b'r') => Ok('\r'),
            Some(b't') => Ok('\t'),
            Some(b'u') => self.parse_unicode_escape(),
            _ => Err(JsonError::new("invalid JSON escape sequence")),
        }
    }

    fn parse_unicode_escape(&mut self) -> Result<char, JsonError> {
        let first = self.parse_hex4()?;
        if (0xD800..=0xDBFF).contains(&first) {
            if self.next_byte() != Some(b'\\') || self.next_byte() != Some(b'u') {
                return Err(JsonError::new("missing low surrogate escape"));
            }
            let second = self.parse_hex4()?;
            if !(0xDC00..=0xDFFF).contains(&second) {
                return Err(JsonError::new("invalid low surrogate"));
            }
            let hi = u32::from(first.saturating_sub(0xD800));
            let lo = u32::from(second.saturating_sub(0xDC00));
            let code = 0x10000_u32.saturating_add(hi << 10).saturating_add(lo);
            return char::from_u32(code).ok_or_else(|| JsonError::new("invalid unicode scalar"));
        }
        char::from_u32(u32::from(first)).ok_or_else(|| JsonError::new("invalid unicode scalar"))
    }

    fn parse_hex4(&mut self) -> Result<u16, JsonError> {
        let mut acc: u16 = 0;
        for _ in 0..4 {
            let digit = match self.next_byte() {
                Some(b @ b'0'..=b'9') => u16::from(b.saturating_sub(b'0')),
                Some(b @ b'a'..=b'f') => u16::from(b.saturating_sub(b'a')).saturating_add(10),
                Some(b @ b'A'..=b'F') => u16::from(b.saturating_sub(b'A')).saturating_add(10),
                _ => return Err(JsonError::new("invalid hex digit in \\u escape")),
            };
            acc = (acc << 4).saturating_add(digit);
        }
        Ok(acc)
    }

    fn parse_number(&mut self) -> Result<JsonValue, JsonError> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            let _ = self.next_byte();
        }
        match self.next_byte() {
            Some(b'0') => {}
            Some(b'1'..=b'9') => {
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    let _ = self.next_byte();
                }
            }
            _ => return Err(JsonError::new("invalid JSON number")),
        }
        let mut is_float = false;
        if self.peek() == Some(b'.') {
            is_float = true;
            let _ = self.next_byte();
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(JsonError::new("expected digit after decimal point"));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                let _ = self.next_byte();
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            is_float = true;
            let _ = self.next_byte();
            if matches!(self.peek(), Some(b'+' | b'-')) {
                let _ = self.next_byte();
            }
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(JsonError::new("expected digit in exponent"));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                let _ = self.next_byte();
            }
        }
        let slice = self
            .bytes
            .get(start..self.pos)
            .ok_or_else(|| JsonError::new("invalid number slice"))?;
        let text =
            std::str::from_utf8(slice).map_err(|_| JsonError::new("invalid number UTF-8"))?;
        if is_float {
            let val = text
                .parse::<f64>()
                .map_err(|_| JsonError::new("invalid float literal"))?;
            Ok(JsonValue::Float(val))
        } else {
            let val = text
                .parse::<i64>()
                .map_err(|_| JsonError::new("integer literal out of range"))?;
            Ok(JsonValue::Int(val))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{JsonError, JsonValue, encode, parse};

    #[test]
    fn roundtrips_nested_object() -> Result<(), JsonError> {
        let raw = r#"{"ok":true,"n":-42,"s":"a\"b\n\u4e2d","a":[null,false,1]}"#;
        let parsed = parse(raw)?;
        let encoded = encode(&parsed)?;
        let reparsed = parse(&encoded)?;
        assert_eq!(parsed, reparsed);
        Ok(())
    }

    #[test]
    fn rejects_trailing_garbage() {
        assert!(parse(r#"{"a":1} extra"#).is_err());
        assert!(parse("01").is_err());
        assert_eq!(parse("null").ok(), Some(JsonValue::Null));
    }
}
