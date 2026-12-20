use std::collections::BTreeMap;

#[derive(Debug, Clone)]
pub(crate) enum JsonVal {
    Obj(BTreeMap<String, JsonVal>),
    Arr(Vec<JsonVal>),
    Str(String),
    Num(u64),
    Bool,
    Null,
}

impl JsonVal {
    pub(crate) fn as_object(&self) -> Option<&BTreeMap<String, JsonVal>> {
        match self {
            JsonVal::Obj(m) => Some(m),
            _ => None,
        }
    }
    pub(crate) fn as_array(&self) -> Option<&[JsonVal]> {
        match self {
            JsonVal::Arr(a) => Some(a),
            _ => None,
        }
    }
    pub(crate) fn as_str(&self) -> Option<&str> {
        match self {
            JsonVal::Str(s) => Some(s),
            _ => None,
        }
    }
    pub(crate) fn as_usize(&self) -> Option<usize> {
        match self {
            JsonVal::Num(n) => usize::try_from(*n).ok(),
            _ => None,
        }
    }
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonParser<'a> {
    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() && matches!(self.bytes[self.pos], b' ' | b'\n' | b'\r' | b'\t') {
            self.pos += 1;
        }
    }

    fn peek(&mut self) -> Option<u8> {
        self.skip_ws();
        self.bytes.get(self.pos).copied()
    }

    fn parse_val(&mut self) -> Result<JsonVal, String> {
        match self.peek() {
            Some(b'{') => self.parse_obj().map(JsonVal::Obj),
            Some(b'[') => self.parse_arr().map(JsonVal::Arr),
            Some(b'"') => self.parse_str().map(JsonVal::Str),
            Some(b't') => self.expect_bytes(b"true").map(|_| JsonVal::Bool),
            Some(b'f') => self.expect_bytes(b"false").map(|_| JsonVal::Bool),
            Some(b'n') => self.expect_bytes(b"null").map(|_| JsonVal::Null),
            Some(c) if c.is_ascii_digit() => self.parse_num().map(JsonVal::Num),
            other => Err(format!("unexpected JSON byte {:?}", other.map(|b| b as char))),
        }
    }

    fn expect_bytes(&mut self, expected: &[u8]) -> Result<(), String> {
        self.skip_ws();
        if self.bytes[self.pos..].starts_with(expected) {
            self.pos += expected.len();
            Ok(())
        } else {
            Err("unexpected JSON literal".to_string())
        }
    }

    fn parse_str(&mut self) -> Result<String, String> {
        self.skip_ws();
        if self.bytes.get(self.pos) != Some(&b'"') {
            return Err("expected '\"'".to_string());
        }
        self.pos += 1;
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            self.pos += 1;
            if b == b'"' {
                return Ok(out);
            }
            if b == b'\\' {
                let esc = *self.bytes.get(self.pos).ok_or("dangling escape")?;
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let slice = self.bytes.get(self.pos..self.pos + 4).ok_or("short \\u")?;
                        let hex = std::str::from_utf8(slice).map_err(|_| "bad \\u")?;
                        self.pos += 4;
                        let code = u32::from_str_radix(hex, 16).map_err(|_| "bad hex")?;
                        out.push(char::from_u32(code).unwrap_or('\u{FFFD}'));
                    }
                    other => out.push(other as char),
                }
            } else {
                let start = self.pos - 1;
                while self.pos < self.bytes.len() && !matches!(self.bytes[self.pos], b'"' | b'\\') {
                    self.pos += 1;
                }
                let s = std::str::from_utf8(&self.bytes[start..self.pos]).map_err(|_| "bad UTF-8")?;
                out.push_str(s);
            }
        }
        Err("unterminated JSON string".to_string())
    }

    fn parse_num(&mut self) -> Result<u64, String> {
        self.skip_ws();
        let start = self.pos;
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_digit() {
            self.pos += 1;
        }
        let s = std::str::from_utf8(&self.bytes[start..self.pos]).map_err(|_| "bad num")?;
        s.parse::<u64>().map_err(|_| format!("invalid integer {}", s))
    }

    fn parse_arr(&mut self) -> Result<Vec<JsonVal>, String> {
        self.skip_ws();
        self.pos += 1;
        let mut items = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(items);
        }
        loop {
            items.push(self.parse_val()?);
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(items);
                }
                _ => return Err("expected ',' or ']' in JSON array".to_string()),
            }
        }
    }

    fn parse_obj(&mut self) -> Result<BTreeMap<String, JsonVal>, String> {
        self.skip_ws();
        if self.bytes.get(self.pos) != Some(&b'{') {
            return Err("expected '{'".to_string());
        }
        self.pos += 1;
        let mut map = BTreeMap::new();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(map);
        }
        loop {
            let k = self.parse_str()?;
            if self.peek() != Some(b':') {
                return Err("expected ':' in JSON object".to_string());
            }
            self.pos += 1;
            let v = self.parse_val()?;
            map.insert(k, v);
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(map);
                }
                _ => return Err("expected ',' or '}' in JSON object".to_string()),
            }
        }
    }
}

pub(crate) fn parse_json_object(s: &str) -> Result<BTreeMap<String, JsonVal>, String> {
    let mut p = JsonParser { bytes: s.as_bytes(), pos: 0 };
    p.parse_obj()
}
