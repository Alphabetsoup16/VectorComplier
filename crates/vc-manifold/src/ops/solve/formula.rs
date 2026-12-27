//! Lower a complete infix expression to the same checked postfix language as bits.
struct Parser<'a> {
    rest: &'a str,
    output: Vec<&'a str>,
}

impl Parser<'_> {
    fn take(&mut self, token: &str) -> bool {
        self.rest = self.rest.trim_start();
        if let Some(tail) = self.rest.strip_prefix(token) {
            self.rest = tail;
            true
        } else {
            false
        }
    }

    fn expression(&mut self, min: u8, depth: u8) -> Option<()> {
        if depth > 32 {
            return None;
        }
        if self.take("~") {
            self.expression(7, depth + 1)?;
            self.output.push("not");
        } else {
            let count = self.take("popcount") || self.take("popcnt");
            if self.take("(") {
                self.expression(0, depth + 1)?;
                if !self.take(")") {
                    return None;
                }
                if count {
                    self.output.push("popcnt");
                }
            } else if count {
                return None;
            } else if self.rest.starts_with(['x', 'y', 'z', 'w']) {
                self.output.push(&self.rest[..1]);
                self.rest = &self.rest[1..];
            } else {
                let start = self.rest;
                let signed = self.take("-") || self.take("+");
                let len = self.rest.bytes().take_while(u8::is_ascii_digit).count();
                if len == 0 {
                    return None;
                }
                let number = &start[..len + usize::from(signed)];
                number.parse::<i32>().ok()?;
                self.output.push(number);
                self.rest = &self.rest[len..];
            }
        }
        while let Some((_, prec, op)) = OPS
            .iter()
            .find(|(symbol, p, _)| *p >= min && self.take(symbol))
        {
            self.expression(prec + 1, depth + 1)?;
            self.output.push(op);
        }
        Some(())
    }
}

pub(super) fn parse(input: &str) -> Option<String> {
    let mut parser = Parser {
        rest: input,
        output: Vec::new(),
    };
    parser.expression(0, 0)?;
    parser
        .rest
        .trim()
        .is_empty()
        .then(|| parser.output.join(" "))
}

// Left associative, with the usual integer operator precedence.
const OPS: [(&str, u8, &str); 8] = [
    ("|", 1, "or"),
    ("^", 2, "xor"),
    ("&", 3, "and"),
    ("<<", 4, "shl"),
    (">>", 4, "shr"),
    ("+", 5, "add"),
    ("-", 5, "sub"),
    ("*", 6, "mul"),
];

#[cfg(test)]
mod tests {
    use super::parse;
    #[test]
    fn precedence_and_limits() {
        for (input, expected) in [
            ("x-y-z", "x y sub z sub"),
            ("x+y*z<<2&7^w|1", "x y z mul add 2 shl 7 and w xor 1 or"),
            ("popcount((x ^ y) & ~z)", "x y xor z not and popcnt"),
            ("-2147483648 >> 31", "-2147483648 31 shr"),
            ("x - -2", "x -2 sub"),
            ("x + +2", "x +2 add"),
        ] {
            assert_eq!(parse(input).as_deref(), Some(expected));
        }
        for bad in [
            "x/y",
            "x**2",
            "x&&y",
            "popcount()",
            "(x",
            "x)",
            "x +",
            "x y",
            "x+2147483648",
            "x; y",
            "x²",
            "x=3",
            "popcount x",
            "x + 1 trailing",
        ] {
            assert!(parse(bad).is_none(), "{bad}");
        }
        assert!(parse(&format!("{}x", "~".repeat(40))).is_none());
    }
}
