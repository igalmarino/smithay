//! Decoding of `COMPOUND_TEXT`, the encoding of the text properties (`WM_NAME`) of clients that
//! don't set the UTF-8 ones, for what Latin-1 can't write.
//!
//! X.Org's "Compound Text Encoding": ISO 2022 with two halves of the byte range, GL (0x21 to 0x7e)
//! and GR (0xa1 to 0xfe), each showing a character set that escape sequences choose.

use encoding_rs::{
    EUC_JP, EUC_KR, Encoding, GBK, ISO_8859_2, ISO_8859_3, ISO_8859_4, ISO_8859_5, ISO_8859_6, ISO_8859_7,
    ISO_8859_8, ISO_8859_10, ISO_8859_13, ISO_8859_14, ISO_8859_15, ISO_8859_16, UTF_8, WINDOWS_1252,
    WINDOWS_1254,
};

const ESC: u8 = 0x1b;

/// What a half of the byte range shows, as the encoding that has it in its upper half.
#[derive(Clone, Copy)]
enum Charset {
    Ascii,
    /// Read with the top bit of each byte set.
    High(&'static Encoding),
    Unknown,
}

/// The right half of a part of ISO 8859 (`ESC - F`).
fn iso_8859(last: u8) -> Charset {
    Charset::High(match last {
        // Latin-1 and Latin-5, whose supersets these are
        b'A' => WINDOWS_1252,
        b'M' => WINDOWS_1254,
        b'B' => ISO_8859_2,
        b'C' => ISO_8859_3,
        b'D' => ISO_8859_4,
        b'L' => ISO_8859_5,
        b'G' => ISO_8859_6,
        b'F' => ISO_8859_7,
        b'H' => ISO_8859_8,
        b'V' => ISO_8859_10,
        b'Y' => ISO_8859_13,
        b'_' => ISO_8859_14,
        b'b' => ISO_8859_15,
        b'f' => ISO_8859_16,
        _ => return Charset::Unknown,
    })
}

/// A set of two-byte characters (`ESC $ ( F`, `ESC $ ) F`).
fn two_bytes(last: u8) -> Charset {
    Charset::High(match last {
        b'A' => GBK,
        b'B' => EUC_JP,
        b'C' => EUC_KR,
        _ => return Charset::Unknown,
    })
}

pub(super) fn decode(mut bytes: &[u8]) -> String {
    let mut text = String::new();
    let (mut left, mut right) = (Charset::Ascii, iso_8859(b'A'));
    while let Some(&first) = bytes.first() {
        if first == ESC {
            // Intermediate bytes, then a final one.
            let end = bytes[1..]
                .iter()
                .position(|byte| !(0x20..=0x2f).contains(byte))
                .map_or(bytes.len(), |end| end + 2);
            let sequence = &bytes[1..end];
            bytes = &bytes[end..];
            match *sequence {
                [b'(', b'B'] => left = Charset::Ascii,
                [b'(', _] => left = Charset::Unknown,
                [b')', _] => right = Charset::Unknown,
                [b'-', last] => right = iso_8859(last),
                [b'$', b'(', last] => left = two_bytes(last),
                [b'$', b')', last] => right = two_bytes(last),
                // UTF-8, up to `ESC % @`
                [b'%', b'G'] => {
                    let end = bytes
                        .windows(3)
                        .position(|end| end == [ESC, b'%', b'@'])
                        .unwrap_or(bytes.len());
                    text.push_str(&UTF_8.decode_without_bom_handling(&bytes[..end]).0);
                    bytes = bytes.get(end + 3..).unwrap_or_default();
                }
                // Text in an encoding of its own, its length in the two bytes after
                [b'%', b'/', _] => {
                    let length = match *bytes {
                        [high, low, ..] => usize::from(high & 0x7f) * 128 + usize::from(low & 0x7f),
                        _ => 0,
                    };
                    text.push(char::REPLACEMENT_CHARACTER);
                    bytes = bytes.get(2 + length..).unwrap_or_default();
                }
                // The writing direction, and what else there may be
                _ => {}
            }
            continue;
        }
        // As far as one character set goes. Controls and spaces are ASCII's.
        let kind = |byte: u8| (byte >= 0x80, byte & 0x7f > 0x20 && byte != 0x7f);
        let end = bytes
            .iter()
            .position(|&byte| byte == ESC || kind(byte) != kind(first))
            .unwrap_or(bytes.len());
        let (run, rest) = bytes.split_at(end);
        bytes = rest;
        let charset = match kind(first) {
            (true, _) => right,
            (false, true) => left,
            (false, false) => Charset::Ascii,
        };
        match charset {
            Charset::Ascii => text.extend(run.iter().map(|&byte| char::from(byte))),
            Charset::High(encoding) => {
                let run: Vec<u8> = run.iter().map(|byte| byte | 0x80).collect();
                text.push_str(&encoding.decode_without_bom_handling(&run).0);
            }
            Charset::Unknown => text.push(char::REPLACEMENT_CHARACTER),
        }
    }
    text
}

#[cfg(test)]
mod tests {
    use super::decode;

    #[test]
    fn latin_1_without_escapes() {
        assert_eq!(decode(b"Untitled 1 - \xa9 2026"), "Untitled 1 - \u{a9} 2026");
    }

    #[test]
    fn utf_8_between_escapes() {
        assert_eq!(
            decode("Untitled 1 \x1b%G\u{2013}\x1b%@ Writer".as_bytes()),
            "Untitled 1 \u{2013} Writer"
        );
        assert_eq!(decode("\x1b%G\u{2013}".as_bytes()), "\u{2013}", "never ended");
    }

    #[test]
    fn other_character_sets() {
        // Polish, in the right half; back to Latin-1
        assert_eq!(decode(b"\x1b-B\xb1\xe6 \x1b-A\xe9"), "\u{105}\u{107} \u{e9}");
        // Chinese (GB 2312), in either half
        assert_eq!(decode(b"\x1b$)A\xd6\xd0\xce\xc4 a"), "\u{4e2d}\u{6587} a");
        assert_eq!(decode(b"\x1b$(A\x56\x50\x4e\x44\x1b(B a"), "\u{4e2d}\u{6587} a");
        // Japanese (JIS X 0208) and Korean (KS C 5601)
        assert_eq!(decode(b"\x1b$(B\x46\x7c\x4b\x5c"), "\u{65e5}\u{672c}");
        assert_eq!(decode(b"\x1b$)C\xc7\xd1"), "\u{d55c}");
    }

    #[test]
    fn whats_cut_or_unknown_doesnt_stop_it() {
        for cut in [&b"a\x1b"[..], b"a\x1b%", b"a\x1b$(", b"a\x1b%/", b"a\x1b-"] {
            assert_eq!(decode(cut), "a");
        }
        assert_eq!(decode(b"a\x1b%/1\x80\x84ab\x02cb"), "a\u{fffd}b");
        assert_eq!(decode(b"\x1b)I\xb1\xb2 b"), "\u{fffd} b");
    }
}
