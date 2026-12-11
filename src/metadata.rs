use std::io::Read;

use peekread::{BufPeekReader, detail::PeekReadImpl};

use crate::serialize::{
  Parse, ParseResult, expect_str, has_str_then, read_until, read_until_maybe_end,
};

struct Page {
  title: String,
  id: usize,
  restrictions: Option<Restrictions>,
  revision: Revision,
}

impl Parse for Page {
  fn parse<R: Read>(reader: &mut BufPeekReader<R>) -> ParseResult<Self> {
    expect_str(reader, "  <page>\n    <title>");
    let title = read_until(reader, b'<');
    expect_str(reader, "</title>\n    <id>");
    let id = read_until(reader, b'<').parse().unwrap();
    expect_str(reader, "</id>\n");

    let restrictions = if has_str_then(reader, "    <restrictions>") {
      let text = read_until(reader, b'<');
      expect_str(reader, "</restrictions>\n");
      Some(Restrictions { text })
    } else {
      None
    };

    match Revision::parse(reader) {
      ParseResult::Some(revision) => ParseResult::Some(Page {
        title,
        id,
        restrictions,
        revision,
      }),
      ParseResult::Last(revision) => ParseResult::Last(Page {
        title,
        id,
        restrictions,
        revision,
      }),
    }
  }
}

struct Restrictions {
  text: String,
}

struct Revision {
  id: usize,
  timestamp: Timestamp,
  contributor: Contributor,
  minor: bool,
  comment: Option<String>,
  text: String,
}

impl Parse for Revision {
  fn parse<R: Read>(reader: &mut BufPeekReader<R>) -> ParseResult<Self> {
    expect_str(reader, "    <revision>\n      <id>");
    let id = read_until(reader, b'<').parse().unwrap();
    expect_str(reader, "</id>\n      <timestamp>");
    let timestamp = Timestamp::parse(reader).unwrap();
    expect_str(reader, "</timestamp>\n      <contributor>\n        ");

    let contributor = if has_str_then(reader, "<username>") {
      let name = read_until(reader, b'<');
      expect_str(reader, "</username>\n        <id>");
      let id = read_until(reader, b'<').parse().unwrap();
      expect_str(reader, "</id>\n      </contributor>\n      ");
      Contributor::User { name, id }
    } else {
      expect_str(reader, "<ip>");
      let ip = Ip::parse(reader).unwrap();
      expect_str(reader, "</ip>\n      </contributor>\n      ");
      Contributor::Ip { ip }
    };

    let minor = has_str_then(reader, "<minor />\n      ");
    let comment = if has_str_then(reader, "<comment>") {
      let text = read_until(reader, b'<');
      expect_str(reader, "</comment>\n      ");
      Some(text)
    } else {
      None
    };

    expect_str(reader, r#"<text xml:space="preserve">"#);
    let text = read_until_maybe_end(reader, b'<');
    expect_str(reader, "</text>\n    </revision>\n");

    match text {
      ParseResult::Some(text) => ParseResult::Some(Revision {
        id,
        timestamp,
        contributor,
        minor,
        comment,
        text,
      }),
      ParseResult::Last(text) => ParseResult::Last(Revision {
        id,
        timestamp,
        contributor,
        minor,
        comment,
        text,
      }),
    }
  }
}

struct Timestamp {
  text: String,
}

impl Parse for Timestamp {
  fn parse<R: Read>(reader: &mut BufPeekReader<R>) -> ParseResult<Self> {
    let text = read_until(reader, b'<');
    ParseResult::Some(Self { text })
  }
}

enum Contributor {
  User { name: String, id: usize },
  Ip { ip: Ip },
}

struct Ip {
  octets: [u8; 4],
}

impl Parse for Ip {
  fn parse<R: Read>(reader: &mut BufPeekReader<R>) -> ParseResult<Self> {
    ParseResult::Some(Self {
      octets: [
        read_until(reader, b'.').parse().unwrap(),
        read_until(reader, b'.').parse().unwrap(),
        read_until(reader, b'.').parse().unwrap(),
        read_until(reader, b'<').parse().unwrap(),
      ],
    })
  }
}
