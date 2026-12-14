use std::{
  fmt::Debug,
  io::{BufRead, Read},
};

use itertools::Itertools;
use peekread::{BufPeekReader, PeekRead};

#[derive(Debug)]
enum ParseResult<T> {
  Some(T),
  Last(T),
}

impl<T> ParseResult<T> {
  fn is_some(&self) -> bool {
    matches!(self, Self::Some(_))
  }

  fn map<U, F: FnOnce(T) -> U>(self, f: F) -> ParseResult<U> {
    match self {
      Self::Some(t) => ParseResult::Some(f(t)),
      Self::Last(t) => ParseResult::Last(f(t)),
    }
  }
}

fn expect_str<R: Read>(reader: &mut BufPeekReader<R>, expected: &str) {
  let mut buf = vec![0; expected.len()];
  reader.read_exact(buf.as_mut_slice()).unwrap();
  debug_assert_eq!(str::from_utf8(&buf).unwrap(), expected);
}

#[must_use]
fn has_str_then<R: Read>(reader: &mut BufPeekReader<R>, expected: &str) -> bool {
  let mut buf = vec![0; expected.len()];
  reader.peek().read_exact(buf.as_mut_slice()).unwrap();
  if buf.as_slice() == expected.as_bytes() {
    reader.read_exact(&mut buf).unwrap();
    true
  } else {
    false
  }
}

fn read_until<R: Read>(reader: &mut BufPeekReader<R>, until: u8) -> String {
  let bytes = {
    let mut peek = reader.peek();
    let mut bytes = peek.skip_until(until).unwrap();
    if !peek.fill_buf().unwrap().is_empty() {
      bytes -= 1;
    }
    bytes
  };

  let mut text = vec![0; bytes];
  reader.read_exact(&mut text).unwrap();
  String::from_utf8(text).unwrap()
}

fn read_until_maybe_end<R: Read>(reader: &mut BufPeekReader<R>, until: u8) -> ParseResult<String> {
  let mut at_end = false;
  let bytes = {
    let mut peek = reader.peek();
    let mut bytes = peek.skip_until(until).unwrap();
    if !peek.fill_buf().unwrap().is_empty() {
      bytes -= 1;
    } else {
      at_end = true;
    }
    bytes
  };

  let mut text = vec![0; bytes];
  reader.read_exact(&mut text).unwrap();
  let s = String::from_utf8(text).unwrap();
  if at_end {
    ParseResult::Last(s)
  } else {
    ParseResult::Some(s)
  }
}

// struct MetadataParserState {}

// pub fn parse_metadata(input_stream: impl Iterator<Item = u8>) -> impl Iterator<Item = EnwikToken> {
//   todo!();
//   std::iter::empty()
// }

pub struct Metadata {
  pages: Vec<Page>,
}

impl Metadata {
  pub fn parse<R: Read>(reader: &mut BufPeekReader<R>) -> Self {
    expect_str(
      reader,
      r#"<mediawiki xmlns="http://www.mediawiki.org/xml/export-0.3/" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" xsi:schemaLocation="http://www.mediawiki.org/xml/export-0.3/ http://www.mediawiki.org/xml/export-0.3.xsd" version="0.3" xml:lang="en">
  <siteinfo>
    <sitename>Wikipedia</sitename>
    <base>http://en.wikipedia.org/wiki/Main_Page</base>
    <generator>MediaWiki 1.6alpha</generator>
    <case>first-letter</case>
      <namespaces>
      <namespace key="-2">Media</namespace>
      <namespace key="-1">Special</namespace>
      <namespace key="0" />
      <namespace key="1">Talk</namespace>
      <namespace key="2">User</namespace>
      <namespace key="3">User talk</namespace>
      <namespace key="4">Wikipedia</namespace>
      <namespace key="5">Wikipedia talk</namespace>
      <namespace key="6">Image</namespace>
      <namespace key="7">Image talk</namespace>
      <namespace key="8">MediaWiki</namespace>
      <namespace key="9">MediaWiki talk</namespace>
      <namespace key="10">Template</namespace>
      <namespace key="11">Template talk</namespace>
      <namespace key="12">Help</namespace>
      <namespace key="13">Help talk</namespace>
      <namespace key="14">Category</namespace>
      <namespace key="15">Category talk</namespace>
      <namespace key="100">Portal</namespace>
      <namespace key="101">Portal talk</namespace>
    </namespaces>
  </siteinfo>
"#,
    );

    let mut pages = Vec::new();
    loop {
      match Page::parse(reader) {
        ParseResult::Some(page) => pages.push(page),
        ParseResult::Last(page) => {
          pages.push(page);
          return Self { pages };
        }
      }
    }
  }
}

impl Debug for Metadata {
  fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    writeln!(f, "Pages: {}", self.pages.len())?;
    for page in &self.pages[..self.pages.len().min(10)] {
      writeln!(f, "{page:?}")?;
    }
    Ok(())
  }
}

#[derive(Debug)]
struct Page {
  title: String,
  id: usize,
  restrictions: Option<Restrictions>,
  revision: Revision,
}

impl Page {
  fn parse<R: Read>(reader: &mut BufPeekReader<R>) -> ParseResult<Self> {
    expect_str(reader, "  <page>\n    <title>");
    let title = read_until(reader, b'<');
    expect_str(reader, "</title>\n    <id>");
    let id = read_until(reader, b'<').parse().unwrap();
    expect_str(reader, "</id>\n    <re");

    let restrictions = if has_str_then(reader, "strictions>") {
      let text = read_until(reader, b'<');
      expect_str(reader, "</restrictions>\n    <re");
      Some(Restrictions { text })
    } else {
      None
    };

    match Revision::parse(reader) {
      ParseResult::Some(revision) => {
        expect_str(reader, "  </page>\n");
        ParseResult::Some(Page {
          title,
          id,
          restrictions,
          revision,
        })
      }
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

impl Debug for Restrictions {
  fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    write!(f, "{}", self.text)
  }
}

struct Revision {
  id: usize,
  timestamp: Timestamp,
  contributor: Contributor,
  minor: bool,
  comment: Option<String>,
  text: Option<String>,
}

impl Revision {
  fn parse<R: Read>(reader: &mut BufPeekReader<R>) -> ParseResult<Self> {
    expect_str(reader, "vision>\n      <id>");
    let id = read_until(reader, b'<').parse().unwrap();
    expect_str(reader, "</id>\n      <timestamp>");
    let timestamp = Timestamp::parse(reader);
    expect_str(reader, "</timestamp>\n      <contributor>\n        <");

    let contributor = if has_str_then(reader, "username>") {
      let name = read_until(reader, b'<');
      expect_str(reader, "</username>\n        <id>");
      let id = read_until(reader, b'<').parse().unwrap();
      expect_str(reader, "</id>\n      </contributor>\n      <");
      Contributor::User { name, id }
    } else {
      expect_str(reader, "ip>");
      let ip = Ip::parse(reader);
      expect_str(reader, "</ip>\n      </contributor>\n      <");
      Contributor::Ip { ip }
    };

    let minor = has_str_then(reader, "minor />\n      <");
    let comment = if has_str_then(reader, "comment>") {
      let text = read_until(reader, b'<');
      expect_str(reader, "</comment>\n      <");
      Some(text)
    } else {
      None
    };

    expect_str(reader, r#"text xml:space="preserve""#);
    let text = if has_str_then(reader, " />\n    </revision>\n") {
      ParseResult::Some(None)
    } else {
      expect_str(reader, ">");
      let text = read_until_maybe_end(reader, b'<').map(Option::Some);
      if text.is_some() {
        expect_str(reader, "</text>\n    </revision>\n");
      }
      text
    };

    text.map(|text| Revision {
      id,
      timestamp,
      contributor,
      minor,
      comment,
      text,
    })
  }
}

impl Debug for Revision {
  fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    write!(
      f,
      "id {}, timestamp {}, contrib {}, minor {}, comment {}, text len {}",
      self.id,
      self.timestamp.text,
      if matches!(self.contributor, Contributor::User { .. }) {
        "user"
      } else {
        "ip"
      },
      self.minor,
      self.comment.as_deref().unwrap_or(""),
      self.text.as_ref().map(|text| text.len()).unwrap_or(0)
    )
  }
}

struct Timestamp {
  text: String,
}

impl Timestamp {
  fn parse<R: Read>(reader: &mut BufPeekReader<R>) -> Self {
    let text = read_until(reader, b'<');
    Self { text }
  }
}

enum Contributor {
  User { name: String, id: u32 },
  Ip { ip: Ip },
}

enum Ip {
  Octets([u8; 4]),
  /// Conversion script
  ConversionScript,
  /// Template namespace initialisation script
  TemplateNmaespaceInitScript,
  Raw(String),
}

impl Ip {
  fn parse<R: Read>(reader: &mut BufPeekReader<R>) -> Self {
    let text = read_until(reader, b'<');
    if text.chars().next().unwrap().is_ascii_digit() {
      let octets = text.split('.').collect_vec();
      debug_assert_eq!(octets.len(), 4, "Invalid octets: {octets:?}");
      match octets
        .into_iter()
        .map(str::parse)
        .collect::<Result<Vec<u8>, _>>()
      {
        Ok(octets) => {
          return Self::Octets([octets[0], octets[1], octets[2], octets[3]]);
        }
        Err(_) => {
          println!("Bad octets: {text}");
        }
      }
    }

    match text.as_str() {
      "Conversion script" => Self::ConversionScript,
      "Template namespace initialisation script" => Self::TemplateNmaespaceInitScript,
      _ => Self::Raw(text),
    }
  }
}
