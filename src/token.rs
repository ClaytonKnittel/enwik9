use arithmetic_coder::token::Token;

#[derive(Clone, Copy, PartialEq, Eq)]
pub struct RawTextToken(u8);

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum PageToken {
  /// "  <page>\n    <title>"
  TitlePrefix,
  /// "</title>\n    <id>"
  IdPrefix,
  /// "</id>\n    <re"
  IdSuffix,
  /// "strictions>"
  RestrictionsPrefix,
  /// "</restrictions>\n    <re"
  RestrictionsSuffix,
}

/// `U32Token`s appear in groups of 4, and are always the four bytes of the
/// u32 that makes up the numeric value.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct U32Token(u8);

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum IpToken {
  Octet(u8),
  /// Conversion script
  ConversionScript,
  /// Template namespace initialisation script
  TemplateNmaespaceInitScript,
  Raw(RawTextToken),
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum RevisionToken {
  /// "vision>\n      <id>"
  IdPrefix,
  IdToken(U32Token),
  /// "</id>\n      <timestamp>"
  TimestampPrefix,
  TimestampToken(RawTextToken),
  /// "</timestamp>\n      <contributor>\n        <"
  ContributorPrefix,
  /// "username>"
  UsernamePrefix,
  UsernameToken(RawTextToken),
  /// "</username>\n        <id>"
  UserIdPrefix,
  UserIdToken(U32Token),
  /// "</id>\n      </contributor>\n      <"
  UserSuffix,
  /// "ip>"
  IpPrefix,
  IpToken(IpToken),
  /// "</ip>\n      </contributor>\n      <"
  IpSuffix,
  /// "minor />\n      <"
  MinorTag,
  /// "comment>"
  CommentPrefix,
  CommentToken(RawTextToken),
  /// "</comment>\n      <"
  CommentSuffix,
  /// "text xml:space=\"preserve\""
  TextPrefix,
  /// " />\n    </revision>\n"
  EmptyTextSuffix,
  /// ">"
  PopulatedTextPrefix,
  TextToken(RawTextToken),
  /// "</text>\n    </revision>\n"
  PopulatedTextSuffix,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum EnwikToken {
  /// Represents the prelude of the corpus. It is known to be the first token,
  /// and only appears there.
  Prelude,
  Page(PageToken),
  RevisionToken(RevisionToken),
  End,
}

impl Token for EnwikToken {
  fn end() -> Self {
    Self::End
  }
}
