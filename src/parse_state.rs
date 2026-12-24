use arithmetic_coder::{
  distribution::{Distribution, EitherDistribution},
  prediction_model::PredictionModel,
};

use crate::{byte_distribution::ByteDistribution, byte_token::ByteToken};

trait State {
  fn predict(&self) -> impl Distribution<Token = ByteToken>;

  #[must_use]
  fn try_advance(&mut self, token: ByteToken) -> bool;
}

#[derive(Clone)]
enum NextTokens {
  Two((u8, u8)),
  Three((u8, u8, u8)),
}

impl NextTokens {
  fn as_distribution(&self) -> impl Distribution<Token = ByteToken> {
    match self {
      Self::Two((a, b)) => ByteDistribution::from_options(&[*a, *b]),
      Self::Three((a, b, c)) => ByteDistribution::from_options(&[*a, *b, *c]),
    }
  }
}

#[derive(Clone)]
struct FixedTextState {
  text: &'static [u8],
}

impl FixedTextState {
  fn from_str(str: &'static str) -> Self {
    Self {
      text: str.as_bytes(),
    }
  }
}

impl State for FixedTextState {
  fn predict(&self) -> impl Distribution<Token = ByteToken> {
    debug_assert!(!self.text.is_empty());
    ByteDistribution::singleton(self.text[0])
  }

  fn try_advance(&mut self, token: ByteToken) -> bool {
    debug_assert_eq!(self.text[0], token.to_byte());
    self.text = &self.text[1..];
    !self.text.is_empty()
  }
}

/// All raw text states are terminated by a `<` token.
#[derive(Clone)]
struct RawTextState;

impl RawTextState {
  const RAW_BYTE_DISTR: [usize; 256] = [
    2, 0, 0, 0, 0, 0, 0, 0, 0, 36693, 9730333, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 121289378, 151677, 0, 530859, 211082, 970827, 5084982, 8824782, 2521806, 2523537,
    2490470, 68136, 7978922, 3542281, 9578816, 2591056, 5340218, 5384605, 4215384, 2288531,
    2152219, 2215258, 1944645, 1643926, 2076376, 2855470, 3293036, 6199271, 1165035, 4009534, 0,
    96847, 4559, 3199302, 1980445, 3808744, 1647098, 1514310, 1469489, 1406543, 1500525, 2265953,
    944266, 691732, 1484046, 2320901, 1398638, 940324, 2043865, 123870, 1756227, 3614267, 3526515,
    1221574, 574845, 1294992, 111196, 284145, 383769, 20214205, 127850, 20216224, 25924, 494563,
    2073, 53669232, 8193473, 19272005, 21591982, 72518387, 12824743, 13622179, 26177823, 46053959,
    749260, 4156033, 27693908, 17109311, 44198943, 47572824, 13950317, 2488691, 40835514, 38969404,
    53310238, 18934268, 6262613, 8694010, 1557807, 10044303, 922263, 901242, 4907106, 901320,
    17592, 0, 141054, 55136, 86097, 133689, 28621, 23477, 20884, 20298, 27385, 23039, 16376, 17056,
    21001, 27403, 9964, 16077, 26796, 19155, 15482, 40420, 46079, 32608, 18717, 19037, 23439,
    61467, 13844, 18452, 36165, 25940, 18995, 22252, 28117, 71370, 21729, 29273, 57493, 25461,
    24922, 40022, 41933, 125416, 27613, 27501, 15618, 46698, 20233, 22593, 74364, 35545, 43800,
    60698, 34998, 43343, 36956, 23753, 102777, 37123, 41027, 39162, 61550, 44692, 44282, 22642, 0,
    0, 49829, 442286, 39694, 51444, 897, 1825, 205, 9075, 4925, 4068, 2470, 207, 50603, 21413,
    303270, 110790, 524, 224, 118, 1050, 3132, 147123, 40868, 32638, 1554, 2961, 368, 0, 102, 0,
    82613, 28270, 108719, 150454, 14966, 56183, 33816, 24151, 18411, 17134, 3681, 14152, 16429,
    6189, 139, 2224, 128, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
  ];
  const BYTE_DISTR: ByteDistribution = ByteDistribution::from_slice(Self::RAW_BYTE_DISTR);
}

impl State for RawTextState {
  fn predict(&self) -> impl Distribution<Token = ByteToken> {
    &Self::BYTE_DISTR
  }

  fn try_advance(&mut self, token: ByteToken) -> bool {
    token.to_byte() != b'<'
  }
}

/// `U32State`s appear in groups of 4, and are always the four bytes of the
/// u32 that makes up the numeric value.
#[derive(Clone)]
struct U32State;

impl U32State {
  const BYTE_DISTR: ByteDistribution = Self::byte_distribution();

  const fn byte_distribution() -> ByteDistribution {
    let mut slice = [0; ByteToken::N_VALUES];
    let mut d = b'0';
    while d <= b'9' {
      slice[d as usize] = 1;
      d += 1;
    }
    slice[b'<' as usize] = 1;
    ByteDistribution::from_slice(slice)
  }
}

impl State for U32State {
  fn predict(&self) -> impl Distribution<Token = ByteToken> {
    &Self::BYTE_DISTR
  }

  fn try_advance(&mut self, token: ByteToken) -> bool {
    token.to_byte().is_ascii_digit()
  }
}

#[derive(Clone)]
struct TransitionState(NextTokens);

impl State for TransitionState {
  fn predict(&self) -> impl Distribution<Token = ByteToken> {
    self.0.as_distribution()
  }

  fn try_advance(&mut self, _: ByteToken) -> bool {
    false
  }
}

#[derive(Clone)]
struct PreludeState(FixedTextState);

impl PreludeState {
  const PRELUDE: &str = r#"<mediawiki xmlns="http://www.mediawiki.org/xml/export-0.3/" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" xsi:schemaLocation="http://www.mediawiki.org/xml/export-0.3/ http://www.mediawiki.org/xml/export-0.3.xsd" version="0.3" xml:lang="en">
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
"#;

  fn new() -> Self {
    Self(FixedTextState::from_str(Self::PRELUDE))
  }
}

#[derive(Clone)]
enum PageState {
  /// "  <page>\n    <title>"
  TitlePrefix(FixedTextState),
  TitleState(RawTextState),
  /// "/title>\n    <id>"
  IdPrefix(FixedTextState),
  IdState(U32State),
  /// "/id>\n    <re"
  IdSuffix(FixedTextState),
  /// 's' (restrictions) or 'v' (revision)
  IdTransition(TransitionState),
  /// "trictions>"
  RestrictionsPrefix(FixedTextState),
  RestrictionsState(RawTextState),
  /// "/restrictions>\n    <rev"
  RestrictionsSuffix(FixedTextState),
}

impl PageState {
  fn title_prefix() -> Self {
    Self::TitlePrefix(FixedTextState::from_str("  <page>\n    <title>"))
  }

  fn title_state() -> Self {
    Self::TitleState(RawTextState)
  }

  fn id_prefix() -> Self {
    Self::IdPrefix(FixedTextState::from_str("/title>\n    <id>"))
  }

  fn id_state() -> Self {
    Self::IdState(U32State)
  }

  fn id_suffix() -> Self {
    Self::IdSuffix(FixedTextState::from_str("/id>\n    <re"))
  }

  fn id_transition() -> Self {
    Self::IdTransition(TransitionState(NextTokens::Two((b's', b'v'))))
  }

  fn restrictions_prefix() -> Self {
    Self::RestrictionsPrefix(FixedTextState::from_str("trictions>"))
  }

  fn restrictions_suffix() -> Self {
    Self::RestrictionsSuffix(FixedTextState::from_str("/restrictions>\n    <rev"))
  }

  fn restrictions_state() -> Self {
    Self::RestrictionsState(RawTextState)
  }
}

#[derive(Clone)]
enum RevisionState {
  /// "ision>\n      <id>"
  IdPrefix(FixedTextState),
  IdState(U32State),
  /// "/id>\n      <timestamp>"
  TimestampPrefix(FixedTextState),
  TimestampState(RawTextState),
  /// "/timestamp>\n      <contributor>\n        <"
  ContributorPrefix(FixedTextState),
  /// 'i' (IP) or 'u' (username)
  ContributorTransition(TransitionState),
  /// "sername>"
  UsernamePrefix(FixedTextState),
  UsernameState(RawTextState),
  /// "/username>\n        <id>"
  UserIdPrefix(FixedTextState),
  UserIdState(U32State),
  /// "/id>\n      </contributor>\n      <"
  UserSuffix(FixedTextState),
  /// "p>"
  IpPrefix(FixedTextState),
  IpState(RawTextState),
  /// "/ip>\n      </contributor>\n      <"
  IpSuffix(FixedTextState),
  /// 'm' (minor), 'c' (comment), or 't' (text)
  UserOrIpTransition(TransitionState),
  /// "inor />\n      <"
  MinorTag(FixedTextState),
  /// 'c' (comment) or 't' (text)
  MinorTagTransition(TransitionState),
  /// "omment>"
  CommentPrefix(FixedTextState),
  CommentState(RawTextState),
  /// "/comment>\n      <"
  CommentSuffix(FixedTextState),
  /// "ext xml:space=\"preserve\""
  TextPrefix(FixedTextState),
  /// '>' (populated) or ' ' (empty)
  TextPrefixTransition(TransitionState),
  /// "/>\n    </revision>\n  </page>\n"
  EmptyTextSuffix(FixedTextState),
  PopulatedTextState(RawTextState),
  /// "/text>\n    </revision>\n  </page>\n"
  PopulatedTextSuffix(FixedTextState),
}

impl RevisionState {
  fn id_prefix() -> Self {
    Self::IdPrefix(FixedTextState::from_str("ision>\n      <id>"))
  }

  fn id_state() -> Self {
    Self::IdState(U32State)
  }

  fn timestamp_prefix() -> Self {
    Self::TimestampPrefix(FixedTextState::from_str("/id>\n      <timestamp>"))
  }

  fn timestamp_state() -> Self {
    Self::TimestampState(RawTextState)
  }

  fn contributor_prefix() -> Self {
    Self::ContributorPrefix(FixedTextState::from_str(
      "/timestamp>\n      <contributor>\n        <",
    ))
  }

  fn contributor_transition() -> Self {
    Self::ContributorTransition(TransitionState(NextTokens::Two((b'i', b'u'))))
  }

  fn username_prefix() -> Self {
    Self::UsernamePrefix(FixedTextState::from_str("sername>"))
  }

  fn username_state() -> Self {
    Self::UsernameState(RawTextState)
  }

  fn user_id_prefix() -> Self {
    Self::UserIdPrefix(FixedTextState::from_str("/username>\n        <id>"))
  }

  fn user_id_state() -> Self {
    Self::UserIdState(U32State)
  }

  fn user_suffix() -> Self {
    Self::UserSuffix(FixedTextState::from_str(
      "/id>\n      </contributor>\n      <",
    ))
  }

  fn ip_prefix() -> Self {
    Self::IpPrefix(FixedTextState::from_str("p>"))
  }

  fn ip_state() -> Self {
    Self::IpState(RawTextState)
  }

  fn ip_suffix() -> Self {
    Self::IpSuffix(FixedTextState::from_str(
      "/ip>\n      </contributor>\n      <",
    ))
  }

  fn user_or_ip_transition() -> Self {
    Self::UserOrIpTransition(TransitionState(NextTokens::Three((b'c', b'm', b't'))))
  }

  fn minor_tag() -> Self {
    Self::MinorTag(FixedTextState::from_str("inor />\n      <"))
  }

  fn minor_tag_transition() -> Self {
    Self::MinorTagTransition(TransitionState(NextTokens::Two((b'c', b't'))))
  }

  fn comment_prefix() -> Self {
    Self::CommentPrefix(FixedTextState::from_str("omment>"))
  }

  fn comment_state() -> Self {
    Self::CommentState(RawTextState)
  }

  fn comment_suffix() -> Self {
    Self::CommentSuffix(FixedTextState::from_str("/comment>\n      <t"))
  }

  fn text_prefix() -> Self {
    Self::TextPrefix(FixedTextState::from_str("ext xml:space=\"preserve\""))
  }

  fn text_prefix_transition() -> Self {
    Self::TextPrefixTransition(TransitionState(NextTokens::Two((b' ', b'>'))))
  }

  fn empty_text_suffix() -> Self {
    Self::EmptyTextSuffix(FixedTextState::from_str("/>\n    </revision>\n  </page>\n"))
  }

  fn populated_text_state() -> Self {
    Self::PopulatedTextState(RawTextState)
  }

  fn populated_text_suffix() -> Self {
    Self::PopulatedTextSuffix(FixedTextState::from_str(
      "/text>\n    </revision>\n  </page>\n",
    ))
  }
}

#[derive(Clone)]
enum EnwikState {
  /// Represents the prelude of the corpus. It is known to be the first state,
  /// and only appears there.
  Prelude(PreludeState),
  Page(PageState),
  Revision(RevisionState),
}

pub struct EnwikParseState {
  state: EnwikState,
}

impl EnwikParseState {
  pub fn new() -> Self {
    Self {
      state: EnwikState::Prelude(PreludeState::new()),
    }
  }
}

impl PredictionModel for EnwikParseState {
  type Token = ByteToken;

  fn predict_next(&self) -> impl Distribution<Token = ByteToken> {
    match &self.state {
      EnwikState::Prelude(PreludeState(state))
      | EnwikState::Page(
        PageState::TitlePrefix(state)
        | PageState::IdPrefix(state)
        | PageState::IdSuffix(state)
        | PageState::RestrictionsPrefix(state)
        | PageState::RestrictionsSuffix(state),
      )
      | EnwikState::Revision(
        RevisionState::IdPrefix(state)
        | RevisionState::TimestampPrefix(state)
        | RevisionState::ContributorPrefix(state)
        | RevisionState::UsernamePrefix(state)
        | RevisionState::UserIdPrefix(state)
        | RevisionState::UserSuffix(state)
        | RevisionState::IpPrefix(state)
        | RevisionState::IpSuffix(state)
        | RevisionState::MinorTag(state)
        | RevisionState::CommentPrefix(state)
        | RevisionState::CommentSuffix(state)
        | RevisionState::TextPrefix(state)
        | RevisionState::EmptyTextSuffix(state)
        | RevisionState::PopulatedTextSuffix(state),
      ) => EitherDistribution::Left(EitherDistribution::Left(state.predict())),
      EnwikState::Page(PageState::IdTransition(state))
      | EnwikState::Revision(
        RevisionState::ContributorTransition(state)
        | RevisionState::UserOrIpTransition(state)
        | RevisionState::MinorTagTransition(state)
        | RevisionState::TextPrefixTransition(state),
      ) => EitherDistribution::Left(EitherDistribution::Right(state.predict())),
      EnwikState::Page(PageState::IdState(state))
      | EnwikState::Revision(RevisionState::IdState(state) | RevisionState::UserIdState(state)) => {
        EitherDistribution::Right(EitherDistribution::Left(state.predict()))
      }
      EnwikState::Page(PageState::TitleState(state) | PageState::RestrictionsState(state))
      | EnwikState::Revision(
        RevisionState::TimestampState(state)
        | RevisionState::UsernameState(state)
        | RevisionState::IpState(state)
        | RevisionState::CommentState(state)
        | RevisionState::PopulatedTextState(state),
      ) => EitherDistribution::Right(EitherDistribution::Right(state.predict())),
    }
  }

  fn advance(&mut self, token: ByteToken) {
    macro_rules! state_transition {
      ($($parent_state:path{$($state:path => $next:expr),+}),+) => {
        match &mut self.state {
          $($($parent_state($state(state)) => {
            if !state.try_advance(token) {
              self.state = $next;
            }
          })+)+
        }
      };
    }

    state_transition!(
      EnwikState::Prelude {
        PreludeState => EnwikState::Page(PageState::title_prefix())
      },
      EnwikState::Page {
        PageState::TitlePrefix => EnwikState::Page(PageState::title_state()),
        PageState::TitleState => EnwikState::Page(PageState::id_prefix()),
        PageState::IdPrefix => EnwikState::Page(PageState::id_state()),
        PageState::IdState => EnwikState::Page(PageState::id_suffix()),
        PageState::IdSuffix => EnwikState::Page(PageState::id_transition()),
        PageState::IdTransition => match token.to_byte() {
          b's' => EnwikState::Page(PageState::restrictions_prefix()),
          b'v' => EnwikState::Revision(RevisionState::id_prefix()),
          _ => unreachable!(),
        },
        PageState::RestrictionsPrefix => EnwikState::Page(PageState::restrictions_state()),
        PageState::RestrictionsState => EnwikState::Page(PageState::restrictions_suffix()),
        PageState::RestrictionsSuffix => EnwikState::Revision(RevisionState::id_prefix())
      },
      EnwikState::Revision {
        RevisionState::IdPrefix => EnwikState::Revision(RevisionState::id_state()),
        RevisionState::IdState => EnwikState::Revision(RevisionState::timestamp_prefix()),
        RevisionState::TimestampPrefix => EnwikState::Revision(RevisionState::timestamp_state()),
        RevisionState::TimestampState => EnwikState::Revision(RevisionState::contributor_prefix()),
        RevisionState::ContributorPrefix => EnwikState::Revision(RevisionState::contributor_transition()),
        RevisionState::ContributorTransition => match token.to_byte() {
          b'u' => EnwikState::Revision(RevisionState::username_prefix()),
          b'i' => EnwikState::Revision(RevisionState::ip_prefix()),
          _ => unreachable!(),
        },

        RevisionState::UsernamePrefix => EnwikState::Revision(RevisionState::username_state()),
        RevisionState::UsernameState => EnwikState::Revision(RevisionState::user_id_prefix()),
        RevisionState::UserIdPrefix => EnwikState::Revision(RevisionState::user_id_state()),
        RevisionState::UserIdState => EnwikState::Revision(RevisionState::user_suffix()),
        RevisionState::UserSuffix => EnwikState::Revision(RevisionState::user_or_ip_transition()),

        RevisionState::IpPrefix => EnwikState::Revision(RevisionState::ip_state()),
        RevisionState::IpState => EnwikState::Revision(RevisionState::ip_suffix()),
        RevisionState::IpSuffix => EnwikState::Revision(RevisionState::user_or_ip_transition()),

        RevisionState::UserOrIpTransition => match token.to_byte() {
          b'm' => EnwikState::Revision(RevisionState::minor_tag()),
          b'c' => EnwikState::Revision(RevisionState::comment_prefix()),
          b't' => EnwikState::Revision(RevisionState::text_prefix()),
          _ => unreachable!(),
        },

        RevisionState::MinorTag => EnwikState::Revision(RevisionState::minor_tag_transition()),
        RevisionState::MinorTagTransition => match token.to_byte() {
          b'c' => EnwikState::Revision(RevisionState::comment_prefix()),
          b't' => EnwikState::Revision(RevisionState::text_prefix()),
          _ => unreachable!(),
        },

        RevisionState::CommentPrefix => EnwikState::Revision(RevisionState::comment_state()),
        RevisionState::CommentState => EnwikState::Revision(RevisionState::comment_suffix()),
        RevisionState::CommentSuffix => EnwikState::Revision(RevisionState::text_prefix()),

        RevisionState::TextPrefix => EnwikState::Revision(RevisionState::text_prefix_transition()),
        RevisionState::TextPrefixTransition => match token.to_byte() {
          b' ' => EnwikState::Revision(RevisionState::empty_text_suffix()),
          b'>' => EnwikState::Revision(RevisionState::populated_text_state()),
          _ => unreachable!(),
        },

        RevisionState::EmptyTextSuffix => EnwikState::Page(PageState::title_prefix()),

        RevisionState::PopulatedTextState => EnwikState::Revision(RevisionState::populated_text_suffix()),
        RevisionState::PopulatedTextSuffix => EnwikState::Page(PageState::title_prefix())
      }
    );
  }
}

#[cfg(test)]
mod tests {
  use super::*;
  use arithmetic_coder::ArithmeticCoder;
  use googletest::prelude::*;
  use itertools::Itertools;

  const SAMPLE_CORPUS: &str = r#"<mediawiki xmlns="http://www.mediawiki.org/xml/export-0.3/" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" xsi:schemaLocation="http://www.mediawiki.org/xml/export-0.3/ http://www.mediawiki.org/xml/export-0.3.xsd" version="0.3" xml:lang="en">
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
  <page>
    <title>AaA</title>
    <id>1</id>
    <revision>
      <id>32899315</id>
      <timestamp>2005-12-27T18:46:47Z</timestamp>
      <contributor>
        <username>Jsmethers</username>
        <id>614213</id>
      </contributor>
      <text xml:space="preserve">#REDIRECT [[AAA]]</text>
    </revision>
  </page>
  <page>
    <title>Albedo</title>
    <id>39</id>
    <revision>
      <id>41496222</id>
      <timestamp>2006-02-27T19:32:46Z</timestamp>
      <contributor>
        <ip>24.119.3.44</ip>
      </contributor>
      <text xml:space="preserve">{{otheruses}}

'''Albedo''' is the measure of [[reflectivity]] of a surface or body.</text>
    </revision>
  </page>
  <page>
    <title>ComputinG</title>
    <id>5055</id>
    <revision>
      <id>41913970</id>
      <timestamp>2006-03-02T16:07:02Z</timestamp>
      <contributor>
        <ip>201.252.7.13</ip>
      </contributor>
      <text xml:space="preserve" />
    </revision>
  </page>
  <page>
    <title>Ayn Rand</title>
    <id>339</id>
    <restrictions>edit=sysop:move=sysop</restrictions>
    <revision>
      <id>40260861</id>
      <timestamp>2006-02-19T08:35:36Z</timestamp>
      <contributor>
        <username>Woohookitty</username>
        <id>159678</id>
      </contributor>
      <text xml:space="preserve">{{protected}}
{{Infobox_Philosopher |</text>
    </revision>
  </page>
  <page>
    <title>Anarchism</title>
    <id>12</id>
    <revision>
      <id>42136831</id>
      <timestamp>2006-03-04T01:41:25Z</timestamp>
      <contributor>
        <username>CJames745</username>
        <id>832382</id>
      </contributor>
      <minor />
      <comment>/* Anarchist Communism */  too many brackets</comment>
      <text xml:space="preserve">{{Anarchism}}
'''Anarchism''' originated as a term of abuse first used against early [[working class]] [[radical]]s including the [[Diggers]] of the [[English Revolution]] and the [[sans-culotte|''sans-culottes'']] of the [[French Revolution]].[http://uk.encarta.msn.com/encyclopedia_761568770/Anarchism.html] Whilst the term is still used in a pejorative way to describe ''&quot;any act that used violent means to destroy the organization of society&quot;''&lt;ref&gt;[http://www.cas.sc.edu/socy/faculty/deflem/zhistorintpolency.html History of International Police Cooperation], from the final protocols of the &quot;International Conference of Rome for the Social Defense Against Anarchists&quot;, 1898&lt;/ref&gt;, it has also been taken up as a positive label by self-defined anarchists.

The word '''anarchism''' is"#;

  #[gtest]
  fn test_roundtrip() {
    let encoding = {
      let tokens = SAMPLE_CORPUS
        .as_bytes()
        .iter()
        .cloned()
        .map(ByteToken::from_byte);
      EnwikParseState::new().encode(tokens).collect_vec()
    };

    let mut model = EnwikParseState::new();
    let tokens = model.decode(encoding.into_iter());
    let output = String::from_utf8(tokens.map(|token| token.to_byte()).collect());
    expect_that!(output, ok(eq(SAMPLE_CORPUS)));
  }
}
