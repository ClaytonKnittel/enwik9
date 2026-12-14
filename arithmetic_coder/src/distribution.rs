use crate::{fixed32::Fixed32, token::Token};

#[derive(Clone)]
pub struct Sample<T> {
  pub token: T,
  pub p: Fixed32,
}

#[derive(Clone)]
pub struct SampleRange {
  pub c: Fixed32,
  pub p: Fixed32,
}

impl SampleRange {
  pub fn end(&self) -> Fixed32 {
    self.c + self.p
  }
}

pub struct CumulativeSample<T> {
  pub token: T,
  pub range: SampleRange,
}

pub trait Distribution {
  type Token: Token;

  fn iter_impl(&self) -> impl Iterator<Item = Sample<Self::Token>>;

  fn p(&self, token: Self::Token) -> SampleRange;

  fn iter(&self) -> impl Iterator<Item = CumulativeSample<Self::Token>> {
    self.iter_impl().scan(Fixed32::zero(), |c, sample| {
      let sample = CumulativeSample {
        token: sample.token,
        range: SampleRange { c: *c, p: sample.p },
      };
      *c += sample.range.p;
      Some(sample)
    })
  }
}

impl<D: Distribution> Distribution for &D {
  type Token = D::Token;

  fn iter_impl(&self) -> impl Iterator<Item = Sample<Self::Token>> {
    (*self).iter_impl()
  }

  fn p(&self, token: Self::Token) -> SampleRange {
    (*self).p(token)
  }
}
