use itertools::Either;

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

pub enum OneOfDistribution<A, B, C> {
  First(A),
  Second(B),
  Third(C),
}

impl<A, B, C, T> Distribution for OneOfDistribution<A, B, C>
where
  A: Distribution<Token = T>,
  B: Distribution<Token = T>,
  C: Distribution<Token = T>,
  T: Token,
{
  type Token = T;

  fn iter_impl(&self) -> impl Iterator<Item = Sample<T>> {
    match self {
      Self::First(distr) => Either::Left(distr.iter_impl()),
      Self::Second(distr) => Either::Right(Either::Left(distr.iter_impl())),
      Self::Third(distr) => Either::Right(Either::Right(distr.iter_impl())),
    }
  }

  fn p(&self, token: Self::Token) -> SampleRange {
    match self {
      Self::First(distr) => distr.p(token),
      Self::Second(distr) => distr.p(token),
      Self::Third(distr) => distr.p(token),
    }
  }
}
