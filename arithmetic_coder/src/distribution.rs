use itertools::Either;

use crate::{fixed32::Fixed32, token::Token};

#[derive(Clone)]
pub struct Sample<T> {
  pub token: T,
  pub p: Fixed32,
}

#[derive(Clone, Copy)]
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

pub enum EitherDistribution<A, B> {
  Left(A),
  Right(B),
}

impl<A, B, T> Distribution for EitherDistribution<A, B>
where
  A: Distribution<Token = T>,
  B: Distribution<Token = T>,
  T: Token,
{
  type Token = T;

  fn iter_impl(&self) -> impl Iterator<Item = Sample<T>> {
    match self {
      Self::Left(distr) => Either::Left(distr.iter_impl()),
      Self::Right(distr) => Either::Right(distr.iter_impl()),
    }
  }

  fn p(&self, token: Self::Token) -> SampleRange {
    match self {
      Self::Left(distr) => distr.p(token),
      Self::Right(distr) => distr.p(token),
    }
  }
}
