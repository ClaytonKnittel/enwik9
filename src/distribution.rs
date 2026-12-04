use crate::{fixed32::Fixed32, token::Token};

pub struct Sample {
  pub token: Token,
  pub p: Fixed32,
}

pub struct CumulativeSample {
  pub token: Token,
  pub p: Fixed32,
  pub c: Fixed32,
}

pub trait Distribution {
  fn iter_impl(&self) -> impl Iterator<Item = Sample>;

  fn p(&self, token: Token) -> CumulativeSample;

  fn iter(&self) -> impl Iterator<Item = CumulativeSample> {
    self.iter_impl().scan(Fixed32::zero(), |c, sample| {
      let sample = CumulativeSample {
        token: sample.token,
        p: sample.p,
        c: *c,
      };
      *c += sample.p;
      Some(sample)
    })
  }
}
