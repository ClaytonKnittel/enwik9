use std::iter::{Chain, Cycle, Once};

use cknittel_util::debug_assert_ge;

use crate::{
  arithmetic_coder::zoomer::{LeftRightZoomResult, Zoomer},
  distribution::{CumulativeSample, Distribution, SampleRange},
  fixed32::Fixed32,
  prediction_model::PredictionModel,
  token::Token,
};

struct ForeverIter<I> {
  iter: Chain<I, Cycle<Once<bool>>>,
}

impl<I: Iterator<Item = bool>> ForeverIter<I> {
  fn new(iter: I) -> Self {
    Self {
      iter: iter.chain(std::iter::once(false).cycle()),
    }
  }

  fn next(&mut self) -> bool {
    self.iter.next().unwrap()
  }
}

struct Z<I> {
  z: Fixed32,
  input: ForeverIter<I>,
}

impl<I: Iterator<Item = bool>> Z<I> {
  fn new(input: I) -> Self {
    let mut input = ForeverIter::new(input);
    let mut z = 0;

    for i in (0..Fixed32::PRECISION).rev() {
      z |= (input.next() as u32) << i;
    }

    Z {
      z: Fixed32::from_encoding(z),
      input,
    }
  }

  fn z(&self) -> Fixed32 {
    self.z
  }

  fn zoom_lr(&mut self, right: bool) {
    let base = (right as u32) * Fixed32::half();
    let bit = self.input.next();
    self.z = 2 * (self.z - base) + (bit as u32) * Fixed32::epsilon();
  }

  fn zoom_center(&mut self, pending_middle_zooms: usize) {
    let mut z = self.z;
    for _ in 0..pending_middle_zooms {
      let bit = self.input.next();
      z = 2 * (z - Fixed32::quarter()) + (bit as u32) * Fixed32::epsilon();
    }

    self.z = z;
  }
}

struct Decoder<'a, I, M> {
  zoomer: Zoomer,
  z: Z<I>,
  model: &'a mut M,
}

impl<'a, I, M> Decoder<'a, I, M>
where
  I: Iterator<Item = bool>,
{
  fn new(input: I, model: &'a mut M) -> Self {
    Self {
      zoomer: Zoomer::new(),
      z: Z::new(input),
      model,
    }
  }

  fn zoom_until_done(&mut self) {
    loop {
      match self.zoomer.left_right_zoom() {
        LeftRightZoomResult::Zoom { right } => self.z.zoom_lr(right),
        LeftRightZoomResult::Done {
          pending_middle_zooms,
        } => {
          self.z.zoom_center(pending_middle_zooms);
          break;
        }
      }
    }
  }

  fn zoom(&mut self, range: SampleRange) {
    match self.zoomer.refine(range) {
      LeftRightZoomResult::Zoom { right } => {
        self.z.zoom_lr(right);
        self.zoom_until_done();
      }
      LeftRightZoomResult::Done {
        pending_middle_zooms,
      } => self.z.zoom_center(pending_middle_zooms),
    }
  }
}

impl<'a, I, M> Decoder<'a, I, M>
where
  I: Iterator<Item = bool>,
  M: PredictionModel,
{
  fn next_token(&mut self) -> CumulativeSample<M::Token> {
    let distr = self.model.predict_next();
    let z = self.z.z();

    let lo = self.zoomer.lo();
    let w = self.zoomer.hi() - self.zoomer.lo();
    debug_assert_ge!(w, Fixed32::quarter());
    distr
      .iter()
      .find(|sample| {
        let end = lo + w * sample.range.end();
        z < end
      })
      .unwrap()
  }
}

impl<'a, I, M> Iterator for Decoder<'a, I, M>
where
  I: Iterator<Item = bool>,
  M: PredictionModel,
{
  type Item = M::Token;

  fn next(&mut self) -> Option<Self::Item> {
    let CumulativeSample { range, token } = self.next_token();
    if token == Token::end() {
      return None;
    }

    self.model.advance(token.clone());
    self.zoom(range);

    Some(token)
  }
}

pub fn decode<M: PredictionModel>(
  input: impl Iterator<Item = bool>,
  model: &mut M,
) -> impl Iterator<Item = M::Token> {
  Decoder::new(input, model)
}
