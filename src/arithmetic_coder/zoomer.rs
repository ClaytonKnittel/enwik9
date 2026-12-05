use cknittel_util::debug_assert_lt;

use crate::{distribution::SampleRange, fixed32::Fixed32};

pub struct Zoomer {
  lo: Fixed32,
  hi: Fixed32,
}

pub enum LeftRightZoomResult {
  Zoom { right: bool },
  Done { pending_middle_zooms: usize },
}

impl Zoomer {
  pub fn new() -> Zoomer {
    Zoomer {
      lo: Fixed32::zero(),
      hi: Fixed32::one(),
    }
  }

  pub fn lo(&self) -> Fixed32 {
    self.lo
  }

  pub fn hi(&self) -> Fixed32 {
    self.hi
  }

  #[must_use]
  pub fn refine(&mut self, sample: SampleRange) -> LeftRightZoomResult {
    let lo = self.lo;
    let hi = self.hi;

    let w = hi - lo;
    self.lo = lo + w * sample.c;
    self.hi = lo + w * sample.end();
    debug_assert_lt!(self.lo, self.hi);

    self.left_right_zoom()
  }

  #[must_use]
  pub fn left_right_zoom(&mut self) -> LeftRightZoomResult {
    let mut lo = self.lo;
    let mut hi = self.hi;

    if lo > Fixed32::half() || hi < Fixed32::half() {
      let high = lo > Fixed32::half();
      self.lo = 2 * (lo - high as u32 * Fixed32::half());
      self.hi = 2 * (hi - high as u32 * Fixed32::half());

      return LeftRightZoomResult::Zoom { right: high };
    }

    let mut pending_middle_zooms = 0;
    while lo > Fixed32::quarter() && hi < 3 * Fixed32::quarter() {
      lo = 2 * (lo - Fixed32::quarter());
      hi = 2 * (hi - Fixed32::quarter());
      pending_middle_zooms += 1;
    }

    self.lo = lo;
    self.hi = hi;

    LeftRightZoomResult::Done {
      pending_middle_zooms,
    }
  }
}
