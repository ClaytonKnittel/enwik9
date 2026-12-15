use crate::{
  distribution::Distribution,
  fixed32::Fixed32,
  prediction_model::PredictionModel,
  token::Token,
  zoomer::{LeftRightZoomResult, Zoomer},
};

enum EncoderState {
  /// Ready to read the next token from the input stream
  NextPrediction { pending_middle_zooms: usize },
  /// Currently emitting bits while zooming into the left or right half of the
  /// current range
  LeftRightZoom,
  /// Output `remaining` more `bit`s, backfilling for prior middle zooms
  BackfillMiddleZooms { bit: bool, remaining: usize },
  /// Same as `BackfillMiddleZooms`, but specifically for the last iteration
  FinalBackfill { bit: bool, remaining: usize },
}

struct Encoder<'a, I, M> {
  zoomer: Zoomer,
  input: I,
  model: &'a mut M,
  state: EncoderState,
}

impl<'a, I, M> Encoder<'a, I, M> {
  fn new(input: I, model: &'a mut M) -> Self {
    Self {
      zoomer: Zoomer::new(),
      input,
      model,
      state: EncoderState::NextPrediction {
        pending_middle_zooms: 0,
      },
    }
  }
}

impl<'a, I, M> Encoder<'a, I, M>
where
  I: Iterator<Item = M::Token>,
  M: PredictionModel,
{
  fn read_next_token(&mut self, pending_middle_zooms: usize) -> Option<bool> {
    let Some(token) = self.input.next() else {
      return self.finalize(pending_middle_zooms);
    };

    let sample = {
      let distr = self.model.predict_next();
      distr.p(token.clone())
    };
    self.model.advance(token);

    debug_assert_ne!(sample.p, Fixed32::zero());

    let result = self.zoomer.refine(sample);
    self.do_left_right_zoom(result, pending_middle_zooms)
  }

  fn do_left_right_zoom(
    &mut self,
    result: LeftRightZoomResult,
    total_pending_middle_zooms: usize,
  ) -> Option<bool> {
    match result {
      LeftRightZoomResult::Zoom { right } => {
        if total_pending_middle_zooms > 0 {
          self.state = EncoderState::BackfillMiddleZooms {
            bit: !right,
            remaining: total_pending_middle_zooms,
          };
        } else {
          self.state = EncoderState::LeftRightZoom;
        }
        Some(right)
      }
      LeftRightZoomResult::Done {
        pending_middle_zooms,
      } => {
        self.state = EncoderState::NextPrediction {
          pending_middle_zooms: total_pending_middle_zooms + pending_middle_zooms,
        };
        None
      }
    }
  }

  fn left_right_zoom(&mut self) -> Option<bool> {
    let result = self.zoomer.left_right_zoom();
    self.do_left_right_zoom(result, 0)
  }

  fn finalize(&mut self, pending_middle_zooms: usize) -> Option<bool> {
    let high = self.zoomer.hi() >= 3 * Fixed32::quarter();
    self.state = EncoderState::FinalBackfill {
      bit: !high,
      remaining: pending_middle_zooms + 1,
    };
    Some(high)
  }
}

impl<'a, I, M> Iterator for Encoder<'a, I, M>
where
  I: Iterator<Item = M::Token>,
  M: PredictionModel,
{
  type Item = bool;

  fn next(&mut self) -> Option<bool> {
    loop {
      let maybe_bit = match &mut self.state {
        EncoderState::BackfillMiddleZooms { remaining: 0, .. } => self.left_right_zoom(),
        EncoderState::FinalBackfill { remaining: 0, .. } => return None,
        EncoderState::BackfillMiddleZooms { bit, remaining }
        | EncoderState::FinalBackfill { bit, remaining } => {
          *remaining -= 1;
          Some(*bit)
        }
        EncoderState::LeftRightZoom => self.left_right_zoom(),
        EncoderState::NextPrediction {
          pending_middle_zooms,
        } => {
          let pending_middle_zooms = *pending_middle_zooms;
          self.read_next_token(pending_middle_zooms)
        }
      };

      if let Some(bit) = maybe_bit {
        return Some(bit);
      }
    }
  }
}

pub fn encode<M: PredictionModel>(
  input: impl Iterator<Item = M::Token>,
  model: &mut M,
) -> impl Iterator<Item = bool> {
  Encoder::new(input.chain(std::iter::once(M::Token::end())), model)
}
