use std::marker::PhantomData;

use crate::{
  array::ArrayDim,
  index::{
    Indexer,
    coord::{LogicalCoord, MemoryIndex},
  },
};

pub struct Transposed<I> {
  _phantom: PhantomData<I>,
}
impl<I> Indexer for Transposed<I>
where
  I: Indexer<Transposed = Transposed<I>>,
{
  type Transposed = I;

  fn to_raw(coord: LogicalCoord, dim: ArrayDim) -> MemoryIndex {
    I::to_raw(
      LogicalCoord {
        r: coord.c,
        c: coord.r,
      },
      ArrayDim { w: dim.h, h: dim.w },
    )
  }

  fn to_logical(coord: MemoryIndex, dim: ArrayDim) -> LogicalCoord {
    let LogicalCoord { r, c } = I::to_logical(coord, ArrayDim { w: dim.h, h: dim.w });
    LogicalCoord { r: c, c: r }
  }
}
