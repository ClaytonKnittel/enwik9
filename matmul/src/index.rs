use std::{marker::PhantomData, ops::Add};

use crate::array::ArrayDim;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LogicalCoord {
  pub r: usize,
  pub c: usize,
}

#[derive(Clone, Copy)]
pub struct MemoryIndex(pub usize);

impl Add<usize> for MemoryIndex {
  type Output = Self;

  fn add(self, rhs: usize) -> Self {
    Self(self.0 + rhs)
  }
}

pub trait Indexer {
  fn to_raw(coord: LogicalCoord, dim: ArrayDim) -> MemoryIndex;
  fn to_logical(coord: MemoryIndex, dim: ArrayDim) -> LogicalCoord;
}

pub struct TransposeOf<I> {
  _phantom: PhantomData<I>,
}
impl<I> Indexer for TransposeOf<I>
where
  I: Indexer,
{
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

pub struct RowMajorIndex;
impl Indexer for RowMajorIndex {
  fn to_raw(coord: LogicalCoord, dim: ArrayDim) -> MemoryIndex {
    MemoryIndex(coord.r * dim.w + coord.c)
  }

  fn to_logical(i: MemoryIndex, dim: ArrayDim) -> LogicalCoord {
    LogicalCoord {
      r: i.0 / dim.w,
      c: i.0 % dim.w,
    }
  }
}

pub type ColMajorIndex = TransposeOf<RowMajorIndex>;
