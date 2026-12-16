use crate::{
  array::ArrayDim,
  index::{
    coord::{LogicalCoord, MemoryIndex},
    transpose::Transposed,
  },
};

pub mod coord;
pub mod transpose;

pub trait Indexer {
  type Transposed: Indexer<Transposed = Self>;

  fn to_raw(coord: LogicalCoord, dim: ArrayDim) -> MemoryIndex;
  fn to_logical(coord: MemoryIndex, dim: ArrayDim) -> LogicalCoord;
}

pub mod detail {
  use super::*;

  pub struct RowMajorIndexImpl;
  impl Indexer for RowMajorIndexImpl {
    type Transposed = Transposed<Self>;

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
}

pub type RowMajorIndex = detail::RowMajorIndexImpl;
pub type ColMajorIndex = Transposed<detail::RowMajorIndexImpl>;
