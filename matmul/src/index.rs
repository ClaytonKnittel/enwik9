use crate::array::ArrayDim;

#[derive(Clone, Copy, Debug)]
pub struct LogicalCoord {
  pub r: usize,
  pub c: usize,
}

#[derive(Clone, Copy)]
pub struct MemoryIndex(pub usize);

pub trait Indexer: Clone + Copy {
  fn to_raw(coord: LogicalCoord, dim: ArrayDim) -> MemoryIndex;
  fn to_logical(coord: MemoryIndex, dim: ArrayDim) -> LogicalCoord;
}

#[derive(Clone, Copy)]
pub struct RowMajorIndex {
  pub r: usize,
  pub c: usize,
}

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

#[derive(Clone, Copy)]
pub struct ColMajorIndex {
  pub r: usize,
  pub c: usize,
}

impl Indexer for ColMajorIndex {
  fn to_raw(coord: LogicalCoord, dim: ArrayDim) -> MemoryIndex {
    MemoryIndex(coord.c * dim.h + coord.r)
  }

  fn to_logical(i: MemoryIndex, dim: ArrayDim) -> LogicalCoord {
    LogicalCoord {
      r: i.0 % dim.h,
      c: i.0 / dim.h,
    }
  }
}
