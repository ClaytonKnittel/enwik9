use index_derive::Indexer;

#[derive(Clone, Copy, Debug)]
pub struct LogicalCoord {
  pub r: usize,
  pub c: usize,
}

impl LogicalCoord {
  pub fn to_index<I: Indexer>(self) -> I {
    I::from_coord(self)
  }
}

#[derive(Clone, Copy, Indexer)]
pub struct MemoryCoord {
  pub r: usize,
  pub c: usize,
}

#[doc(hidden)]
pub trait IndexerImpl: Clone + Copy {
  fn from_memory_coord(coord: MemoryCoord) -> Self;
  fn to_memory_coord(self) -> MemoryCoord;
}

pub trait Indexer: IndexerImpl {
  fn from_coord(coord: LogicalCoord) -> Self;
  fn to_coord(self) -> LogicalCoord;
}

impl<I: Indexer> From<I> for LogicalCoord {
  fn from(value: I) -> Self {
    value.to_coord()
  }
}

#[derive(Clone, Copy, Indexer)]
pub struct RowMajorIndex {
  pub r: usize,
  pub c: usize,
}

impl Indexer for RowMajorIndex {
  fn from_coord(coord: LogicalCoord) -> Self {
    Self {
      r: coord.r,
      c: coord.c,
    }
  }

  fn to_coord(self) -> LogicalCoord {
    LogicalCoord {
      r: self.r,
      c: self.c,
    }
  }
}

#[derive(Clone, Copy, Indexer)]
pub struct ColMajorIndex {
  pub r: usize,
  pub c: usize,
}

impl Indexer for ColMajorIndex {
  fn from_coord(coord: LogicalCoord) -> Self {
    Self {
      r: coord.c,
      c: coord.r,
    }
  }

  fn to_coord(self) -> LogicalCoord {
    LogicalCoord {
      r: self.c,
      c: self.r,
    }
  }
}
