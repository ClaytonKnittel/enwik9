#[derive(Clone, Copy, Debug)]
pub struct LogicalCoord {
  pub r: usize,
  pub c: usize,
}

#[derive(Clone, Copy)]
pub struct MemoryCoord {
  pub r: usize,
  pub c: usize,
}

pub trait Indexer: Clone + Copy {
  fn to_raw(coord: LogicalCoord) -> MemoryCoord;
  fn to_logical(coord: MemoryCoord) -> LogicalCoord;
}

#[derive(Clone, Copy)]
pub struct RowMajorIndex {
  pub r: usize,
  pub c: usize,
}

impl Indexer for RowMajorIndex {
  fn to_raw(coord: LogicalCoord) -> MemoryCoord {
    MemoryCoord {
      r: coord.r,
      c: coord.c,
    }
  }

  fn to_logical(coord: MemoryCoord) -> LogicalCoord {
    LogicalCoord {
      r: coord.r,
      c: coord.c,
    }
  }
}

#[derive(Clone, Copy)]
pub struct ColMajorIndex {
  pub r: usize,
  pub c: usize,
}

impl Indexer for ColMajorIndex {
  fn to_raw(coord: LogicalCoord) -> MemoryCoord {
    MemoryCoord {
      r: coord.c,
      c: coord.r,
    }
  }

  fn to_logical(coord: MemoryCoord) -> LogicalCoord {
    LogicalCoord {
      r: coord.c,
      c: coord.r,
    }
  }
}
