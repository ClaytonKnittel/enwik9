use std::{
  alloc::{Layout, alloc, dealloc},
  marker::PhantomData,
  mem::ManuallyDrop,
  ops::{Index, IndexMut},
  slice,
};

use cknittel_util::array_slice_of::ArraySliceOf;

use crate::index::{
  Indexer,
  coord::{LogicalCoord, MemoryIndex},
};

#[derive(Clone, Copy)]
pub struct ArrayDim {
  pub w: usize,
  pub h: usize,
}

pub struct Array2D<T, const H: usize, const W: usize, const ALIGN: usize, I> {
  array: *mut T,
  _phony: PhantomData<I>,
}

impl<T, const H: usize, const W: usize, const ALIGN: usize, I> Array2D<T, H, W, ALIGN, I> {
  pub const fn dim() -> ArrayDim {
    ArrayDim { w: W, h: H }
  }

  fn layout() -> Layout {
    Layout::from_size_align(
      H * W * std::mem::size_of::<T>(),
      std::mem::align_of::<T>().max(ALIGN),
    )
    .unwrap()
  }

  pub fn slice(&self) -> &[T] {
    unsafe { slice::from_raw_parts(self.array, H * W) }
  }

  pub fn slice_mut(&mut self) -> &mut [T] {
    unsafe { slice::from_raw_parts_mut(self.array, H * W) }
  }

  pub fn at(&self, i: MemoryIndex) -> &T {
    &self.slice()[i.0]
  }

  pub fn at_mut(&mut self, i: MemoryIndex) -> &mut T {
    &mut self.slice_mut()[i.0]
  }

  pub fn slice_of_mut<const N: usize>(&mut self, i: MemoryIndex) -> &mut [T; N] {
    self.slice_mut().slice_of_mut::<N>(i.0)
  }
}

impl<T, const H: usize, const W: usize, const ALIGN: usize, I> Array2D<T, H, W, ALIGN, I>
where
  I: Indexer,
{
  pub fn from_fn<F: FnMut(LogicalCoord) -> T>(mut f: F) -> Self {
    let array = unsafe { alloc(Self::layout()) as *mut T };

    for i in 0..H * W {
      let coord = I::to_logical(MemoryIndex(i), Self::dim());
      let v = f(coord);
      unsafe {
        array.add(i).write(v);
      }
    }

    Self {
      array,
      _phony: PhantomData,
    }
  }

  pub fn iter(&self) -> impl Iterator<Item = (LogicalCoord, &T)> {
    self
      .slice()
      .iter()
      .enumerate()
      .map(|(i, v)| (I::to_logical(MemoryIndex(i), Self::dim()), v))
  }

  pub fn iter_mut(&mut self) -> impl Iterator<Item = (LogicalCoord, &mut T)> {
    self
      .slice_mut()
      .iter_mut()
      .enumerate()
      .map(|(i, v)| (I::to_logical(MemoryIndex(i), Self::dim()), v))
  }

  pub fn transpose(self) -> Array2D<T, W, H, ALIGN, I::Transposed> {
    // Skip dropping `self` since we are taking ownership of its backing array
    let s = ManuallyDrop::new(self);
    Array2D {
      array: s.array,
      _phony: PhantomData,
    }
  }
}

impl<T, const H: usize, const W: usize, const ALIGN: usize, I> Drop for Array2D<T, H, W, ALIGN, I> {
  fn drop(&mut self) {
    if core::mem::needs_drop::<T>() {
      for i in 0..H * W {
        unsafe {
          self.array.add(i).drop_in_place();
        }
      }
    }
    unsafe {
      dealloc(self.array as *mut u8, Self::layout());
    }
  }
}

impl<T, const H: usize, const W: usize, const ALIGN: usize, I> Clone for Array2D<T, H, W, ALIGN, I>
where
  T: Clone,
{
  fn clone(&self) -> Self {
    let array = unsafe { alloc(Self::layout()) as *mut T };

    for i in 0..H * W {
      let v = self.at(MemoryIndex(i)).clone();
      unsafe {
        array.add(i).write(v);
      }
    }

    Self {
      array,
      _phony: PhantomData,
    }
  }
}

impl<T, const H: usize, const W: usize, const ALIGN: usize, I> Index<LogicalCoord>
  for Array2D<T, H, W, ALIGN, I>
where
  I: Indexer,
{
  type Output = T;

  fn index(&self, index: LogicalCoord) -> &Self::Output {
    let i = I::to_raw(index, Self::dim());
    self.at(i)
  }
}

impl<T, const H: usize, const W: usize, const ALIGN: usize, I> IndexMut<LogicalCoord>
  for Array2D<T, H, W, ALIGN, I>
where
  I: Indexer,
{
  fn index_mut(&mut self, index: LogicalCoord) -> &mut Self::Output {
    let i = I::to_raw(index, Self::dim());
    self.at_mut(i)
  }
}

#[cfg(test)]
mod tests {
  use std::any::Any;

  use crate::index::RowMajorIndex;
  use googletest::prelude::*;

  use super::*;

  #[gtest]
  fn test_u32() {
    let array =
      Array2D::<u32, 2, 3, 8, RowMajorIndex>::from_fn(|LogicalCoord { r, c }| (10 * r + c) as u32);

    expect_eq!(array[LogicalCoord { r: 0, c: 0 }], 0);
    expect_eq!(array[LogicalCoord { r: 0, c: 1 }], 1);
    expect_eq!(array[LogicalCoord { r: 0, c: 2 }], 2);
    expect_eq!(array[LogicalCoord { r: 1, c: 0 }], 10);
    expect_eq!(array[LogicalCoord { r: 1, c: 1 }], 11);
    expect_eq!(array[LogicalCoord { r: 1, c: 2 }], 12);
  }

  #[gtest]
  fn test_transpose() {
    let array =
      Array2D::<u32, 2, 3, 4, RowMajorIndex>::from_fn(|LogicalCoord { r, c }| (10 * r + c) as u32);

    expect_eq!(array[LogicalCoord { r: 0, c: 0 }], 0);
    expect_eq!(array[LogicalCoord { r: 0, c: 1 }], 1);
    expect_eq!(array[LogicalCoord { r: 0, c: 2 }], 2);
    expect_eq!(array[LogicalCoord { r: 1, c: 0 }], 10);
    expect_eq!(array[LogicalCoord { r: 1, c: 1 }], 11);
    expect_eq!(array[LogicalCoord { r: 1, c: 2 }], 12);

    let array = array.transpose();
    expect_eq!(array[LogicalCoord { r: 0, c: 0 }], 0);
    expect_eq!(array[LogicalCoord { r: 0, c: 1 }], 10);
    expect_eq!(array[LogicalCoord { r: 1, c: 0 }], 1);
    expect_eq!(array[LogicalCoord { r: 1, c: 1 }], 11);
    expect_eq!(array[LogicalCoord { r: 2, c: 0 }], 2);
    expect_eq!(array[LogicalCoord { r: 2, c: 1 }], 12);
  }

  #[gtest]
  fn transpose_of_transpose_eq_self() {
    let array =
      Array2D::<u32, 2, 3, 4, RowMajorIndex>::from_fn(|LogicalCoord { r, c }| (10 * r + c) as u32);
    let expected_id = Any::type_id(&array);

    let transposed = array.transpose();
    let transposed_id = Any::type_id(&transposed);

    let array = transposed.transpose();
    let id = Any::type_id(&array);

    expect_eq!(id, expected_id);
    expect_ne!(transposed_id, expected_id);
  }
}
