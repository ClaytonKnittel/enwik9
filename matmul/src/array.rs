pub struct Array2D<T, const H: usize, const W: usize> {
  array: [[T; W]; H],
}
