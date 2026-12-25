mod array;
#[cfg(target_feature = "fma")]
mod avx_util;
pub mod index;
pub mod matrix;
#[cfg(target_feature = "fma")]
mod micro_kernel_avx;
#[cfg(not(any(target_feature = "fma", target_feature = "sme")))]
mod micro_kernel_generic;
#[cfg(target_feature = "sme")]
mod micro_kernel_sme;
pub mod mul;
#[cfg(target_feature = "fma")]
mod silu;
#[cfg(test)]
mod test_util;
