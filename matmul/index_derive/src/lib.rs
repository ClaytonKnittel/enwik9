use proc_macro2::{Span, TokenStream};
use quote::{ToTokens, quote};
use syn::{
  Data, DataStruct, DeriveInput, Error, Field, Type, Visibility, parse_macro_input,
  spanned::Spanned,
};

fn struct_data(input: DeriveInput) -> syn::Result<DataStruct> {
  let data = match input.data {
    Data::Struct(data) => return Ok(data),
    Data::Enum(data) => data.enum_token.to_token_stream(),
    Data::Union(data) => data.union_token.to_token_stream(),
  };

  Err(Error::new_spanned(
    data,
    "Can only derive `Indexer` on a struct",
  ))
}

fn find_field<'a>(data: &'a DataStruct, name: &str) -> syn::Result<&'a Field> {
  data
    .fields
    .iter()
    .find(|field| field.ident.as_ref().is_some_and(|ident| ident == name))
    .ok_or_else(|| {
      Error::new_spanned(
        &data.fields,
        format!("`Indexer` requires a field named `{name}`"),
      )
    })
}

fn expect_ty_is_primitive(ty: &Type, prim_ty: &str) -> syn::Result<()> {
  if let Type::Path(path) = ty {
    let segments = &path.path.segments;
    if segments.len() == 1 && segments.first().is_some_and(|first| first.ident == prim_ty) {
      return Ok(());
    }
  }

  Err(Error::new_spanned(
    ty,
    format!("`Indexer` requires type `{prim_ty}`"),
  ))
}

fn expect_field_is_pub(field: &Field) -> syn::Result<()> {
  if !matches!(field.vis, Visibility::Public(_)) {
    let span = if matches!(field.vis, Visibility::Inherited) {
      field.ident.as_ref().unwrap().span()
    } else {
      field.vis.span()
    };
    Err(Error::new(span, "`Indexer` fields should be `pub`"))
  } else {
    Ok(())
  }
}

fn build_indexer(input: DeriveInput) -> syn::Result<TokenStream> {
  let struct_name = input.ident.clone();
  let data = struct_data(input)?;
  let r_field = find_field(&data, "r")?;
  let c_field = find_field(&data, "c")?;

  expect_field_is_pub(r_field)?;
  expect_field_is_pub(c_field)?;
  expect_ty_is_primitive(&r_field.ty, "usize")?;
  expect_ty_is_primitive(&c_field.ty, "usize")?;

  Ok(quote! {
    impl crate::index::IndexerImpl for #struct_name {
      fn from_memory_coord(coord: MemoryCoord) -> Self {
        Self {
          r: coord.r,
          c: coord.c,
        }
      }

      fn to_memory_coord(self) -> MemoryCoord {
        MemoryCoord {
          r: self.r,
          c: self.c,
        }
      }
    }
  })
}

#[proc_macro_derive(Indexer)]
pub fn derive_indexer(input: proc_macro::TokenStream) -> proc_macro::TokenStream {
  let input = parse_macro_input!(input as DeriveInput);
  match build_indexer(input) {
    Ok(stream) => stream,
    Err(err) => err.to_compile_error(),
  }
  .into()
}
