//! Procedural macros for `auga`: `#[derive(ConfigSchema)]` / `#[param(...)]`.
//!
//! This crate provides `#[derive(ConfigSchema)]`, which turns a plain
//! configuration struct into a self-describing, self-validating config
//! section. The generated code implements
//! `auga_core::config::ConfigSchema`, so a crate using the derive must have
//! `auga_core` in scope under that name — depend on `auga_core` (which
//! re-exports this derive next to the trait) rather than on this crate
//! directly.
//!
//! # The attribute grammar
//!
//! Every field needs `#[param(...)]` metadata — a field with no `param`
//! attribute is a compile error, so nothing is silently excluded from the
//! schema. Keys may be split across multiple `#[param(...)]` attributes, but
//! each key may appear only once across all of a field's attributes. The keys:
//!
//! | Key | Value | Meaning |
//! |---|---|---|
//! | `min = EXPR` | expression comparable to the field | inclusive lower bound, checked by `validate` |
//! | `max = EXPR` | expression comparable to the field | inclusive upper bound, checked by `validate` |
//! | `default = EXPR` | expression | recommended value, shown in the schema output |
//! | `unit = "…"` | string literal | physical unit, shown in the schema output |
//! | `description = "…"` | string literal | one-line doc, shown in the schema output |
//! | `nested` | — | the field is itself a `ConfigSchema` section |
//!
//! - **`description` is required** on every non-`nested` field: the schema
//!   is the self-documenting `auga config schema` output, and an
//!   undocumented parameter would print as a bare name.
//! - **`min`/`max` are inclusive** expressions used in generated comparisons
//!   with the field; Rust must be able to type-check those comparisons.
//!   `NaN` never satisfies a bound, so a `NaN` value in a bounded float field
//!   fails validation rather than sneaking through.
//! - **`nested`** cannot be combined with `min`, `max`, `default` or `unit`
//!   (it may carry a `description`). The field's type must itself implement
//!   `ConfigSchema`; its parameters appear in the schema under the composed
//!   path (`map.voxel`), and validation errors name that full path.
//! - **`default` is schema metadata only**: the derive neither implements
//!   [`Default`] nor fills a missing value during deserialisation. It does not
//!   change Serde behavior; any Serde defaults declared separately still apply.
//!
//! # What is a compile error
//!
//! Malformed derive input is rejected at compile time with a spanned
//! `compile_error!`, never a panic in the macro:
//!
//! - deriving on an enum, union, tuple struct or unit struct;
//! - a field with no `#[param(...)]` attribute;
//! - a non-`nested` field without a `description`;
//! - an unknown key (`#[param(foo = 1)]`);
//! - a duplicate key, including one repeated across multiple
//!   `#[param(...)]` attributes;
//! - `nested` combined with `min`/`max`/`default`/`unit`;
//! - `#[param = ...]` instead of `#[param(...)]`.
//!
//! For example, deriving on an enum does not compile:
//!
//! ```compile_fail
//! #[derive(auga_derive::ConfigSchema)]
//! enum Mode {
//!     Fast,
//!     Slow,
//! }
//! ```
//!
//! …and neither does a field without a `description`:
//!
//! ```compile_fail
//! #[derive(auga_derive::ConfigSchema)]
//! struct Cfg {
//!     #[param(min = 1, max = 8)]
//!     depth: u32,
//! }
//! ```
//!
//! Malformed *values* (an out-of-range field in a parsed config) are runtime
//! `Err`s from `ConfigSchema::validate`, naming the exact field path — a
//! library path must not panic.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

use proc_macro::TokenStream;
use proc_macro2::{Delimiter, TokenStream as TokenStream2, TokenTree};
use quote::quote;
use syn::punctuated::Punctuated;
use syn::token::Comma;
use syn::{
    Data, DataStruct, DeriveInput, Expr, Field, Fields, FieldsNamed, LitStr, Meta,
    parse_macro_input,
};

/// Derives `auga_core::config::ConfigSchema` for a configuration struct.
///
/// See the crate-level documentation for the full `#[param(...)]` attribute
/// grammar and the list of compile-time errors. Working examples live on
/// `auga_core::config`, which re-exports this derive next to the trait.
#[proc_macro_derive(ConfigSchema, attributes(param))]
pub fn derive_config_schema(input: TokenStream) -> TokenStream {
    let input = parse_macro_input!(input as DeriveInput);
    expand(&input)
        .unwrap_or_else(syn::Error::into_compile_error)
        .into()
}

/// Expands the derive, or returns a spanned error to be rendered as
/// `compile_error!`.
fn expand(input: &DeriveInput) -> syn::Result<TokenStream2> {
    let fields = named_fields(input)?;
    let plans = fields
        .iter()
        .map(FieldPlan::parse)
        .collect::<syn::Result<Vec<_>>>()?;

    let ident = &input.ident;
    let name = ident.to_string();
    let (impl_generics, ty_generics, where_clause) = input.generics.split_for_impl();

    let specs = plans.iter().map(FieldPlan::spec);
    let checks = plans.iter().map(FieldPlan::check);

    Ok(quote! {
        #[automatically_derived]
        #[allow(unused_qualifications, clippy::used_underscore_binding)]
        impl #impl_generics ::auga_core::config::ConfigSchema for #ident #ty_generics #where_clause {
            fn schema() -> ::auga_core::config::Schema {
                ::auga_core::config::Schema {
                    name: #name,
                    params: ::std::vec![ #( #specs ),* ],
                }
            }

            // `!(a >= b)` is deliberate: unlike `a < b` it also fails for a
            // `NaN` value, which must never validate against a bound.
            #[allow(clippy::neg_cmp_op_on_partial_ord)]
            fn validate_at(
                &self,
                __path: &str,
            ) -> ::core::result::Result<(), ::auga_core::config::ConfigError> {
                #( #checks )*
                ::core::result::Result::Ok(())
            }
        }
    })
}

/// Extracts the named fields of a struct, or errors for every other shape.
fn named_fields(input: &DeriveInput) -> syn::Result<&Punctuated<Field, Comma>> {
    match &input.data {
        Data::Struct(DataStruct {
            fields: Fields::Named(FieldsNamed { named, .. }),
            ..
        }) => Ok(named),
        Data::Struct(_) => Err(syn::Error::new_spanned(
            &input.ident,
            "#[derive(ConfigSchema)] requires a struct with named fields (tuple and unit structs are not supported)",
        )),
        Data::Enum(_) => Err(syn::Error::new_spanned(
            &input.ident,
            "#[derive(ConfigSchema)] cannot be derived for an enum; wrap the choice in a struct field",
        )),
        Data::Union(_) => Err(syn::Error::new_spanned(
            &input.ident,
            "#[derive(ConfigSchema)] cannot be derived for a union",
        )),
    }
}

/// One field's fully parsed and validated `#[param(...)]` plan.
struct FieldPlan {
    ident: syn::Ident,
    name: String,
    ty: syn::Type,
    min: Option<Expr>,
    max: Option<Expr>,
    default: Option<Expr>,
    unit: Option<String>,
    description: Option<String>,
    nested: bool,
}

impl FieldPlan {
    /// Parses and validates one field's `#[param(...)]` attribute.
    fn parse(field: &Field) -> syn::Result<Self> {
        let Some(ident) = field.ident.clone() else {
            return Err(syn::Error::new_spanned(
                field,
                "#[derive(ConfigSchema)] supports only named fields",
            ));
        };
        let raw = RawParam::parse(field)?;
        if !raw.present {
            return Err(syn::Error::new_spanned(
                &ident,
                format!("field `{ident}` needs a `#[param(...)]` attribute"),
            ));
        }
        if raw.nested
            && (raw.min.is_some()
                || raw.max.is_some()
                || raw.default.is_some()
                || raw.unit.is_some())
        {
            return Err(syn::Error::new_spanned(
                &ident,
                "`nested` cannot be combined with `min`, `max`, `default`, or `unit`; the nested type carries its own schema",
            ));
        }
        if !raw.nested && raw.description.is_none() {
            return Err(syn::Error::new_spanned(
                &ident,
                format!(
                    "field `{ident}` needs a `description = \"...\"`; the schema output is self-documenting"
                ),
            ));
        }
        let name = ident.to_string();
        Ok(Self {
            ident,
            name,
            ty: field.ty.clone(),
            min: raw.min,
            max: raw.max,
            default: raw.default,
            unit: raw.unit,
            description: raw.description,
            nested: raw.nested,
        })
    }

    /// The `ParamSpec` literal describing this field in `schema()`.
    fn spec(&self) -> TokenStream2 {
        let name = &self.name;
        let ty = &self.ty;
        let ty_text = source_text(&quote!(#ty));
        let min = opt_str(self.min.as_ref().map(|e| source_text(&quote!(#e))));
        let max = opt_str(self.max.as_ref().map(|e| source_text(&quote!(#e))));
        let default = opt_str(self.default.as_ref().map(expr_source_text));
        let unit = opt_str(self.unit.clone());
        let description = opt_str(self.description.clone());
        let nested = if self.nested {
            quote! {
                ::core::option::Option::Some(
                    <#ty as ::auga_core::config::ConfigSchema>::schema()
                )
            }
        } else {
            quote! { ::core::option::Option::None }
        };
        quote! {
            ::auga_core::config::ParamSpec {
                name: #name,
                ty: #ty_text,
                min: #min,
                max: #max,
                default: #default,
                unit: #unit,
                description: #description,
                nested: #nested,
            }
        }
    }

    /// The `validate_at` statements checking this field.
    fn check(&self) -> TokenStream2 {
        let ident = &self.ident;
        let name = &self.name;
        if self.nested {
            let ty = &self.ty;
            return quote! {
                <#ty as ::auga_core::config::ConfigSchema>::validate_at(
                    &self.#ident,
                    &::auga_core::config::join_path(__path, #name),
                )?;
            };
        }
        let mut checks = TokenStream2::new();
        if let Some(min) = &self.min {
            let constraint = format!("min {}", source_text(&quote!(#min)));
            checks.extend(bound_check(
                ident,
                name,
                &quote! { self.#ident >= #min },
                &constraint,
            ));
        }
        if let Some(max) = &self.max {
            let constraint = format!("max {}", source_text(&quote!(#max)));
            checks.extend(bound_check(
                ident,
                name,
                &quote! { self.#ident <= #max },
                &constraint,
            ));
        }
        checks
    }
}

/// Builds one inclusive-bound check returning `ConfigError::OutOfRange`.
fn bound_check(
    ident: &syn::Ident,
    name: &str,
    ok: &TokenStream2,
    constraint: &str,
) -> TokenStream2 {
    quote! {
        if !(#ok) {
            return ::core::result::Result::Err(
                ::auga_core::config::ConfigError::OutOfRange {
                    path: ::auga_core::config::join_path(__path, #name),
                    value: ::std::string::ToString::to_string(&self.#ident),
                    constraint: ::std::string::String::from(#constraint),
                },
            );
        }
    }
}

/// The source text of a token stream with insignificant whitespace removed,
/// while preserving whitespace inside literal tokens.
fn source_text(tokens: &TokenStream2) -> String {
    let mut text = String::new();
    let mut previous_was_ident = false;
    for token in tokens.clone() {
        let is_ident = matches!(&token, TokenTree::Ident(_));
        if previous_was_ident && is_ident {
            text.push(' ');
        }
        text.push_str(&match token {
            TokenTree::Group(group) => {
                let (open, close) = match group.delimiter() {
                    Delimiter::Parenthesis => ("(", ")"),
                    Delimiter::Brace => ("{", "}"),
                    Delimiter::Bracket => ("[", "]"),
                    Delimiter::None => ("", ""),
                };
                format!("{open}{}{close}", source_text(&group.stream()))
            }
            other => other.to_string(),
        });
        previous_was_ident = is_ident;
    }
    text
}

/// Preserves whitespace inside string-literal defaults while compacting other
/// expressions.
fn expr_source_text(expr: &Expr) -> String {
    if let Expr::Lit(syn::ExprLit {
        lit: syn::Lit::Str(lit),
        ..
    }) = expr
    {
        quote!(#lit).to_string()
    } else {
        source_text(&quote!(#expr))
    }
}

/// Lowers an optional string to an `Option<&'static str>` literal.
fn opt_str(value: Option<String>) -> TokenStream2 {
    value.map_or_else(
        || quote! { ::core::option::Option::None },
        |s| quote! { ::core::option::Option::Some(#s) },
    )
}

/// The raw, unvalidated contents of a field's `#[param(...)]` attributes.
#[derive(Default)]
struct RawParam {
    present: bool,
    min: Option<Expr>,
    max: Option<Expr>,
    default: Option<Expr>,
    unit: Option<String>,
    description: Option<String>,
    nested: bool,
}

impl RawParam {
    /// Collects every `#[param(...)]` attribute on a field.
    fn parse(field: &Field) -> syn::Result<Self> {
        let mut raw = Self::default();
        for attr in &field.attrs {
            if !attr.path().is_ident("param") {
                continue;
            }
            raw.present = true;
            match &attr.meta {
                Meta::Path(_) => {} // bare `#[param]`; rejected later unless nested/documented
                Meta::List(_) => attr.parse_nested_meta(|meta| raw.absorb(&meta))?,
                Meta::NameValue(_) => {
                    return Err(syn::Error::new_spanned(
                        &attr.meta,
                        "use `#[param(...)]`, not `#[param = ...]`",
                    ));
                }
            }
        }
        Ok(raw)
    }

    /// Absorbs one `key` / `key = value` inside `#[param(...)]`.
    fn absorb(&mut self, meta: &syn::meta::ParseNestedMeta<'_>) -> syn::Result<()> {
        if meta.path.is_ident("min") {
            if self.min.is_some() {
                return Err(meta.error("duplicate `min` key in `#[param(...)]`"));
            }
            self.min = Some(meta.value()?.parse()?);
            Ok(())
        } else if meta.path.is_ident("max") {
            if self.max.is_some() {
                return Err(meta.error("duplicate `max` key in `#[param(...)]`"));
            }
            self.max = Some(meta.value()?.parse()?);
            Ok(())
        } else if meta.path.is_ident("default") {
            if self.default.is_some() {
                return Err(meta.error("duplicate `default` key in `#[param(...)]`"));
            }
            self.default = Some(meta.value()?.parse()?);
            Ok(())
        } else if meta.path.is_ident("unit") {
            if self.unit.is_some() {
                return Err(meta.error("duplicate `unit` key in `#[param(...)]`"));
            }
            self.unit = Some(meta.value()?.parse::<LitStr>()?.value());
            Ok(())
        } else if meta.path.is_ident("description") {
            if self.description.is_some() {
                return Err(meta.error("duplicate `description` key in `#[param(...)]`"));
            }
            self.description = Some(meta.value()?.parse::<LitStr>()?.value());
            Ok(())
        } else if meta.path.is_ident("nested") {
            if self.nested {
                return Err(meta.error("duplicate `nested` key in `#[param(...)]`"));
            }
            self.nested = true;
            Ok(())
        } else {
            Err(meta.error(
                "unknown `#[param(...)]` key (expected `min`, `max`, `default`, `unit`, `description`, or `nested`)",
            ))
        }
    }
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    reason = "tests may panic on an unexpected expansion"
)]
mod tests {
    use super::expand;
    use syn::parse_quote;

    fn err_of(input: syn::DeriveInput) -> String {
        expand(&input).unwrap_err().to_string()
    }

    #[test]
    fn enum_input_is_rejected() {
        let msg = err_of(parse_quote! {
            enum Mode { Fast, Slow }
        });
        assert!(msg.contains("cannot be derived for an enum"), "{msg}");
    }

    #[test]
    fn tuple_struct_is_rejected() {
        let msg = err_of(parse_quote! {
            struct Cfg(f64);
        });
        assert!(msg.contains("named fields"), "{msg}");
    }

    #[test]
    fn missing_param_attribute_is_rejected() {
        let msg = err_of(parse_quote! {
            struct Cfg { voxel: f64 }
        });
        assert!(msg.contains("needs a `#[param(...)]` attribute"), "{msg}");
    }

    #[test]
    fn missing_description_is_rejected() {
        let msg = err_of(parse_quote! {
            struct Cfg {
                #[param(min = 0.001, max = 1.0)]
                voxel: f64,
            }
        });
        assert!(msg.contains("needs a `description"), "{msg}");
    }

    #[test]
    fn nested_with_bounds_is_rejected() {
        let msg = err_of(parse_quote! {
            struct Cfg {
                #[param(nested, min = 1)]
                map: MapCfg,
            }
        });
        assert!(msg.contains("`nested` cannot be combined"), "{msg}");
    }

    #[test]
    fn unknown_key_is_rejected() {
        let msg = err_of(parse_quote! {
            struct Cfg {
                #[param(frobnicate = 3, description = "x")]
                voxel: f64,
            }
        });
        assert!(msg.contains("unknown `#[param(...)]` key"), "{msg}");
    }

    #[test]
    fn name_value_attribute_form_is_rejected() {
        let msg = err_of(parse_quote! {
            struct Cfg {
                #[param = "voxel"]
                voxel: f64,
            }
        });
        assert!(msg.contains("not `#[param = ...]`"), "{msg}");
    }

    #[test]
    fn duplicate_param_key_in_one_attribute_is_rejected() {
        let msg = err_of(parse_quote! {
            struct Cfg {
                #[param(min = 0.1, min = 0.9, description = "voxel edge")]
                voxel: f64,
            }
        });
        assert!(msg.contains("duplicate `min`"), "{msg}");
    }

    #[test]
    fn duplicate_param_key_across_attributes_is_rejected() {
        let msg = err_of(parse_quote! {
            struct Cfg {
                #[param(description = "first")]
                #[param(description = "second")]
                voxel: f64,
            }
        });
        assert!(msg.contains("duplicate `description`"), "{msg}");
    }

    #[test]
    fn valid_input_expands_with_bounds_and_paths() {
        let input: syn::DeriveInput = parse_quote! {
            struct Cfg {
                #[param(min = 0.001, max = 1.0, default = 0.01, unit = "m", description = "voxel edge")]
                voxel: f64,
                #[param(nested)]
                inner: Inner,
            }
        };
        let generated = expand(&input).unwrap().to_string();
        assert!(generated.contains("OutOfRange"));
        assert!(generated.contains("min 0.001"));
        assert!(generated.contains("max 1.0"));
        assert!(generated.contains("join_path"));
        assert!(generated.contains("validate_at"));
    }

    #[test]
    fn type_text_keeps_required_space_after_lifetime() {
        let input: syn::DeriveInput = parse_quote! {
            struct Cfg {
                #[param(description = "label")]
                label: &'static str,
            }
        };
        let generated = expand(&input).unwrap().to_string();
        assert!(generated.contains(r#"ty : "&'static str""#), "{generated}");
    }

    #[test]
    fn string_literal_default_preserves_internal_whitespace() {
        let input: syn::DeriveInput = parse_quote! {
            struct Cfg {
                #[param(default = "10 Hz", description = "rate")]
                rate: String,
            }
        };
        let generated = expand(&input).unwrap().to_string();
        assert!(generated.contains(r#"\"10 Hz\""#), "{generated}");
    }

    #[test]
    fn expression_default_preserves_string_literal_whitespace() {
        let input: syn::DeriveInput = parse_quote! {
            struct Cfg {
                #[param(default = concat!("10 Hz", " rate"), description = "rate")]
                rate: String,
            }
        };
        let generated = expand(&input).unwrap().to_string();
        assert!(
            generated.contains(r#"concat!(\"10 Hz\",\" rate\")"#),
            "{generated}"
        );
    }
}
