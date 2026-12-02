//! A small, lazy, named-variable lambda-calculus engine with Church-encoded
//! data, shared thunks, effectful builtins, and ASCII I/O.
//!
//! Expressions are stored as *flat token vectors* ([`Expr`]) instead of
//! recursive syntax trees. Evaluation runs on explicit stacks, so neither
//! deeply nested terms nor long reduction chains consume the call stack.
//!
//! # Quick start
//!
//! ```
//! use lambda::prelude::*;
//!
//! let mut term = Term::parse("(λm n f x. m f (n f x)) 3 4")?;
//! assert_eq!(term.as_numeral()?, 7);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! The doctests assume the crate is called `lambda`; adjust the name if yours
//! differs.
//!
//! # Concrete syntax
//!
//! ```text
//! expr   := atom* lambda | atom+          application, left-associative
//! atom   := ident                         variable
//!         | '#' ident                     named constant (resolved on use)
//!         | '@' ident                     builtin function
//!         | digits                        Church numeral (at most 1000)
//!         | '\'' char '\''                Church numeral of an ASCII character
//!         | '"' chars '"'                 Church-encoded list of numerals
//!         | '[' (expr (',' expr)* ','?)? ']' Church-encoded list
//!         | '(' expr ')'
//!
//! lambda := ('λ' | '\') ident+ '.' expr
//!          the body extends as far right as possible
//!
//! ident  := ((alphanumeric except 'λ') | '_' | '\'')+
//! ```
//!
//! Applications associate to the left. `λx y. e` is shorthand for
//! `λx. λy. e`. Literals support the escapes `\n \t \r \0 \\ \' \"` and
//! `\u{HEX}` (ASCII only). Numerals, characters and strings are
//! ASCII-oriented; identifiers may contain any Unicode alphanumeric.
//!
//! # Evaluation model
//!
//! - **Flat representation.** A [`Tok::Lam`] token extends over the rest of
//!   its enclosing group; [`Tok::Open`] / [`Tok::Close`] delimit groups. There
//!   is no recursive expression type, so derived `Clone`, `Eq` and `Drop` are
//!   plain loops and can never overflow the stack.
//! - **Call-by-need.** Beta reduction stores non-trivial arguments in the
//!   term's thunk store and substitutes [`Tok::Thunk`] indices, so duplicated
//!   arguments are evaluated at most once.
//! - **Thunk splitting.** A thunk whose evaluation ran an
//!   [`Purity::Effectful`] builtin is *not* cached; each use runs it again.
//! - **Explicit stacks.** Redex search uses a work stack; thunk forcing and
//!   builtin continuations use a frame stack. See the `driver` module.
//! - **Shared step budget.** Everything belonging to one run (nested
//!   evaluations included) draws from one budget.
//! - **Church encoding.** `0`, the empty list and `false` are the same term up
//!   to renaming, so they cannot be told apart without context.
//!
//! # Module map
//!
//! | Module | Job |
//! | --- | --- |
//! | `prelude` | The public re-exports. `use lambda::prelude::*;` |
//! | `tokens` | `Tok`, `Expr`, `Name`, `ThunkState` |
//! | `build` | Constructors for expressions and Church data |
//! | `spans` | Index/range helpers that recover structure from flat tokens |
//! | `canonical` | `canon`: removes redundant parentheses |
//! | `names` | Free variables, fresh names, the capture-aware rewriter |
//! | `readback` | Decoding numerals, lists and strings |
//! | `display` | Printing and thunk expansion |
//! | `syntax` | The parser and `ParseError` |
//! | `error` | The evaluation `Error` |
//! | `ascii_io` | Single-character reads and writes |
//! | `protocol` | `Purity`, `Strategy`, `Step`, `Cont`, `BuiltinFn` |
//! | `term` | The `Term` type and its builder methods |
//! | `subst` | `impl Term`: capture-avoiding substitution |
//! | `api` | `impl Term`: `evaluate`, `normalize`, `as_numeral`, ... |
//! | `driver` | `impl Term`: the frame-stack evaluator |
//! | `stdlib` | `impl Term`: core builtins, I/O, and constant libraries |

pub use prelude::*;

// ═════════════════════════════ prelude ═════════════════════════════

/// The crate's public surface.
pub mod prelude {
    //! The public API of the crate, re-exported in one place.
    //!
    //! ```
    //! use lambda::prelude::*;
    //!
    //! let e = parse(r"\x. x")?;
    //! assert_eq!(show(&e), "λx. x");
    //! # Ok::<(), ParseError>(())
    //! ```
    //!
    //! The crate root re-exports everything here as well, so
    //! `use lambda::*;` works too.

    pub use crate::build::{
        app, apps, builtin, church_numeral, constant, group, lam, lams, list, string, unit, var,
    };
    pub use crate::canonical::canon;
    pub use crate::display::show;
    pub use crate::error::Error;
    pub use crate::names::{free_names, free_names_in, names_of, names_of_in, occurs_free};
    pub use crate::protocol::{BuiltinFn, Cont, DEFAULT_STEP_LIMIT, Purity, Step, Strategy, cont};
    pub use crate::readback::{as_church_numeral, as_list, as_string};
    pub use crate::syntax::{MAX_LITERAL_NUMERAL, ParseError, parse};
    pub use crate::term::Term;
    pub use crate::tokens::{Expr, Name, ThunkState, Tok};
}

// ═════════════════════════════ tokens ═════════════════════════════

mod tokens {
    //! The vocabulary every other module is written in.
    //!
    //! - [`Tok`] is one token of a flat expression.
    //! - [`Expr`] is a `Vec<Tok>`.
    //! - [`Name`] is a cheap-to-clone shared string.
    //! - [`ThunkState`] is the state of one entry in a term's thunk store.
    //!
    //! This module depends on nothing else in the crate.

    use std::rc::Rc;

    /// A reference-counted, immutable string used for all names.
    ///
    /// Cloning a `Name` bumps a reference count instead of copying text, which
    /// matters because evaluation clones tokens constantly.
    pub type Name = Rc<str>;

    /// Creates a [`Name`] from a string slice.
    ///
    /// The result owns a copy of `s`.
    pub(crate) fn name(s: &str) -> Name {
        Rc::from(s)
    }

    /// One token of a flat expression.
    ///
    /// Structure is carried by token *order* rather than by nesting:
    /// [`Tok::Open`] and [`Tok::Close`] delimit groups, and [`Tok::Lam`]
    /// extends over everything up to the end of its enclosing group.
    ///
    /// Expressions are expected to have balanced `Open`/`Close` tokens. The
    /// helpers in this crate tolerate malformed input without panicking in most
    /// places, but their results are then unspecified.
    ///
    /// `Clone`, `PartialEq` and `Eq` are derived. Two [`Tok::Thunk`] tokens are
    /// equal when their indices are equal, whichever [`Term`](crate::Term)
    /// owns the store.
    #[derive(Debug, Clone, PartialEq, Eq)]
    pub enum Tok {
        /// A variable reference.
        Var(Name),

        /// A reference to a named constant, `#name` in source.
        ///
        /// Resolved lazily, the first time the evaluator reaches it.
        Const(Name),

        /// A reference to a builtin function, `@name` in source.
        Builtin(Name),

        /// Introduces a lambda binding the contained parameter, `λname.` in
        /// source.
        ///
        /// The body is *not* stored here: it is simply every token after this
        /// one up to the end of the enclosing group. `λx y. b` is therefore two
        /// consecutive `Lam` tokens followed by the tokens of `b`.
        Lam(Name),

        /// Opens a parenthesized group.
        Open,

        /// Closes a parenthesized group.
        Close,

        /// A reference to entry `i` of the owning term's thunk store.
        ///
        /// The index is only meaningful together with the store it came from.
        /// Thunk tokens are created by the evaluator, never by the parser.
        Thunk(usize),
    }

    /// A lambda-calculus expression: a flat sequence of [`Tok`]s.
    pub type Expr = Vec<Tok>;

    /// The state of one shared lazy expression.
    ///
    /// The thunk store is append-only; a thunk moves between these states as it
    /// is forced.
    #[derive(Debug, Clone, PartialEq, Eq)]
    pub enum ThunkState {
        /// Not evaluated yet, or evaluated with observable effects and
        /// therefore deliberately *not* cached. The stored expression is the
        /// original one and will be evaluated again at the next use.
        Unevaluated(Expr),

        /// Evaluated without observable effects. The expression is the
        /// result and is reused at every later use.
        Evaluated(Expr),

        /// Currently being forced. Meeting it again means the thunk depends on
        /// itself.
        Evaluating,
    }

    /// Returns the store index if `t` is a [`Tok::Thunk`], else `None`.
    pub(crate) fn thunk_id(t: &Tok) -> Option<usize> {
        if let Tok::Thunk(i) = t {
            Some(*i)
        } else {
            None
        }
    }

    /// Returns the expression stored at `store[i]`, if one is available.
    ///
    /// Yields `None` when `i` is out of range or the thunk is
    /// [`ThunkState::Evaluating`] (that state holds no expression: the
    /// original is kept by the frame that is forcing the thunk). Never forces
    /// anything.
    pub(crate) fn contents(store: &[ThunkState], i: usize) -> Option<&Expr> {
        match store.get(i) {
            Some(ThunkState::Unevaluated(e) | ThunkState::Evaluated(e)) => Some(e),
            _ => None,
        }
    }
}

// ═════════════════════════════ build ═════════════════════════════

mod build {
    //! Constructors for flat expressions.
    //!
    //! Single tokens ([`var`], [`constant`], [`builtin`]), grouping
    //! ([`group`]), lambdas and applications ([`lam`], [`lams`], [`app`],
    //! [`apps`], [`unit`]) and Church encodings ([`church_numeral`], [`list`],
    //! [`string`]).
    //!
    //! Because lambdas have no closing token, the constructors must add
    //! parentheses themselves wherever a lambda would otherwise swallow
    //! tokens that come after it. [`app`] and [`wrap`] are where that happens.

    use crate::names::{fresh_name, names_of};
    use crate::tokens::{Expr, Tok, name};
    use std::collections::HashSet;

    /// Builds the one-token expression `n`.
    pub fn var(n: &str) -> Expr {
        vec![Tok::Var(name(n))]
    }

    /// Builds the one-token expression `#n`.
    ///
    /// The constant is not looked up here; that happens during evaluation.
    pub fn constant(n: &str) -> Expr {
        vec![Tok::Const(name(n))]
    }

    /// Builds the one-token expression `@n`.
    ///
    /// The builtin is not looked up here; that happens during evaluation.
    pub fn builtin(n: &str) -> Expr {
        vec![Tok::Builtin(name(n))]
    }

    /// Surrounds `e` with [`Tok::Open`] and [`Tok::Close`].
    ///
    /// # Examples
    ///
    /// ```
    /// use lambda::prelude::*;
    /// use std::rc::Rc;
    ///
    /// let e = group(var("x"));
    /// assert_eq!(e, vec![Tok::Open, Tok::Var(Rc::from("x")), Tok::Close]);
    /// ```
    pub fn group(e: Expr) -> Expr {
        let mut v = Vec::with_capacity(e.len() + 2);
        v.push(Tok::Open);
        v.extend(e);
        v.push(Tok::Close);
        v
    }

    /// Groups `e` only if it has more than one token.
    ///
    /// A one-token expression (or an empty one) is already atomic, so adding
    /// parentheses would be noise.
    pub(crate) fn wrap(e: Expr) -> Expr {
        if e.len() > 1 { group(e) } else { e }
    }

    /// Returns `true` if `e` contains a [`Tok::Lam`] outside of any group.
    ///
    /// Such a lambda swallows everything that is appended after `e`, so `e`
    /// must be parenthesized before it is used as a function.
    ///
    /// ```text
    /// g λx. x        -> true   (λ at depth 0)
    /// g (λx. x)      -> false  (λ at depth 1)
    /// ```
    fn has_top_level_lam(e: &[Tok]) -> bool {
        // `depth` is how many groups are open at the current token.
        let mut depth = 0usize;
        for tok in e {
            match tok {
                Tok::Open => depth += 1,
                Tok::Close => depth = depth.saturating_sub(1),
                Tok::Lam(_) if depth == 0 => return true,
                _ => {}
            }
        }
        false
    }

    /// Builds `λparam. body`.
    ///
    /// The body extends to the end of whatever group this expression ends up
    /// in; no parentheses are added around it.
    pub fn lam(param: &str, body: Expr) -> Expr {
        let mut v = vec![Tok::Lam(name(param))];
        v.extend(body);
        v
    }

    /// Builds `λp1 p2 …. body`, one [`Tok::Lam`] per parameter.
    ///
    /// An empty `params` returns `body` unchanged.
    ///
    /// # Examples
    ///
    /// ```
    /// use lambda::prelude::*;
    ///
    /// // λx. λy. x
    /// let k = lams(&["x", "y"], var("x"));
    /// assert_eq!(show(&k), "λx. λy. x");
    /// ```
    pub fn lams(params: &[&str], body: Expr) -> Expr {
        let mut v: Expr = params.iter().map(|p| Tok::Lam(name(p))).collect();
        v.extend(body);
        v
    }

    /// Builds the application `func arg`.
    ///
    /// `func` is parenthesized when it contains a lambda outside of any group
    /// (it would otherwise absorb `arg` into its body), and `arg` is
    /// parenthesized when it has more than one token.
    ///
    /// # Examples
    ///
    /// ```
    /// use lambda::prelude::*;
    ///
    /// let e = app(lam("x", var("x")), var("y"));
    /// assert_eq!(show(&e), "(λx. x) y");
    /// ```
    pub fn app(func: Expr, arg: Expr) -> Expr {
        // NOTE: checking only `func.first()` is not enough. In `g λx. x` the
        // lambda is not first, yet appending `y` would still put it inside
        // the lambda body, giving `g λx. x y`.
        let mut v = if has_top_level_lam(&func) {
            group(func)
        } else {
            func
        };
        v.extend(wrap(arg));
        v
    }

    /// Builds `((func a1) a2) …`, applying `func` to every argument in order.
    ///
    /// With no arguments, returns `func` unchanged.
    ///
    /// # Examples
    ///
    /// ```
    /// use lambda::prelude::*;
    ///
    /// let e = apps(var("f"), vec![var("x"), var("y")]);
    /// assert_eq!(show(&e), "f x y");
    /// ```
    pub fn apps(func: Expr, args: Vec<Expr>) -> Expr {
        args.into_iter().fold(func, app)
    }

    /// Builds the identity function `λu. u`.
    ///
    /// Also used as the "no useful result" value of effectful builtins.
    pub fn unit() -> Expr {
        lam("u", var("u"))
    }

    /// Builds the Church numeral `λf. λx. f (f (… (f x)))` with `value`
    /// applications of `f`.
    ///
    /// The tokens are produced directly, without recursion. For `value = 3`:
    ///
    /// ```text
    /// λf λx  f ( f ( f x ) )
    ///           ^   ^     ^^
    ///           |   |     |`-- value - 1 closing parens
    ///           |   |     `--- the final `x`
    ///           `---`--- one opening paren after every `f` except the last
    /// ```
    ///
    /// Huge values allocate proportionally huge vectors.
    ///
    /// # Examples
    ///
    /// ```
    /// use lambda::prelude::*;
    ///
    /// assert_eq!(show(&church_numeral(2)), "λf. λx. f (f x)");
    /// assert_eq!(as_church_numeral(&church_numeral(9)), Some(9));
    /// ```
    pub fn church_numeral(value: u32) -> Expr {
        let mut t = vec![Tok::Lam(name("f")), Tok::Lam(name("x"))];
        for i in 0..value {
            t.push(Tok::Var(name("f")));
            // Every `f` except the last one wraps the rest of the chain, so it
            // is followed by an `Open`. `i + 1 < value` means "this is not the
            // last application".
            if i + 1 < value {
                t.push(Tok::Open);
            }
        }
        t.push(Tok::Var(name("x")));
        // We pushed `value - 1` opens, so we need `value - 1` closes. The range
        // `1..value` has exactly that many elements (and is empty for 0 and 1).
        for _ in 1..value {
            t.push(Tok::Close);
        }
        t
    }

    /// Builds the Church list `λc. λn. c a (c b (… n))` from `items`.
    ///
    /// Each item is parenthesized if it has more than one token. The binder
    /// names are chosen to avoid every name occurring in the items; if `c` or
    /// `n` is taken, `c_0`, `n_0`, … are used.
    ///
    /// Items must not contain [`Tok::Thunk`] tokens: this function cannot
    /// check what a thunk index refers to.
    ///
    /// # Examples
    ///
    /// ```
    /// use lambda::prelude::*;
    ///
    /// let l = list(vec![church_numeral(1), church_numeral(2)]);
    /// assert_eq!(as_list(&l), Some(vec![church_numeral(1), church_numeral(2)]));
    /// assert_eq!(as_list(&list(vec![])), Some(vec![]));
    /// ```
    pub fn list(items: Vec<Expr>) -> Expr {
        let mut taken = HashSet::new();
        for item in &items {
            taken.extend(names_of(item));
        }
        let c = fresh_name("c", &taken);
        taken.insert(c.clone());
        let n = fresh_name("n", &taken);
        let count = items.len();
        let mut t = vec![Tok::Lam(name(&c)), Tok::Lam(name(&n))];
        for (i, item) in items.into_iter().enumerate() {
            // Each item contributes `c item` and, unless it is the last one,
            // an `Open` that wraps the *rest* of the list: c a ( c b ( c d n ) )
            t.push(Tok::Var(name(&c)));
            t.extend(wrap(item));
            if i + 1 < count {
                t.push(Tok::Open);
            }
        }
        t.push(Tok::Var(name(&n)));
        // `count - 1` opens were pushed, so push `count - 1` closes.
        for _ in 1..count {
            t.push(Tok::Close);
        }
        t
    }

    /// Converts an ASCII string into a Church list of character numerals.
    ///
    /// Returns `None` if `text` contains any non-ASCII character, rather than
    /// encoding it lossily.
    ///
    /// # Examples
    ///
    /// ```
    /// use lambda::prelude::*;
    ///
    /// let hello = string("Hello").unwrap();
    /// assert_eq!(as_string(&hello), Some("Hello".to_string()));
    /// assert!(string("Héllo").is_none());
    /// ```
    pub fn string(text: &str) -> Option<Expr> {
        if !text.is_ascii() {
            return None;
        }
        Some(list(
            text.bytes().map(|b| church_numeral(u32::from(b))).collect(),
        ))
    }
}

// ═════════════════════════════ spans ═════════════════════════════

mod spans {
    //! Index and range helpers for flat token slices.
    //!
    //! A flat vector hides its structure in the order of `Open`/`Close`
    //! tokens. These five functions recover that structure *as index
    //! ranges*, without copying (except [`operand`], which copies on purpose).
    //!
    //! # The three conventions
    //!
    //! 1. **Ranges are half-open.** `(start, end)` means `t[start..end]`:
    //!    `end` is the first token that is *not* part of the item. Lengths are
    //!    `end - start`, and the next item starts exactly at `end`.
    //! 2. **Indices are only valid while the vector is unchanged.** A range
    //!    is found, used, and thrown away; after any edit it must be
    //!    recomputed.
    //! 3. **`matching` is inclusive, `scope_end` is exclusive.** `matching`
    //!    returns the index *of* the `Close`; `scope_end` returns the index
    //!    *after* the last body token. This is the source of every `+ 1` you
    //!    will see below.
    //!
    //! # A worked example
    //!
    //! ```text
    //! index: 0  1  2   3  4  5  6  7  8  9  10 11
    //! token: f  (  λx  x  y  )  (  (  a  b  )  )
    //!
    //! matching(t, 1)   = 5        the Close that pairs with Open at 1
    //! scope_end(t, 2)  = 5        λx's body is t[3..5] = `x y`
    //! items(t, 0, 12)  = [(0,1), (1,6), (6,12)]      f   (λx. x y)   ((a b))
    //! peel(t, (1,6))   = (2,5)    the parens around the lambda are pointless
    //! peel(t, (6,12))  = (7,11)   outer pair pointless, inner `(a b)` is not
    //! operand(t, (6,12)) = [a, b] contents of (7,11) without its own parens
    //! ```

    use crate::tokens::{Expr, Tok};

    /// Returns the index of the `Close` matching the `Open` at `t[s]`.
    ///
    /// The result is **inclusive**: it is the position of the closing token
    /// itself, so the group occupies `t[s..=result]`, i.e. `s..result + 1`.
    ///
    /// If `t` is unbalanced, returns the last index of `t` (or `0` if `t` is
    /// empty) so that callers can keep going; the returned token is then not
    /// necessarily a `Close`.
    pub(crate) fn matching(t: &[Tok], s: usize) -> usize {
        // `depth` = number of groups opened but not yet closed, counting from
        // `s`. Because we start *on* the `Open`, depth is 1 after the first
        // token, and the first time it falls back to 0 we are standing on the
        // partner of the `Open` at `s`.
        let mut depth = 0i64;
        for (i, tok) in t.iter().enumerate().skip(s) {
            match tok {
                Tok::Open => depth += 1,
                Tok::Close => {
                    depth -= 1;
                    if depth == 0 {
                        return i;
                    }
                }
                _ => {}
            }
        }
        // Unbalanced input: fall back to the last valid index.
        t.len().saturating_sub(1)
    }

    /// Returns the **exclusive** end of the body of the lambda at `t[k]`.
    ///
    /// A lambda has no closing token; its body runs until the group that
    /// contains it ends. This scans right from `k + 1` and stops at the first
    /// `Close` that has no `Open` of its own inside the body, because that
    /// `Close` belongs to the enclosing group. The body is `t[k + 1..result]`.
    ///
    /// If no such `Close` exists the body runs to the end, and `t.len()` is
    /// returned.
    pub(crate) fn scope_end(t: &[Tok], k: usize) -> usize {
        // `depth` = groups opened *inside the body* and still open. A `Close`
        // at depth 0 therefore closes something opened *before* the lambda,
        // which is exactly where the body stops.
        let mut depth = 0i64;
        for (i, tok) in t.iter().enumerate().skip(k + 1) {
            match tok {
                Tok::Open => depth += 1,
                Tok::Close => {
                    if depth == 0 {
                        return i; // exclusive end: this `Close` is not ours
                    }
                    depth -= 1;
                }
                _ => {}
            }
        }
        t.len()
    }

    /// Splits `t[lo..hi]` into its top-level application items.
    ///
    /// Each returned `(start, end)` is a half-open range. In an application
    /// `f x y` the first item is the function and the rest are arguments.
    /// An item is:
    ///
    /// - a whole parenthesized group (`matching + 1` is its exclusive end),
    /// - a lambda together with *everything* to its right up to `hi`
    ///   (lambdas extend as far as possible, so nothing can follow one at the
    ///   same level), or
    /// - a single token.
    ///
    /// The ranges are contiguous and cover `lo..hi` exactly.
    pub(crate) fn items(t: &[Tok], lo: usize, hi: usize) -> Vec<(usize, usize)> {
        let mut out = Vec::new();
        // `i` is the start of the item we are about to cut off.
        let mut i = lo;
        while i < hi {
            // `e` is the exclusive end of that item.
            let e = match &t[i] {
                // `matching` gives the index of the `Close`; `+ 1` turns the
                // inclusive index into an exclusive end. `.min(hi)` keeps a
                // malformed group from escaping the requested range.
                Tok::Open => (matching(t, i) + 1).min(hi),
                // A lambda swallows the rest of the range.
                Tok::Lam(_) => hi,
                _ => i + 1,
            };
            out.push((i, e));
            // The next item starts exactly where this one ended.
            i = e;
        }
        out
    }

    /// Strips redundant parentheses from the item `t[s..e]`, by index only.
    ///
    /// While the item is a group whose inside is exactly one item, the group
    /// adds nothing, so the range is replaced by that inner item. Stops at the
    /// first range that is not such a group. Nothing is copied or modified.
    ///
    /// ```text
    /// ((λx. x))   -> λx. x       two pointless layers
    /// (f x)       -> (f x)       inside has two items: parens are meaningful
    /// ```
    pub(crate) fn peel(t: &[Tok], item: (usize, usize)) -> (usize, usize) {
        let (mut s, mut e) = item;
        // `e - s >= 2` guards against a one-token `Open` range in malformed
        // input; a real group has at least `Open` and `Close`.
        while matches!(t[s], Tok::Open) && e - s >= 2 {
            // Look at the *inside*: skip the `Open` (`s + 1`) and the `Close`
            // (`e - 1`, exclusive).
            let inner = items(t, s + 1, e - 1);
            if inner.len() == 1 {
                // Exactly one item inside: the parens were pointless, so
                // continue with that item's range.
                (s, e) = inner[0];
            } else {
                break; // 0 items (`()`) or 2+ items (an application): keep.
            }
        }
        (s, e)
    }

    /// Copies out the tokens of an argument, without its wrapping parentheses.
    ///
    /// The item is first [`peel`]ed. If what remains is still a group, it must
    /// be an application, and its *inside* (`s + 1..e - 1`) is copied so the
    /// consumer can decide how to re-wrap it. Otherwise it is a single token
    /// or a lambda, and the whole range is copied.
    ///
    /// ```text
    /// y        -> [y]
    /// (y)      -> [y]
    /// ((a b))  -> [a, b]
    /// (λx. x)  -> [λx, x]
    /// ```
    pub(crate) fn operand(t: &[Tok], item: (usize, usize)) -> Expr {
        let (s, e) = peel(t, item);
        if matches!(t[s], Tok::Open) {
            // `s + 1` skips the `Open`; `e - 1` (exclusive) drops the `Close`.
            t[s + 1..e - 1].to_vec()
        } else {
            t[s..e].to_vec()
        }
    }
}

// ═════════════════════════════ canonical ═════════════════════════════

mod canonical {
    //! Canonicalization: removing redundant parentheses.
    //!
    //! [`canon`] rewrites a token sequence so that equivalent expressions have
    //! identical tokens. It is applied before printing and before reading data
    //! back, so decoders only ever see one shape.
    //!
    //! # The one subtle rule
    //!
    //! Because a lambda extends as far right as possible, parentheses around
    //! a group that *contains* a lambda can never be dropped just because the
    //! group is the first thing in its parent: in `(g λx. x) y` the parens are
    //! what stops `y` from becoming part of the lambda body. Only groups with
    //! no lambda at all may be merged into their parent.

    use crate::spans::matching;
    use crate::tokens::{Expr, Tok};

    /// A token buffer for one nesting level, with a little metadata.
    ///
    /// ```text
    /// toks   the tokens collected so far at this level
    /// items  how many top-level application items there are, counting a lambda
    ///        as one item (everything after it is its body)
    /// lam    whether a lambda has been seen at this level
    /// ```
    struct Buf {
        /// Tokens accumulated at this level, with kept parentheses included.
        toks: Vec<Tok>,
        /// Number of top-level items before and including the first lambda.
        items: usize,
        /// `true` once a lambda has been pushed at this level.
        lam: bool,
    }

    impl Buf {
        /// An empty buffer.
        fn new() -> Self {
            Buf {
                toks: Vec::new(),
                items: 0,
                lam: false,
            }
        }

        /// Appends a non-delimiter token and updates the metadata.
        ///
        /// Before any lambda each token is a new item. The lambda token itself
        /// counts as an item and flips `lam`; after that every token is part
        /// of its body and no longer counts.
        fn push_atom(&mut self, t: Tok) {
            if !self.lam {
                self.items += 1;
                if matches!(t, Tok::Lam(_)) {
                    self.lam = true;
                }
            }
            self.toks.push(t);
        }
    }

    /// Returns `t` with every redundant pair of parentheses removed.
    ///
    /// One left-to-right pass with an explicit stack of buffers: an `Open`
    /// starts a new buffer, a `Close` finishes it and decides whether the
    /// finished group needs its parentheses:
    ///
    /// - A group starting with a lambda keeps them (its scope must stay
    ///   delimited).
    /// - A group containing a lambda anywhere keeps them, since the lambda
    ///   would otherwise swallow whatever follows (`(g λx. x) y`).
    /// - A group with a single item loses them: `(x)` is `x`.
    /// - The first item of its parent loses them if it contains no lambda:
    ///   `(f x) y` is `f x y`, because application is left-associative.
    /// - Parentheses around the whole expression are removed at the end.
    ///
    /// Malformed input is tolerated: a stray `Close` is ignored and unclosed
    /// groups are flushed back with their `Open` kept, so the result may still
    /// be malformed.
    ///
    /// Does no evaluation and never looks inside thunks.
    ///
    /// # Panics
    ///
    /// Never in practice: the `expect`s encode stack invariants (the root
    /// buffer always exists and is never popped by `Close`).
    pub fn canon(t: &[Tok]) -> Expr {
        // `stack[0]` is the root level; `stack.last()` is the innermost group.
        let mut stack = vec![Buf::new()];
        for tok in t {
            match tok {
                Tok::Open => stack.push(Buf::new()),
                Tok::Close => {
                    if stack.len() == 1 {
                        continue; // unbalanced `)`: ignore it
                    }
                    let inner = stack.pop().expect("stack is non-empty");
                    let starts_lam = matches!(inner.toks.first(), Some(Tok::Lam(_)));
                    let parent = stack.last_mut().expect("root buffer exists");
                    // The group may be spliced into its parent without
                    // parentheses only if it contains no lambda at all (a
                    // lambda inside would absorb the parent's later tokens)
                    // and either is a single item or starts its parent.
                    // A group that is the *first thing* in its parent loses its parentheses:
                    // either the parent is empty, or the parent's last token is a lambda
                    // parameter (so the group is the first item of that lambda's body).
                    let first_in_parent =
                        parent.toks.is_empty() || matches!(parent.toks.last(), Some(Tok::Lam(_)));
                    let mergeable =
                        !starts_lam && !inner.lam && (inner.items == 1 || first_in_parent);
                    if mergeable {
                        if !parent.lam {
                            // The group's items become items of the parent.
                            parent.items += inner.items;
                        }
                        parent.toks.extend(inner.toks);
                    } else {
                        // Keep the group as one item of the parent.
                        if !parent.lam {
                            parent.items += 1;
                        }
                        parent.toks.push(Tok::Open);
                        parent.toks.extend(inner.toks);
                        parent.toks.push(Tok::Close);
                    }
                }
                other => stack
                    .last_mut()
                    .expect("root buffer exists")
                    .push_atom(other.clone()),
            }
        }
        // Unclosed groups (malformed input): flush them into their parents
        // with their `Open` kept, innermost first.
        while stack.len() > 1 {
            let inner = stack.pop().expect("non-empty");
            let parent = stack.last_mut().expect("root buffer exists");
            parent.toks.push(Tok::Open);
            parent.toks.extend(inner.toks);
        }
        let mut out = stack.pop().expect("root buffer").toks;
        // Strip parentheses that wrap the *entire* expression. The group
        // spans everything exactly when its `Open` at 0 pairs with the very
        // last token (`matching` is inclusive, hence `len - 1`).
        while out.len() >= 2 && matches!(out[0], Tok::Open) && matching(&out, 0) == out.len() - 1 {
            out = out[1..out.len() - 1].to_vec();
        }
        out
    }
}

// ═════════════════════════════ names ═════════════════════════════

mod names {
    //! Names, free variables, fresh names, and the capture-aware rewriter.
    //!
    //! Everything that has to answer "which variables are in here?" lives in
    //! this module:
    //!
    //! - [`names_of`] / [`names_of_in`] collect every name that appears.
    //! - [`free_names`], [`free_names_in`] and [`occurs_free`] compute free
    //!   variables.
    //! - [`fresh_name`] picks an unused name.
    //! - [`flat`] is the single-pass rewriter that substitution is built on.
    //!
    //! # Why everything takes a thunk store
    //!
    //! A thunk's contents are generally *not* closed: their free variables are
    //! bound by whichever lambda surrounds the place where the thunk is used.
    //! With `λy. <thunk 0>` and thunk 0 holding `y`, that `y` is bound by the
    //! lambda. Any analysis that ignored thunks would miss it, so the `_in`
    //! functions look through reachable thunks.
    //!
    //! # Scope tracking
    //!
    //! [`scan_free`] and [`flat`] track binders as `(name, depth)` pairs, where
    //! `depth` is the number of open groups when the lambda was seen. A lambda
    //! scopes over the rest of *its group*, so a binder dies when the group it
    //! was introduced in closes, i.e. when the depth drops below its depth.
    //! Because deeper binders sit later in the vector, popping from the end is
    //! enough.

    use crate::build::group;
    use crate::tokens::{Expr, Name, ThunkState, Tok, contents, thunk_id};
    use std::collections::{HashMap, HashSet};

    /// Returns every name mentioned directly in `t`.
    ///
    /// Includes variables, constants, builtins and lambda parameters (bound or
    /// not). Thunk contents are not inspected; see [`names_of_in`].
    pub fn names_of(t: &[Tok]) -> HashSet<String> {
        t.iter()
            .filter_map(|tok| match tok {
                Tok::Var(n) | Tok::Const(n) | Tok::Builtin(n) | Tok::Lam(n) => Some(n.to_string()),
                _ => None,
            })
            .collect()
    }

    /// Returns the indices of every thunk reachable from `roots`, children
    /// before parents.
    ///
    /// Reachability follows [`Tok::Thunk`] tokens found inside thunk contents.
    /// Each index appears once, which also makes cycles terminate. Thunks
    /// whose contents are unavailable (for example `Evaluating` ones) are
    /// included but have no children.
    ///
    /// Implemented with an explicit stack of `(index, done)` pairs:
    ///
    /// ```text
    /// pop (i, false): first visit  -> push (i, true), then push its children
    /// pop (i, true):  all children have been popped by now -> emit i
    /// ```
    ///
    /// Pushing the `(i, true)` marker *before* the children is what makes the
    /// marker come out *after* them (the stack is last-in, first-out).
    pub(crate) fn reach_order(store: &[ThunkState], roots: &[Tok]) -> Vec<usize> {
        let mut order = Vec::new();
        let mut seen = HashSet::new();
        let mut stack: Vec<(usize, bool)> = roots
            .iter()
            .filter_map(thunk_id)
            .map(|i| (i, false))
            .collect();
        while let Some((i, done)) = stack.pop() {
            if done {
                order.push(i);
                continue;
            }
            // `insert` returns false if `i` was already seen: skip repeats.
            if !seen.insert(i) {
                continue;
            }
            if let Some(c) = contents(store, i) {
                stack.push((i, true));
                stack.extend(c.iter().filter_map(thunk_id).map(|j| (j, false)));
            }
        }
        order
    }

    /// Like [`names_of`], but also includes names inside reachable thunks.
    pub fn names_of_in(store: &[ThunkState], t: &[Tok]) -> HashSet<String> {
        let mut names = names_of(t);
        for i in reach_order(store, t) {
            if let Some(c) = contents(store, i) {
                names.extend(names_of(c));
            }
        }
        names
    }

    /// Computes the free variables of `t`, given the already-computed free
    /// variables of every thunk it refers to (`memo`).
    ///
    /// A thunk's free variables count as free in `t` unless a lambda around the
    /// thunk reference binds them. Thunks missing from `memo` contribute
    /// nothing. This function never looks inside thunks itself; callers
    /// prepare `memo` in children-first order (see [`free_names_in`]).
    fn scan_free(t: &[Tok], memo: &HashMap<usize, HashSet<String>>) -> HashSet<String> {
        let mut free = HashSet::new();
        // `(parameter, depth at which the lambda appeared)`.
        let mut scopes: Vec<(Name, i64)> = Vec::new();
        // Number of currently open groups.
        let mut depth = 0i64;
        for tok in t {
            match tok {
                Tok::Var(v) => {
                    if !scopes.iter().any(|(n, _)| n == v) {
                        free.insert(v.to_string());
                    }
                }
                Tok::Thunk(i) => {
                    if let Some(names) = memo.get(i) {
                        for f in names {
                            if !scopes.iter().any(|(n, _)| &**n == f.as_str()) {
                                free.insert(f.clone());
                            }
                        }
                    }
                }
                Tok::Lam(p) => scopes.push((p.clone(), depth)),
                Tok::Open => depth += 1,
                Tok::Close => {
                    depth -= 1;
                    // Drop binders introduced inside the group that just
                    // closed: those have a recorded depth greater than ours.
                    while scopes.last().is_some_and(|s| s.1 > depth) {
                        scopes.pop();
                    }
                }
                _ => {}
            }
        }
        free
    }

    /// Returns the free variables of `t`, looking through reachable thunks.
    ///
    /// Thunks are processed children-first so each thunk's free variables are
    /// computed once, from already-known results for its own children. Cyclic
    /// thunk references contribute nothing for the cyclic part.
    pub fn free_names_in(store: &[ThunkState], t: &[Tok]) -> HashSet<String> {
        let mut memo: HashMap<usize, HashSet<String>> = HashMap::new();
        for i in reach_order(store, t) {
            if let Some(c) = contents(store, i) {
                let free = scan_free(c, &memo);
                memo.insert(i, free);
            }
        }
        scan_free(t, &memo)
    }

    /// Returns the free variables of a thunk-free token sequence.
    ///
    /// # Examples
    ///
    /// ```
    /// use lambda::prelude::*;
    /// use std::{collections::HashSet, rc::Rc};
    ///
    /// // λx. x y
    /// let tokens = [
    ///     Tok::Lam(Rc::from("x")),
    ///     Tok::Var(Rc::from("x")),
    ///     Tok::Var(Rc::from("y")),
    /// ];
    /// assert_eq!(free_names(&tokens), HashSet::from(["y".to_string()]));
    /// ```
    pub fn free_names(t: &[Tok]) -> HashSet<String> {
        free_names_in(&[], t)
    }

    /// Returns whether `n` occurs free in the thunk-free sequence `t`.
    ///
    /// # Examples
    ///
    /// ```
    /// use lambda::prelude::*;
    /// use std::rc::Rc;
    ///
    /// let tokens = [
    ///     Tok::Lam(Rc::from("x")),
    ///     Tok::Var(Rc::from("x")),
    ///     Tok::Var(Rc::from("y")),
    /// ];
    /// assert!(!occurs_free(&tokens, "x"));
    /// assert!(occurs_free(&tokens, "y"));
    /// ```
    pub fn occurs_free(t: &[Tok], n: &str) -> bool {
        free_names(t).contains(n)
    }

    /// Picks a name based on `base` that is not in `taken`.
    ///
    /// If `base` is free it is returned as is. Otherwise candidates `stem_N`
    /// are tried: when `base` already ends in `_<digits>`, counting resumes
    /// from that number plus one (`item_3` → `item_4`); otherwise it starts at
    /// `base_0`. Overflowing counters restart at `0` and then saturate.
    ///
    /// Does not modify `taken`: callers reserve the result themselves.
    pub(crate) fn fresh_name(base: &str, taken: &HashSet<String>) -> String {
        if !taken.contains(base) {
            return base.to_owned();
        }
        let (stem, mut n) = match base.rsplit_once('_') {
            Some((stem, digits))
                if !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit()) =>
            {
                let next = digits
                    .parse::<u64>()
                    .ok()
                    .and_then(|v| v.checked_add(1))
                    .unwrap_or(0);
                (stem, next)
            }
            _ => (base, 0),
        };
        loop {
            let candidate = format!("{stem}_{n}");
            if !taken.contains(&candidate) {
                return candidate;
            }
            n = n.saturating_add(1);
        }
    }

    /// Rewrites `t` in one pass: replaces free `n` by `rep`, and remaps thunk
    /// references through `map`.
    ///
    /// - Every unshadowed `Var(n)` becomes `rep` (grouped if it has more than
    ///   one token, so it stays a single operand).
    /// - Every unshadowed `Thunk(i)` with `i` in `map` becomes `Thunk(map[i])`.
    /// - A lambda binding `n` shadows both kinds of replacement for the rest of
    ///   its group. Thunks are shadowed too: inside `λn.`, a thunk's free `n`
    ///   belongs to that lambda, not to the `n` being replaced.
    ///
    /// Returns the new tokens and whether anything was replaced.
    ///
    /// Scope tracking is the `(name, depth)` scheme described in the module
    /// docs. The input is not modified.
    pub(crate) fn flat(
        t: &[Tok],
        n: &str,
        rep: &[Tok],
        map: &HashMap<usize, usize>,
    ) -> (Expr, bool) {
        // A multi-token replacement must stay one operand after splicing.
        let rep_toks: Expr = if rep.len() == 1 {
            rep.to_vec()
        } else {
            group(rep.to_vec())
        };
        let mut out = Vec::with_capacity(t.len());
        // `(binder, depth at which its lambda appeared)`.
        let mut scopes: Vec<(Name, i64)> = Vec::new();
        let mut depth = 0i64;
        let mut changed = false;
        for tok in t {
            // Is some enclosing lambda currently binding `n`?
            let shadowed = scopes.iter().any(|(p, _)| &**p == n);
            match tok {
                Tok::Var(v) if &**v == n && !shadowed => {
                    out.extend(rep_toks.iter().cloned());
                    changed = true;
                }
                Tok::Thunk(i) if !shadowed && map.contains_key(i) => {
                    out.push(Tok::Thunk(map[i]));
                    changed = true;
                }
                Tok::Lam(p) => {
                    scopes.push((p.clone(), depth));
                    out.push(tok.clone());
                }
                Tok::Open => {
                    depth += 1;
                    out.push(Tok::Open);
                }
                Tok::Close => {
                    depth -= 1;
                    // Binders introduced inside the group that just closed
                    // (recorded depth > current depth) go out of scope.
                    while scopes.last().is_some_and(|s| s.1 > depth) {
                        scopes.pop();
                    }
                    out.push(Tok::Close);
                }
                other => out.push(other.clone()),
            }
        }
        (out, changed)
    }
}

// ═════════════════════════════ readback ═════════════════════════════

mod readback {
    //! Decoding evaluated expressions back into Rust values.
    //!
    //! After normalization, Church data is just tokens. These functions
    //! recognize the shapes and extract the values: [`as_church_numeral`],
    //! [`as_list`] and [`as_string`]. All of them [`canon`]icalize first (so
    //! they see one canonical shape) and expect thunk-free input.
    //!
    //! # How the shapes are read without recursion
    //!
    //! After canonicalization, `λf x. f (f (f x))` is the flat sequence
    //!
    //! ```text
    //! λf λx  f ( f ( f x ) )
    //! ```
    //!
    //! Every `f` that is followed by `(` increases a `depth` counter; the
    //! terminating `x` must then be followed by *exactly* `depth` closing
    //! parentheses and nothing else. That one check validates the whole shape,
    //! and the number of `f`s seen is the value.

    use crate::canonical::canon;
    use crate::names::free_names;
    use crate::spans::matching;
    use crate::tokens::{Expr, Tok};

    /// Reads a Church numeral `λf. λx. f (f (… x))` as a `u32`.
    ///
    /// Returns `None` if `t` has a different shape, if the two binders are the
    /// same name, or if the count does not fit in a `u32`.
    ///
    /// Zero is `λf. λx. x`, which is also the empty Church list and (up to
    /// renaming) `false`; it decodes as `Some(0)`.
    ///
    /// # Examples
    ///
    /// ```
    /// use lambda::prelude::*;
    ///
    /// assert_eq!(as_church_numeral(&church_numeral(5)), Some(5));
    /// assert_eq!(as_church_numeral(&church_numeral(0)), Some(0));
    /// assert_eq!(as_church_numeral(&var("x")), None);
    /// ```
    pub fn as_church_numeral(t: &[Tok]) -> Option<u32> {
        let t = canon(t);
        let (Tok::Lam(f), Tok::Lam(x)) = (t.first()?, t.get(1)?) else {
            return None;
        };
        if f == x {
            return None;
        }
        // i      : index of the next token to read (the two lambdas are 0, 1)
        // depth  : number of `(` opened by `f (` and not yet matched
        // count  : number of `f` applications seen
        // need_x : set after an `f` that was *not* followed by `(`; the only
        //          legal next token is then `x`
        let (mut i, mut depth, mut count, mut need_x) = (2usize, 0usize, 0u32, false);
        loop {
            // `?` turns "ran off the end" into `None`.
            match t.get(i)? {
                Tok::Var(v) if v == x => {
                    i += 1;
                    // Everything after `x` must be exactly `depth` closes.
                    let rest = &t[i..];
                    return (rest.len() == depth && rest.iter().all(|k| matches!(k, Tok::Close)))
                        .then_some(count);
                }
                Tok::Var(v) if v == f && !need_x => {
                    count = count.checked_add(1)?;
                    i += 1;
                    if matches!(t.get(i), Some(Tok::Open)) {
                        depth += 1;
                        i += 1; // skip the `(`
                    } else {
                        need_x = true;
                    }
                }
                _ => return None,
            }
        }
    }

    /// Reads a Church list `λc. λn. c a (c b (… n))` into its items.
    ///
    /// Each returned item is the item's own tokens, without wrapping
    /// parentheses. Returns `None` if the shape is wrong, the binders coincide,
    /// or an item mentions `c` or `n` freely (it would depend on binders that
    /// decoding removes).
    ///
    /// The empty list `λc. λn. n` is also the numeral zero; it decodes as
    /// `Some(vec![])`.
    ///
    /// # Examples
    ///
    /// ```
    /// use lambda::prelude::*;
    ///
    /// let l = list(vec![church_numeral(1), church_numeral(2)]);
    /// assert_eq!(as_list(&l), Some(vec![church_numeral(1), church_numeral(2)]));
    /// ```
    pub fn as_list(t: &[Tok]) -> Option<Vec<Expr>> {
        let t = canon(t);
        let (Tok::Lam(c), Tok::Lam(n)) = (t.first()?, t.get(1)?) else {
            return None;
        };
        if c == n {
            return None;
        }
        let mut found = Vec::new();
        // i     : index of the next token to read
        // depth : number of `(` opened for the nested tail `( c next … )`
        let (mut i, mut depth) = (2usize, 0usize);
        loop {
            match t.get(i)? {
                // End of the list: `n` followed by exactly `depth` closes.
                Tok::Var(v) if v == n => {
                    i += 1;
                    let rest = &t[i..];
                    return (rest.len() == depth && rest.iter().all(|k| matches!(k, Tok::Close)))
                        .then_some(found);
                }
                // A cons cell: `c item rest`.
                Tok::Var(v) if v == c => {
                    // `s` is where the item starts, `e` its exclusive end.
                    let s = i + 1;
                    let e = match t.get(s)? {
                        // A group item: `matching` is inclusive, so `+ 1`.
                        Tok::Open => matching(&t, s) + 1,
                        // A bare lambda item cannot be delimited here.
                        Tok::Lam(_) => return None,
                        _ => s + 1,
                    };
                    // Drop the item's own parentheses: `s + 1 .. e - 1`.
                    let item = if matches!(t[s], Tok::Open) {
                        t[s + 1..e - 1].to_vec()
                    } else {
                        t[s..e].to_vec()
                    };
                    let free = free_names(&item);
                    if free.contains(&**c) || free.contains(&**n) {
                        return None;
                    }
                    found.push(item);
                    // What follows the item is either the nested tail
                    // `( c … )` or the final `n`.
                    match t.get(e)? {
                        Tok::Open => {
                            depth += 1;
                            i = e + 1; // continue just after that `(`
                        }
                        Tok::Var(v) if v == n => i = e, // let the `n` arm finish
                        _ => return None,
                    }
                }
                _ => return None,
            }
        }
    }

    /// Reads a Church list of ASCII character numerals as a `String`.
    ///
    /// Fails (`None`) if `t` is not a list, an item is not a numeral, or a
    /// numeral is not an ASCII code. The empty list gives the empty string.
    ///
    /// # Examples
    ///
    /// ```
    /// use lambda::prelude::*;
    ///
    /// let text = string("Hello").unwrap();
    /// assert_eq!(as_string(&text), Some("Hello".to_string()));
    /// assert_eq!(as_string(&var("x")), None);
    /// ```
    pub fn as_string(t: &[Tok]) -> Option<String> {
        as_list(t)?
            .iter()
            .map(|item| char::from_u32(as_church_numeral(item)?).filter(char::is_ascii))
            .collect()
    }
}

// ═════════════════════════════ display ═════════════════════════════

mod display {
    //! Printing expressions.
    //!
    //! [`show`] formats tokens in the language's concrete syntax. [`expand`]
    //! is the thunk-aware helper behind [`Term::show`](crate::Term::show): it
    //! inlines thunk contents (with diagnostic placeholders for cycles and
    //! unavailable thunks) so the printed form is readable.

    use crate::canonical::canon;
    use crate::tokens::{Expr, ThunkState, Tok, contents, name};

    /// Formats `t` in the language's concrete syntax.
    ///
    /// The tokens are canonicalized first, so redundant parentheses never
    /// show up. Lambdas print as `λp. `. Thunk tokens print as `<thunk N>`
    /// (diagnostic output that does not parse back); use
    /// [`Term::show`](crate::Term::show) to see through thunks.
    ///
    /// For closed, thunk-free expressions the output parses back into the same
    /// canonical tokens.
    ///
    /// # Examples
    ///
    /// ```
    /// use lambda::prelude::*;
    ///
    /// let e = apps(lam("x", var("x")), vec![var("value")]);
    /// assert_eq!(show(&e), "(λx. x) value");
    /// ```
    pub fn show(t: &[Tok]) -> String {
        let mut s = String::new();
        for tok in canon(t) {
            // Put a space between tokens, except right after `(`, right after
            // a space already there (a lambda header ends with ". "), and
            // right before `)`.
            if !s.is_empty() && !s.ends_with('(') && !s.ends_with(' ') && !matches!(tok, Tok::Close)
            {
                s.push(' ');
            }
            match tok {
                Tok::Var(n) => s.push_str(&n),
                Tok::Const(n) => {
                    s.push('#');
                    s.push_str(&n);
                }
                Tok::Builtin(n) => {
                    s.push('@');
                    s.push_str(&n);
                }
                Tok::Lam(p) => {
                    s.push('λ');
                    s.push_str(&p);
                    s.push_str(". ");
                }
                Tok::Open => s.push('('),
                Tok::Close => s.push(')'),
                Tok::Thunk(i) => s.push_str(&format!("<thunk {i}>")),
            }
        }
        s
    }

    /// Replaces every reachable thunk reference in `t` by its contents, in
    /// parentheses.
    ///
    /// Uses an explicit stack of frames `(tokens, cursor, thunk)`:
    ///
    /// ```text
    /// tokens  the expression this frame is walking
    /// cursor  index of the next token of `tokens` to look at
    /// thunk   Some(i) if this frame is the expansion of thunk i, else None
    /// ```
    ///
    /// Reaching a thunk pushes a new frame for its contents and emits `(`;
    /// when a frame's cursor runs off its end, the frame is popped and (if it
    /// was a thunk frame) `)` is emitted.
    ///
    /// Placeholders (plain variables, not real thunks):
    ///
    /// - `<cycle>`: the thunk is already being expanded further up the stack.
    /// - `<evaluating>`: the thunk is in the [`ThunkState::Evaluating`] state.
    /// - `<thunk N>`: no contents and not evaluating (an invalid index).
    ///
    /// A thunk that occurs several times in *separate* places is expanded each
    /// time; only occurrences nested inside themselves count as cycles. The
    /// result is for display only.
    pub(crate) fn expand(store: &[ThunkState], t: &[Tok]) -> Expr {
        let mut out = Vec::new();
        let mut stack: Vec<(Expr, usize, Option<usize>)> = vec![(t.to_vec(), 0, None)];
        while let Some(frame) = stack.last_mut() {
            // Cursor ran off the end of this frame's tokens: it is finished.
            if frame.1 >= frame.0.len() {
                let done = stack.pop().expect("frame exists");
                if done.2.is_some() {
                    out.push(Tok::Close); // close the `(` emitted for the thunk
                }
                continue;
            }
            // Read the token under the cursor, then advance the cursor.
            let tok = frame.0[frame.1].clone();
            frame.1 += 1;
            match tok {
                Tok::Thunk(i) => match contents(store, i) {
                    // Contents available and not already on the active path:
                    // expand them in a new frame.
                    Some(c) if !stack.iter().any(|f| f.2 == Some(i)) => {
                        out.push(Tok::Open);
                        stack.push((c.clone(), 0, Some(i)));
                    }
                    // Contents available but we are already inside this thunk.
                    Some(_) => out.push(Tok::Var(name("<cycle>"))),
                    None if matches!(store.get(i), Some(ThunkState::Evaluating)) => {
                        out.push(Tok::Var(name("<evaluating>")));
                    }
                    None => out.push(Tok::Var(name(&format!("<thunk {i}>")))),
                },
                other => out.push(other),
            }
        }
        out
    }
}

// ═════════════════════════════ syntax ═════════════════════════════

mod syntax {
    //! Parsing source text into flat tokens.
    //!
    //! [`parse`] is one iterative loop with an explicit stack for nested
    //! groups and lists. Its character-level helpers (`skip_ws`, `ident`,
    //! `expect`, `escape`, `number`, `string_literal`, `char_literal`) all
    //! follow one cursor convention:
    //!
    //! > Every helper takes the full `&[char]` and a `&mut usize` cursor `i`.
    //! > On entry `i` points at the first character the helper owns; on
    //! > success `i` points at the first character it does *not* own. The
    //! > caller never computes how long a token was; it just looks at `i`
    //! > again. After an error `i` may point anywhere, and is never read
    //! > because the parse aborts.
    //!
    //! # Segments
    //!
    //! The output buffer `out` is a flat `Vec<Tok>`. The parser keeps `seg`,
    //! the index in `out` where the *current* group or list item began. It is
    //! used for two things: deciding whether the current segment is empty or
    //! ends in a dangling lambda ([`bad_end`]), and cutting out a finished
    //! list item (`out.split_off(seg)`). Entering a group or list saves the old
    //! `seg` on the stack (`prev_seg`); leaving restores it.

    use crate::build::{church_numeral, group, list, string};
    use crate::canonical::canon;
    use crate::tokens::{Expr, Tok, name};
    use std::fmt::{self, Display, Formatter};

    /// The largest value a numeric literal may have.
    ///
    /// Literals are expanded to Church numerals of that size, so the limit
    /// keeps source text from allocating without bound. It does not limit
    /// numerals built through other means.
    ///
    /// ```
    /// use lambda::prelude::*;
    ///
    /// assert_eq!(MAX_LITERAL_NUMERAL, 1_000);
    /// assert!(parse("1001").is_err());
    /// ```
    pub const MAX_LITERAL_NUMERAL: u32 = 1_000;

    /// An error produced by [`parse`].
    #[derive(Debug, PartialEq, Eq)]
    pub enum ParseError {
        /// The input ended inside an unfinished construct: an unclosed group,
        /// list or literal, a lambda without a body, or a truncated escape.
        UnexpectedEof,

        /// This character cannot appear at this position.
        Unexpected(char),

        /// An unsupported escape; holds the character after the backslash.
        /// `\q` yields `InvalidEscape('q')`.
        InvalidEscape(char),

        /// A malformed `\u{…}` escape; holds the text between the braces.
        InvalidUnicodeEscape(String),

        /// A character or string literal contains a non-ASCII character
        /// (directly or via `\u{…}`).
        NonAscii(char),

        /// A numeric literal exceeds [`MAX_LITERAL_NUMERAL`].
        NumberTooLarge,
    }

    impl Display for ParseError {
        /// Formats a short lowercase message. Characters are escaped with
        /// [`char::escape_default`] so control characters stay readable.
        ///
        /// ```
        /// use lambda::prelude::*;
        ///
        /// assert_eq!(ParseError::UnexpectedEof.to_string(), "unexpected end of input");
        /// assert_eq!(ParseError::Unexpected(')').to_string(), "unexpected character ')'");
        /// ```
        fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
            match self {
                Self::UnexpectedEof => write!(f, "unexpected end of input"),
                Self::Unexpected(c) => write!(f, "unexpected character '{}'", c.escape_default()),
                // A single literal backslash in the output: `\\` in the format
                // string is one backslash.
                Self::InvalidEscape(c) => {
                    write!(f, "invalid escape sequence '\\{}'", c.escape_default())
                }
                Self::InvalidUnicodeEscape(s) => write!(f, "invalid escape sequence '\\u{{{s}}}'"),
                Self::NonAscii(c) => {
                    write!(f, "non-ASCII character '{}' in literal", c.escape_default())
                }
                Self::NumberTooLarge => write!(f, "numeric literal exceeds {MAX_LITERAL_NUMERAL}"),
            }
        }
    }

    impl std::error::Error for ParseError {}

    /// Advances `i` past any whitespace (as defined by [`char::is_whitespace`]).
    fn skip_ws(c: &[char], i: &mut usize) {
        while *i < c.len() && c[*i].is_whitespace() {
            *i += 1;
        }
    }

    /// Builds the error describing the input at position `i`:
    /// [`ParseError::Unexpected`] for a character, [`ParseError::UnexpectedEof`]
    /// at the end.
    fn unexpected(c: &[char], i: usize) -> ParseError {
        c.get(i)
            .map_or(ParseError::UnexpectedEof, |&x| ParseError::Unexpected(x))
    }

    /// Parses an identifier starting at `*i`.
    ///
    /// An identifier is one or more characters that are alphanumeric (but not
    /// `λ`), `_`, or `'`. On success `*i` is just past it; the cursor is
    /// unchanged on failure.
    ///
    /// # Errors
    ///
    /// [`ParseError::Unexpected`] if the current character cannot start an
    /// identifier, [`ParseError::UnexpectedEof`] at the end of input.
    fn ident(c: &[char], i: &mut usize) -> Result<String, ParseError> {
        // `start` is remembered so we can slice `c[start..*i]` afterwards.
        let start = *i;
        while *i < c.len()
            && ((c[*i].is_alphanumeric() && c[*i] != 'λ') || c[*i] == '_' || c[*i] == '\'')
        {
            *i += 1;
        }
        if start == *i {
            // Consumed nothing: not an identifier.
            Err(unexpected(c, *i))
        } else {
            Ok(c[start..*i].iter().collect())
        }
    }

    /// Requires the character at `*i` to be `want` and consumes it.
    ///
    /// # Errors
    ///
    /// [`ParseError::Unexpected`] with the actual character, or
    /// [`ParseError::UnexpectedEof`] at the end of input.
    fn expect(c: &[char], i: &mut usize, want: char) -> Result<(), ParseError> {
        match c.get(*i) {
            Some(&x) if x == want => {
                *i += 1;
                Ok(())
            }
            Some(&x) => Err(ParseError::Unexpected(x)),
            None => Err(ParseError::UnexpectedEof),
        }
    }

    /// Returns `c` if it is ASCII, otherwise [`ParseError::NonAscii`].
    fn ascii(c: char) -> Result<char, ParseError> {
        if c.is_ascii() {
            Ok(c)
        } else {
            Err(ParseError::NonAscii(c))
        }
    }

    /// Parses an escape sequence; the leading backslash is already consumed.
    ///
    /// | Escape | Meaning |
    /// | --- | --- |
    /// | `\n` `\t` `\r` `\0` | line feed, tab, carriage return, NUL |
    /// | `\\` `\'` `\"` | backslash, apostrophe, double quote |
    /// | `\u{HEX}` | the Unicode scalar `HEX`, which must be ASCII |
    ///
    /// `*i` must point at the character after the backslash; on success it is
    /// just past the whole escape.
    ///
    /// # Errors
    ///
    /// [`ParseError::UnexpectedEof`], [`ParseError::InvalidEscape`],
    /// [`ParseError::InvalidUnicodeEscape`] or [`ParseError::NonAscii`].
    fn escape(c: &[char], i: &mut usize) -> Result<char, ParseError> {
        let ch = *c.get(*i).ok_or(ParseError::UnexpectedEof)?;
        *i += 1; // consume the escape character itself
        match ch {
            'n' => Ok('\n'),
            't' => Ok('\t'),
            'r' => Ok('\r'),
            '0' => Ok('\0'),
            '\\' | '\'' | '"' => Ok(ch),
            'u' => {
                expect(c, i, '{')?;
                // Collect everything up to the closing brace.
                let mut hex = String::new();
                loop {
                    match c.get(*i) {
                        None => return Err(ParseError::UnexpectedEof),
                        Some('}') => {
                            *i += 1; // consume the `}`
                            break;
                        }
                        Some(&x) => {
                            hex.push(x);
                            *i += 1;
                        }
                    }
                }
                let decoded = u32::from_str_radix(&hex, 16)
                    .ok()
                    .and_then(char::from_u32)
                    .ok_or(ParseError::InvalidUnicodeEscape(hex))?;
                ascii(decoded)
            }
            other => Err(ParseError::InvalidEscape(other)),
        }
    }

    /// Parses a run of ASCII digits at `*i` into a Church numeral.
    ///
    /// Accumulation saturates, so absurdly long digit strings cannot overflow;
    /// the saturated value is then rejected as too large. On success `*i` is
    /// past the last digit; on [`ParseError::NumberTooLarge`] it is also past
    /// the whole digit run.
    fn number(c: &[char], i: &mut usize) -> Result<Expr, ParseError> {
        let mut n: u32 = 0;
        while let Some(d) = c.get(*i).filter(|x| x.is_ascii_digit()) {
            n = n
                .saturating_mul(10)
                .saturating_add(d.to_digit(10).unwrap_or(0));
            *i += 1;
        }
        if n > MAX_LITERAL_NUMERAL {
            return Err(ParseError::NumberTooLarge);
        }
        Ok(church_numeral(n))
    }

    /// Parses a string literal body; the opening `"` is already consumed.
    ///
    /// Reads up to the closing unescaped `"`, decoding escapes, and returns
    /// the Church list of character numerals. `*i` ends just past the closing
    /// quote.
    ///
    /// # Panics
    ///
    /// Never in practice: every character is checked to be ASCII before it is
    /// added, which is the only way [`string`] can fail.
    fn string_literal(c: &[char], i: &mut usize) -> Result<Expr, ParseError> {
        let mut text = String::new();
        loop {
            let ch = *c.get(*i).ok_or(ParseError::UnexpectedEof)?;
            *i += 1;
            match ch {
                '"' => break,
                '\\' => text.push(escape(c, i)?),
                other => text.push(ascii(other)?),
            }
        }
        Ok(string(&text).expect("parser only accepts ASCII string characters"))
    }

    /// Parses a character literal body; the opening `'` is already consumed.
    ///
    /// Exactly one ASCII character (possibly an escape) followed by `'`.
    /// Returns its code as a Church numeral; `*i` ends just past the closing
    /// quote.
    fn char_literal(c: &[char], i: &mut usize) -> Result<Expr, ParseError> {
        let ch = *c.get(*i).ok_or(ParseError::UnexpectedEof)?;
        *i += 1;
        let value = match ch {
            '\\' => escape(c, i)?,
            '\'' => return Err(ParseError::Unexpected('\'')), // empty literal `''`
            other => ascii(other)?,
        };
        expect(c, i, '\'')?;
        Ok(church_numeral(value as u32))
    }

    /// One entry of the parser's stack of open constructs.
    ///
    /// Both variants remember `prev_seg`, the `seg` value to restore when the
    /// construct closes (see the module docs on segments).
    enum Open {
        /// An open `(`.
        Group {
            /// The enclosing segment's start index in the output buffer.
            prev_seg: usize,
        },
        /// An open `[`.
        List {
            /// Index in the output buffer where the list's content begins.
            /// Everything from here on is temporary item text; it is cut
            /// away and replaced by the encoded list when `]` is reached.
            start: usize,
            /// Items finished so far (each ended by a comma), as separate
            /// token vectors.
            items: Vec<Expr>,
            /// The enclosing segment's start index in the output buffer.
            prev_seg: usize,
        },
    }

    /// Returns `true` if the current segment `out[seg..]` is empty or ends in
    /// a lambda that has no body yet.
    ///
    /// Used to reject `()`, `[,]`, `(λx.)` and similar before closing a group
    /// or ending a list item. `seg` must be a valid index into `out`.
    fn bad_end(out: &[Tok], seg: usize) -> bool {
        out.len() == seg || matches!(out.last(), Some(Tok::Lam(_)))
    }

    /// Parses `source` into a canonical flat expression.
    ///
    /// Supported forms: identifiers, `#constants`, `@builtins`, decimal
    /// numerals (≤ [`MAX_LITERAL_NUMERAL`]), `'c'` characters, `"text"`
    /// strings, `[a, b, c]` lists (trailing comma allowed), parentheses, and
    /// lambdas `λx y. body` / `\x y. body`. Whitespace between elements is
    /// ignored; lambda bodies extend as far right as possible. See the
    /// crate-level docs for the grammar.
    ///
    /// The result is passed through [`canon`], so redundant parentheses in the
    /// source do not survive.
    ///
    /// # Errors
    ///
    /// A [`ParseError`] for premature end of input, mismatched or empty
    /// delimiters, lambdas without parameters or bodies, bad identifiers,
    /// non-ASCII literal text, bad escapes, and oversized numerals.
    ///
    /// # Examples
    ///
    /// ```
    /// use lambda::prelude::*;
    ///
    /// let e = parse(r"\x. x")?;
    /// assert_eq!(show(&e), "λx. x");
    ///
    /// assert_eq!(as_church_numeral(&parse("42")?), Some(42));
    ///
    /// let values = parse("[1, 2, 3]")?;
    /// assert_eq!(
    ///     as_list(&values),
    ///     Some(vec![church_numeral(1), church_numeral(2), church_numeral(3)])
    /// );
    /// # Ok::<(), ParseError>(())
    /// ```
    pub fn parse(source: &str) -> Result<Expr, ParseError> {
        let c: Vec<char> = source.chars().collect();
        // `i`: cursor into `c`.
        let mut i = 0usize;
        // `out`: the flat output tokens being built.
        let mut out: Expr = Vec::new();
        // `stack`: currently open groups and lists, innermost last.
        let mut stack: Vec<Open> = Vec::new();
        // `seg`: index in `out` where the current group/list item began.
        let mut seg = 0usize;

        loop {
            skip_ws(&c, &mut i);
            let Some(&ch) = c.get(i) else {
                // End of input: everything must be closed and complete.
                if !stack.is_empty() || bad_end(&out, seg) {
                    return Err(ParseError::UnexpectedEof);
                }
                break;
            };
            match ch {
                '(' => {
                    i += 1;
                    // Remember the old segment start, then start a new
                    // segment *after* the `Open` token we are about to push,
                    // so the `Open` itself is not part of the inner segment.
                    stack.push(Open::Group { prev_seg: seg });
                    out.push(Tok::Open);
                    seg = out.len();
                }
                ')' => {
                    // The innermost open construct must be a group.
                    let prev_seg = match stack.last() {
                        Some(Open::Group { prev_seg }) => *prev_seg,
                        _ => return Err(ParseError::Unexpected(')')),
                    };
                    // Reject `()` and `(λx.)`.
                    if bad_end(&out, seg) {
                        return Err(ParseError::Unexpected(')'));
                    }
                    i += 1;
                    stack.pop();
                    out.push(Tok::Close);
                    // Back to the enclosing segment.
                    seg = prev_seg;
                }
                '[' => {
                    i += 1;
                    // Nothing is pushed to `out` for `[`, so `start == seg`:
                    // both are "where the first item will begin".
                    stack.push(Open::List {
                        start: out.len(),
                        items: Vec::new(),
                        prev_seg: seg,
                    });
                    seg = out.len();
                }
                ',' => {
                    // Only legal inside a list, after a non-empty item.
                    if !matches!(stack.last(), Some(Open::List { .. })) || bad_end(&out, seg) {
                        return Err(ParseError::Unexpected(','));
                    }
                    i += 1;
                    // Cut the finished item off the end of `out`:
                    // `split_off(seg)` returns `out[seg..]` and truncates `out`
                    // back to length `seg`.
                    let item = out.split_off(seg);
                    if let Some(Open::List { items, .. }) = stack.last_mut() {
                        items.push(item);
                    }
                    // `out.len()` is `seg` again, so the next item starts here.
                    seg = out.len();
                }
                ']' => {
                    if !matches!(stack.last(), Some(Open::List { .. })) {
                        return Err(ParseError::Unexpected(']'));
                    }
                    // A dangling lambda as the last item (`[λx.]`) is an error.
                    if out.len() > seg && matches!(out.last(), Some(Tok::Lam(_))) {
                        return Err(ParseError::Unexpected(']'));
                    }
                    i += 1;
                    if let Some(Open::List {
                        start,
                        mut items,
                        prev_seg,
                    }) = stack.pop()
                    {
                        // A non-empty remainder is the last item. An empty one
                        // means `[]` or a trailing comma, which adds nothing.
                        if out.len() > seg {
                            items.push(out.split_off(seg));
                        }
                        // Discard anything left from `start` on (nothing, by
                        // construction) and append the encoded list instead.
                        out.truncate(start);
                        out.extend(group(list(items)));
                        seg = prev_seg;
                    }
                }
                '"' => {
                    i += 1;
                    out.extend(group(string_literal(&c, &mut i)?));
                }
                '\'' => {
                    i += 1;
                    out.extend(group(char_literal(&c, &mut i)?));
                }
                '\\' | 'λ' => {
                    i += 1;
                    // One or more parameter names, then a `.`.
                    let mut params = 0usize;
                    loop {
                        skip_ws(&c, &mut i);
                        if c.get(i) == Some(&'.') {
                            i += 1;
                            break;
                        }
                        out.push(Tok::Lam(name(&ident(&c, &mut i)?)));
                        params += 1;
                    }
                    if params == 0 {
                        return Err(ParseError::Unexpected('.'));
                    }
                }
                '#' => {
                    i += 1;
                    out.push(Tok::Const(name(&ident(&c, &mut i)?)));
                }
                '@' => {
                    i += 1;
                    out.push(Tok::Builtin(name(&ident(&c, &mut i)?)));
                }
                d if d.is_ascii_digit() => out.extend(group(number(&c, &mut i)?)),
                _ => out.push(Tok::Var(name(&ident(&c, &mut i)?))),
            }
        }
        Ok(canon(&out))
    }
}

// ═════════════════════════════ error ═════════════════════════════

mod error {
    //! The evaluation error type.
    //!
    //! [`Error`] covers everything that can go wrong while evaluating a term or
    //! reading a result back: I/O failures, bad output arguments, an exhausted
    //! step budget, cyclic thunks, constants that fail to parse, undecodable
    //! results, and free-form errors from custom builtins.

    use crate::syntax::ParseError;
    use std::fmt::{self, Display, Formatter};
    use std::io;

    /// An error produced while evaluating or reading back a
    /// [`Term`](crate::Term).
    ///
    /// Errors that wrap another error ([`Error::Io`], [`Error::Parse`])
    /// expose it through [`std::error::Error::source`].
    #[derive(Debug)]
    pub enum Error {
        /// An I/O failure other than end-of-input, which maps to
        /// [`Error::UnexpectedEof`] instead.
        Io(io::Error),

        /// Input ended while a character was required.
        UnexpectedEof,

        /// A non-ASCII value was read or written; holds the offending value.
        NotAscii(u32),

        /// `@Output` was given something that is not a Church numeral.
        InvalidOutput,

        /// The step budget ran out; holds the limit that was reached.
        ///
        /// The budget is shared by everything in one evaluation run, nested
        /// evaluations included.
        StepLimit(usize),

        /// A thunk was forced while it was already being evaluated: it
        /// depends on itself.
        CyclicThunk,

        /// A source-defined constant failed to parse when first used.
        Parse {
            /// Name of the constant.
            name: String,
            /// The underlying parse error.
            error: ParseError,
        },

        /// The result is not a Church numeral.
        NotNumeral,

        /// The result is not a Church list.
        NotList,

        /// The result is not a Church list of ASCII character numerals.
        NotString,

        /// A free-form message, typically from a custom builtin.
        Custom(String),
    }

    impl Display for Error {
        fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
            match self {
                Self::Io(e) => write!(f, "I/O error: {e}"),
                Self::UnexpectedEof => write!(f, "unexpected end of input"),
                Self::NotAscii(v) => write!(f, "not an ASCII value: {v}"),
                Self::InvalidOutput => write!(f, "output argument is not a Church numeral"),
                Self::StepLimit(n) => write!(f, "evaluation exceeded the step limit of {n}"),
                Self::CyclicThunk => write!(
                    f,
                    "cyclic dependency: a thunk was forced while already being evaluated"
                ),
                Self::Parse { name, error } => write!(f, "in constant #{name}: {error}"),
                Self::NotNumeral => write!(f, "expression is not a Church numeral"),
                Self::NotList => write!(f, "expression is not a list"),
                Self::NotString => write!(f, "expression is not a string"),
                Self::Custom(s) => f.write_str(s),
            }
        }
    }

    impl std::error::Error for Error {
        fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
            match self {
                Self::Io(e) => Some(e),
                Self::Parse { error, .. } => Some(error),
                _ => None,
            }
        }
    }

    impl From<io::Error> for Error {
        /// Converts an I/O error, mapping [`io::ErrorKind::UnexpectedEof`] to
        /// [`Error::UnexpectedEof`] and everything else to [`Error::Io`].
        ///
        /// ```
        /// use lambda::prelude::*;
        /// use std::io;
        ///
        /// let e = Error::from(io::Error::other("boom"));
        /// assert!(matches!(e, Error::Io(_)));
        /// ```
        fn from(e: io::Error) -> Self {
            if e.kind() == io::ErrorKind::UnexpectedEof {
                Self::UnexpectedEof
            } else {
                Self::Io(e)
            }
        }
    }
}

// ═════════════════════════════ ascii_io ═════════════════════════════

mod ascii_io {
    //! Reading and writing single ASCII characters.
    //!
    //! These are the only places where the engine touches real bytes. They
    //! share one idea: flush at the moments a person expects output to be
    //! visible, namely after every completed line and before blocking on
    //! input.
    //!
    //! - [`read_buffered`] hands out one character per call but reads a whole
    //!   line at a time, flushing output first.
    //! - [`write_ascii`] writes one byte and flushes on newline.

    use crate::error::Error;
    use std::collections::VecDeque;
    use std::io::{self, Read, Write};

    /// Reads one ASCII character, refilling `buffer` a line at a time.
    ///
    /// If `buffer` is empty, calls `on_refill` (so callers can flush pending
    /// output before the read may block) and then reads bytes from `reader`
    /// up to and including the next `\n`, or to end of input. One byte is then
    /// removed from the front of `buffer` per call; the rest of the line stays
    /// for later calls. The newline is returned like any other character, and a
    /// final line without a newline works too.
    ///
    /// Reading stops exactly at the end of the line, never beyond it.
    ///
    /// # Errors
    ///
    /// - [`Error::UnexpectedEof`] if no byte is available and `reader` is at
    ///   its end.
    /// - [`Error::NotAscii`] if the next byte is not ASCII (a multi-byte UTF-8
    ///   character is rejected at its first byte).
    /// - Any I/O error from `reader`, or the error from `on_refill`.
    pub(crate) fn read_buffered(
        buffer: &mut VecDeque<u8>,
        reader: &mut impl Read,
        on_refill: impl FnOnce() -> Result<(), Error>,
    ) -> Result<char, Error> {
        if buffer.is_empty() {
            on_refill()?;
            // One-byte reads are cheap when `reader` is itself buffered (the
            // `io` builtins always wrap their reader in a `BufReader`).
            let mut byte = [0u8; 1];
            loop {
                match reader.read_exact(&mut byte) {
                    Ok(()) => {
                        buffer.push_back(byte[0]);
                        if byte[0] == b'\n' {
                            break; // end of the line: stop *exactly* here
                        }
                    }
                    // End of input: keep whatever we collected (maybe nothing).
                    Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => break,
                    Err(e) => return Err(e.into()),
                }
            }
        }
        match buffer.pop_front() {
            None => Err(Error::UnexpectedEof),
            Some(b) if b.is_ascii() => Ok(b as char),
            Some(b) => Err(Error::NotAscii(u32::from(b))),
        }
    }

    /// Writes `c` as a single byte, flushing if it is a newline.
    ///
    /// # Errors
    ///
    /// [`Error::NotAscii`] if `c` is not ASCII (checked first, so nothing is
    /// truncated by the `as u8` cast), or an I/O error from the writer.
    pub(crate) fn write_ascii(writer: &mut impl Write, c: char) -> Result<(), Error> {
        if !c.is_ascii() {
            return Err(Error::NotAscii(c as u32));
        }
        writer.write_all(&[c as u8])?;
        if c == '\n' {
            writer.flush()?;
        }
        Ok(())
    }
}

// ═════════════════════════════ protocol ═════════════════════════════

mod protocol {
    //! The vocabulary shared between the evaluator and the builtins.
    //!
    //! - [`Purity`]: may a thunk cache the result of a builtin?
    //! - [`Strategy`]: how deep does a reduction go?
    //! - [`Step`]: what a builtin asks the driver to do next.
    //! - [`Cont`], [`BuiltinFn`], [`cont`]: the closure types involved.
    //! - [`DEFAULT_STEP_LIMIT`]: the default evaluation budget.

    use crate::error::Error;
    use crate::term::Term;
    use crate::tokens::Expr;
    use std::rc::Rc;

    /// The default maximum number of reduction steps in one evaluation run.
    ///
    /// Change it per term with [`Term::with_step_limit`]. Nested evaluations in
    /// one run share a single budget.
    ///
    /// ```
    /// use lambda::prelude::*;
    ///
    /// assert_eq!(DEFAULT_STEP_LIMIT, 10_000_000);
    /// ```
    pub const DEFAULT_STEP_LIMIT: usize = 10_000_000;

    /// Whether running a builtin can have observable effects.
    ///
    /// This decides whether a thunk that ran the builtin may cache its result.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum Purity {
        /// Repeated calls with the same argument are interchangeable, so the
        /// result may be cached.
        ///
        /// This is a promise by the builtin's author; breaking it makes cached
        /// results wrong.
        Pure,

        /// The call does I/O or otherwise changes observable state. A thunk
        /// that ran it is never cached: every use runs it again.
        Effectful,
    }

    /// How far a reduction goes.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum Strategy {
        /// Full normal-order reduction: also reduces under lambdas and inside
        /// arguments, until no redex is left.
        Normal,

        /// Weak head normal form: only the function spine is reduced, never
        /// arguments and never lambda bodies.
        Whnf,

        /// Weak normal form: does not enter lambda bodies, but does reduce the
        /// arguments of applications that are otherwise stuck.
        WeakNormal,
    }

    /// What a builtin (or a continuation) asks the driver to do next.
    ///
    /// Builtins never call the evaluator themselves; they *return* a `Step`
    /// and the driver carries it out on its own stack. That keeps nesting off
    /// the Rust call stack and keeps one shared step budget.
    pub enum Step {
        /// Replace the builtin application with this value.
        Return(Expr),

        /// Evaluate the expression with the strategy, then call the
        /// continuation with the result. The continuation returns another
        /// `Step`.
        ///
        /// This is only a *request*: nothing is evaluated until the driver
        /// turns it into a frame.
        Eval(Strategy, Expr, Cont),
    }

    /// A continuation: runs after a requested evaluation finished.
    ///
    /// Receives the term and the evaluated expression and returns the next
    /// [`Step`].
    pub type Cont = Rc<dyn Fn(&mut Term, Expr) -> Result<Step, Error>>;

    /// A builtin: receives the term and its *unevaluated* argument.
    ///
    /// It must request further evaluation by returning [`Step::Eval`] rather
    /// than calling `normalize` and friends.
    pub type BuiltinFn = Rc<dyn Fn(&mut Term, Expr) -> Result<Step, Error>>;

    /// Wraps a closure as a [`Cont`].
    ///
    /// ```
    /// use lambda::prelude::*;
    ///
    /// let k = cont(|_term, value| Ok(Step::Return(value)));
    /// # let _ = k;
    /// ```
    pub fn cont(f: impl Fn(&mut Term, Expr) -> Result<Step, Error> + 'static) -> Cont {
        Rc::new(f)
    }
}

// ═════════════════════════════ term ═════════════════════════════

mod term {
    //! The [`Term`] type: an expression with its definitions and state.
    //!
    //! This module holds the struct, its constructors and builder methods, and
    //! plain accessors. The rest of `impl Term` lives in other modules, one
    //! per concern:
    //!
    //! - `subst`: capture-avoiding substitution
    //! - `api`: `evaluate`, `normalize`, `as_numeral`, ...
    //! - `driver`: the frame-stack evaluator
    //! - `stdlib`: core builtins, I/O, and constant libraries

    use crate::display::{expand, show};
    use crate::error::Error;
    use crate::protocol::{BuiltinFn, DEFAULT_STEP_LIMIT, Purity, Step};
    use crate::syntax::{ParseError, parse};
    use crate::tokens::{Expr, ThunkState, Tok};
    use std::{
        collections::HashMap,
        fmt::{self, Display, Formatter},
        rc::Rc,
    };

    /// A named constant: parsed already, or parsed on first use.
    #[derive(Clone)]
    pub(crate) enum Constant {
        /// Source text, parsed when the constant is first resolved.
        Source(Rc<str>),
        /// The parsed expression.
        Parsed(Expr),
    }

    /// An expression together with its constants, builtins, thunk store and
    /// settings: the unit that gets evaluated.
    ///
    /// Constants (`#name`) and builtins (`@name`) are resolved by name.
    /// Constants may be given as source text and are then parsed lazily.
    ///
    /// The thunk store is append-only: thunk tokens refer to entries by
    /// index, and entries live as long as the term.
    ///
    /// # Cloning
    ///
    /// `Term` is `Clone`, and clones share whatever their builtins captured.
    /// In particular, terms cloned after [`io`](Term::io) share the same
    /// input and output streams.
    ///
    /// # Examples
    ///
    /// ```
    /// use lambda::prelude::*;
    ///
    /// let mut term = Term::parse("(λx. x) y")?;
    /// term.evaluate(100)?;
    /// assert_eq!(term.to_string(), "y");
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[derive(Clone)]
    pub struct Term {
        /// The current expression; evaluation methods reduce it in place.
        pub(crate) expr: Expr,

        /// Named constants.
        pub(crate) constants: HashMap<String, Constant>,

        /// Named builtins with their purity.
        pub(crate) builtins: HashMap<String, (Purity, BuiltinFn)>,

        /// Step limit used by methods that take their budget from the term.
        pub(crate) step_limit: usize,

        /// The thunk store. `Tok::Thunk(i)` refers to `store[i]`. Never
        /// shrinks, so indices stay valid.
        pub(crate) store: Vec<ThunkState>,

        /// Incremented every time an effectful builtin is about to run.
        ///
        /// A thunk compares the value before and after it was forced: if it
        /// changed, an effect happened and the result must not be cached.
        pub(crate) effect_count: u64,
    }

    impl fmt::Debug for Term {
        /// Prints the expression (thunks expanded), the names of the
        /// registered constants and builtins, the step limit, and the number
        /// of thunks. Definitions and closures are not printed.
        fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
            f.debug_struct("Term")
                .field("expr", &self.show(&self.expr))
                .field("constants", &self.constants.keys().collect::<Vec<_>>())
                .field("builtins", &self.builtins.keys().collect::<Vec<_>>())
                .field("step_limit", &self.step_limit)
                .field("thunks", &self.store.len())
                .finish()
        }
    }

    impl Display for Term {
        /// Prints the current expression with thunks expanded.
        fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
            f.write_str(&self.show(&self.expr))
        }
    }

    impl Term {
        /// Creates a term for `expr` with the core builtins installed.
        ///
        /// The new term has no constants, [`DEFAULT_STEP_LIMIT`], an empty
        /// thunk store, and the builtins from
        /// [`with_core_builtins`](Term::with_core_builtins) (`@Force` and
        /// `@Let`). Use [`with_stdlib`](Term::with_stdlib) and
        /// [`io`](Term::io) for more.
        ///
        /// ```
        /// use lambda::prelude::*;
        /// use std::rc::Rc;
        ///
        /// let term = Term::new(vec![Tok::Var(Rc::from("x"))]);
        /// assert_eq!(term.to_string(), "x");
        /// ```
        pub fn new(expr: Expr) -> Self {
            Self {
                expr,
                constants: HashMap::new(),
                builtins: HashMap::new(),
                step_limit: DEFAULT_STEP_LIMIT,
                store: Vec::new(),
                effect_count: 0,
            }
            .with_core_builtins()
        }

        /// Parses `source` and wraps the result with [`Term::new`].
        ///
        /// # Errors
        ///
        /// Returns a [`ParseError`] if `source` is not valid syntax.
        pub fn parse(source: &str) -> Result<Self, ParseError> {
            Ok(Self::new(parse(source)?))
        }

        /// Sets the step limit for methods that use the term's budget
        /// (`normalize`, `whnf`, `weak_normalize`, and the readers).
        ///
        /// A limit of zero allows no reduction steps at all.
        ///
        /// ```
        /// use lambda::prelude::*;
        ///
        /// let term = Term::new(var("x")).with_step_limit(1_000);
        /// # let _ = term;
        /// ```
        pub fn with_step_limit(mut self, limit: usize) -> Self {
            self.step_limit = limit;
            self
        }

        /// Defines (or replaces) the constant `#name` as an expression.
        ///
        /// ```
        /// use lambda::prelude::*;
        ///
        /// let term = Term::new(var("x")).constant("Id", lam("x", var("x")));
        /// # let _ = term;
        /// ```
        pub fn constant(mut self, name: impl Into<String>, expr: Expr) -> Self {
            self.define(name, expr);
            self
        }

        /// Defines (or replaces) the constant `#name` from source text.
        ///
        /// The text is parsed on first use, so a syntax error shows up as
        /// [`Error::Parse`] then, not here.
        ///
        /// ```
        /// use lambda::prelude::*;
        ///
        /// let term = Term::new(var("x")).constant_source("Id", r"\x. x");
        /// # let _ = term;
        /// ```
        pub fn constant_source(
            mut self,
            name: impl Into<String>,
            source: impl Into<Rc<str>>,
        ) -> Self {
            self.define_source(name, source);
            self
        }

        /// Registers (or replaces) the builtin `@name`.
        ///
        /// `purity` tells thunks whether results involving this builtin may be
        /// cached. `func` receives the term and the *unevaluated* argument and
        /// returns a [`Step`]. It must be `'static`, so it owns whatever it
        /// captures.
        ///
        /// ```
        /// use lambda::prelude::*;
        ///
        /// let term = Term::new(var("x"))
        ///     .builtin("Identity", Purity::Pure, |_, arg| Ok(Step::Return(arg)));
        /// # let _ = term;
        /// ```
        pub fn builtin(
            mut self,
            name: impl Into<String>,
            purity: Purity,
            func: impl Fn(&mut Term, Expr) -> Result<Step, Error> + 'static,
        ) -> Self {
            self.define_builtin(name, purity, func);
            self
        }

        /// In-place version of [`Term::constant`].
        pub fn define(&mut self, name: impl Into<String>, expr: Expr) {
            self.constants.insert(name.into(), Constant::Parsed(expr));
        }

        /// In-place version of [`Term::constant_source`].
        pub fn define_source(&mut self, name: impl Into<String>, source: impl Into<Rc<str>>) {
            self.constants
                .insert(name.into(), Constant::Source(source.into()));
        }

        /// In-place version of [`Term::builtin`].
        pub fn define_builtin(
            &mut self,
            name: impl Into<String>,
            purity: Purity,
            func: impl Fn(&mut Term, Expr) -> Result<Step, Error> + 'static,
        ) {
            self.builtins.insert(name.into(), (purity, Rc::new(func)));
        }

        /// Looks up a constant, parsing and caching it on first use.
        ///
        /// Returns `Ok(None)` if there is no constant of that name.
        ///
        /// # Errors
        ///
        /// [`Error::Parse`] if a source-defined constant does not parse.
        pub fn get_constant(&mut self, name: &str) -> Result<Option<Expr>, Error> {
            // Clone what we need out of the map first, so the borrow of
            // `self.constants` ends before we insert below.
            let source = match self.constants.get(name) {
                None => return Ok(None),
                Some(Constant::Parsed(expr)) => return Ok(Some(expr.clone())),
                Some(Constant::Source(source)) => Rc::clone(source),
            };
            let expr = parse(&source).map_err(|error| Error::Parse {
                name: name.to_owned(),
                error,
            })?;
            self.constants
                .insert(name.to_owned(), Constant::Parsed(expr.clone()));
            Ok(Some(expr))
        }

        /// The term's current expression.
        pub fn expr(&self) -> &Expr {
            &self.expr
        }

        /// Mutable access to the current expression. Changes are not
        /// evaluated.
        pub fn expr_mut(&mut self) -> &mut Expr {
            &mut self.expr
        }

        /// Consumes the term and returns its expression, dropping the
        /// constants, builtins, settings and thunk store.
        pub fn into_expr(self) -> Expr {
            self.expr
        }

        /// Formats `t` with this term's thunks expanded.
        ///
        /// Unlike the free function [`show`](crate::show), this sees through
        /// thunks. It does not evaluate anything.
        pub fn show(&self, t: &[Tok]) -> String {
            show(&expand(&self.store, t))
        }

        /// Appends `e` to the thunk store as [`ThunkState::Unevaluated`] and
        /// returns its index, ready to be used in a [`Tok::Thunk`].
        pub(crate) fn new_thunk(&mut self, e: Expr) -> usize {
            self.store.push(ThunkState::Unevaluated(e));
            self.store.len() - 1
        }
    }
}

// ═════════════════════════════ subst ═════════════════════════════

mod subst {
    //! Capture-avoiding substitution (`impl Term`).
    //!
    //! There is no separate "alpha-renaming" function: renaming a binder is
    //! substitution of a fresh variable for the old one.
    //!
    //! # The problem
    //!
    //! Substituting `y` for `x` in `λy. x` must not yield `λy. y`, because the
    //! new `y` would be captured by the lambda. The fix is to rename the
    //! binder first (`λy_0. x`) and then substitute (`λy_0. y`).
    //!
    //! # Thunks make it harder
    //!
    //! Thunk contents are not closed (see the `names` module), so both the
    //! capture check and the rewrite have to go through thunks. But thunks are
    //! shared and may carry cached results, so they are **never edited in
    //! place**. Instead a thunk whose contents change is *copied* to a new
    //! index; all references to the old index within the rewritten expression
    //! are remapped to the new one (`map: old -> new`), which preserves
    //! sharing between aliases. Thunks that are unaffected keep their index
    //! (and cached value).

    use crate::build::var;
    use crate::names::{flat, free_names_in, fresh_name, names_of_in};
    use crate::spans::scope_end;
    use crate::term::Term;
    use crate::tokens::{Expr, Tok, contents, name, thunk_id};
    use std::collections::{HashMap, HashSet};

    impl Term {
        /// Substitutes `replacement` for every free occurrence of `name` in the
        /// term's current expression, avoiding variable capture.
        ///
        /// May append new thunks to the store; existing thunks are untouched.
        ///
        /// ```
        /// use lambda::prelude::*;
        ///
        /// let mut term = Term::parse(r"\x. y")?;
        /// term.substitute("y", &var("x"));
        /// // The binder is renamed so the new `x` stays free.
        /// assert_eq!(term.to_string(), "λx_0. x");
        /// # Ok::<(), ParseError>(())
        /// ```
        pub fn substitute(&mut self, name: &str, replacement: &[Tok]) {
            // `substitute_tokens` needs `&mut self` (it may create thunks), so
            // the expression is moved out first instead of borrowed.
            let current = std::mem::take(&mut self.expr);
            self.expr = self.substitute_tokens(&current, name, replacement);
        }

        /// Returns `t` with `rep` substituted for the free variable `n`,
        /// avoiding capture. The term's own expression is not touched.
        ///
        /// If `n` is not free in `t` (looking through thunks), `t` is returned
        /// unchanged and no thunk is created.
        ///
        /// Steps:
        ///
        /// 1. Collect `rep`'s free variables (the ones that could be captured)
        ///    and every name in use (`taken`) so fresh names cannot collide.
        /// 2. [`fix_capture`](Self::fix_capture) renames dangerous binders in
        ///    `t`, and in every reachable thunk's contents.
        /// 3. Walk the reachable thunks **children first**. For each, rewrite
        ///    its contents with [`flat`]; if anything changed, store the result
        ///    as a *new* thunk and record `old index -> new index` in `map`.
        ///    Children come first, so by the time a parent is rewritten `map`
        ///    already knows its children's replacements. That is what makes a
        ///    change *bubble upward*: a thunk that merely contains a changed
        ///    thunk is itself changed.
        /// 4. Rewrite `t` itself with the finished `map`.
        pub fn substitute_tokens(&mut self, t: &[Tok], n: &str, rep: &[Tok]) -> Expr {
            if !free_names_in(&self.store, t).contains(n) {
                return t.to_vec();
            }
            let rep_free = free_names_in(&self.store, rep);
            let mut taken = names_of_in(&self.store, t);
            taken.extend(names_of_in(&self.store, rep));
            taken.insert(n.to_owned());

            let t = self.fix_capture(t, n, &rep_free, &mut taken);

            // Discover reachable thunks in children-first order, with the same
            // `(index, done)` trick as `reach_order`, fixing capture inside each
            // thunk's contents as we go. `fixed` holds the capture-fixed
            // contents; `order` is the children-first order.
            let mut fixed: HashMap<usize, Expr> = HashMap::new();
            let mut seen = HashSet::new();
            let mut order = Vec::new();
            let mut stack: Vec<(usize, bool)> =
                t.iter().filter_map(thunk_id).map(|i| (i, false)).collect();
            while let Some((i, done)) = stack.pop() {
                if done {
                    order.push(i);
                    continue;
                }
                if !seen.insert(i) {
                    continue;
                }
                let Some(c) = contents(&self.store, i).cloned() else {
                    continue;
                };
                let c = self.fix_capture(&c, n, &rep_free, &mut taken);
                // `(i, true)` goes under the children so it pops after them.
                stack.push((i, true));
                stack.extend(c.iter().filter_map(thunk_id).map(|j| (j, false)));
                fixed.insert(i, c);
            }

            // `map[old] = new` for every thunk whose contents changed.
            let mut map: HashMap<usize, usize> = HashMap::new();
            for i in order {
                let c = fixed.remove(&i).expect("every ordered thunk was fixed");
                let (new, changed) = flat(&c, n, rep, &map);
                if changed {
                    let id = self.new_thunk(new);
                    map.insert(i, id);
                }
            }
            flat(&t, n, rep, &map).0
        }

        /// Renames binders in `t` that would capture a free variable of the
        /// replacement.
        ///
        /// A lambda `λp.` needs renaming exactly when both hold:
        ///
        /// - `p` is one of the replacement's free variables (`rep_free`), and
        /// - `n` still occurs free in the lambda's body (otherwise nothing is
        ///   inserted there, so nothing can be captured).
        ///
        /// A binder named `n` itself is skipped: it *shadows* `n`, so nothing is
        /// substituted below it.
        ///
        /// Renaming `p` to a fresh name is itself a call to
        /// [`substitute_tokens`](Self::substitute_tokens), replacing `p` by
        /// the new variable in the body. That inner call cannot recurse
        /// further: its replacement's only free variable is the fresh name,
        /// which no binder in the expression uses.
        ///
        /// # Index handling
        ///
        /// Every rename rebuilds the vector, which invalidates the indices of
        /// the scan in progress. So after each rename the scan restarts from
        /// the beginning (`'again`). It terminates because a renamed binder gets
        /// a name outside `rep_free` and can never qualify again.
        ///
        /// `taken` is the set of names that must not be reused; every fresh
        /// name is added to it.
        fn fix_capture(
            &mut self,
            t: &[Tok],
            n: &str,
            rep_free: &HashSet<String>,
            taken: &mut HashSet<String>,
        ) -> Expr {
            let mut t = t.to_vec();
            if rep_free.is_empty() {
                return t; // nothing can be captured
            }
            'again: loop {
                // `k` is the index of the token under inspection.
                for k in 0..t.len() {
                    let Tok::Lam(p) = &t[k] else { continue };
                    if &**p == n || !rep_free.contains(&**p) {
                        continue;
                    }
                    let p = p.clone();
                    // The body is `t[k + 1..end]`; `end` is exclusive.
                    let end = scope_end(&t, k);
                    let body = t[k + 1..end].to_vec();
                    if !free_names_in(&self.store, &body).contains(n) {
                        continue;
                    }
                    let fresh = fresh_name(&p, taken);
                    taken.insert(fresh.clone());
                    // Rename inside the body only: `p` -> `fresh`.
                    let renamed = self.substitute_tokens(&body, &p, &var(&fresh));
                    // Rebuild the vector from three pieces:
                    //   t[..k]   everything before the lambda
                    //   Lam(fresh) + renamed body
                    //   t[end..] everything after the old body
                    let mut next = t[..k].to_vec();
                    next.push(Tok::Lam(name(&fresh)));
                    next.extend(renamed);
                    next.extend_from_slice(&t[end..]);
                    t = next;
                    // `k` and `end` refer to the old vector: start over.
                    continue 'again;
                }
                return t;
            }
        }
    }
}

// ═════════════════════════════ api ═════════════════════════════

mod api {
    //! The evaluation API of [`Term`] (`impl Term`).
    //!
    //! Three families of methods, all thin wrappers around the driver:
    //!
    //! - **On the term's own expression:** [`evaluate`](Term::evaluate),
    //!   [`evaluate_to_whnf`](Term::evaluate_to_whnf),
    //!   [`evaluate_to_weak_normal_form`](Term::evaluate_to_weak_normal_form),
    //!   with an explicit step budget.
    //! - **On a supplied expression:** [`normalize`](Term::normalize),
    //!   [`whnf`](Term::whnf), [`weak_normalize`](Term::weak_normalize),
    //!   using the term's configured step limit.
    //! - **Reading results back:** `as_numeral` / `as_list` / `as_string`
    //!   (replace the term's expression with its normal form) and
    //!   `numeral_of` / `list_of` / `string_of` (leave it alone).

    use crate::error::Error;
    use crate::protocol::Strategy;
    use crate::readback::{as_church_numeral, as_list, as_string};
    use crate::term::Term;
    use crate::tokens::{Expr, Tok};

    impl Term {
        /// Reduces the current expression to normal form (under lambdas and
        /// in arguments too) and returns the number of steps used.
        ///
        /// On success the expression is replaced by the result. On error it is
        /// left unchanged.
        ///
        /// # Errors
        ///
        /// [`Error::StepLimit`] if more than `max_steps` steps are needed, plus
        /// any error from constants or builtins.
        ///
        /// ```
        /// use lambda::prelude::*;
        ///
        /// let mut term = Term::parse(r"(\x. x) y")?;
        /// let steps = term.evaluate(100)?;
        /// assert_eq!((steps, term.to_string()), (1, "y".to_string()));
        /// # Ok::<(), Box<dyn std::error::Error>>(())
        /// ```
        pub fn evaluate(&mut self, max_steps: usize) -> Result<usize, Error> {
            self.evaluate_with(Strategy::Normal, max_steps)
        }

        /// Like [`evaluate`](Term::evaluate), but only to weak head normal
        /// form: the function spine is reduced, arguments and lambda bodies
        /// are not.
        pub fn evaluate_to_whnf(&mut self, max_steps: usize) -> Result<usize, Error> {
            self.evaluate_with(Strategy::Whnf, max_steps)
        }

        /// Like [`evaluate`](Term::evaluate), but to weak normal form: lambda
        /// bodies are left alone, stuck arguments are reduced.
        pub fn evaluate_to_weak_normal_form(&mut self, max_steps: usize) -> Result<usize, Error> {
            self.evaluate_with(Strategy::WeakNormal, max_steps)
        }

        /// Runs the current expression under `strat` with budget `max_steps`.
        ///
        /// Works on a clone and stores the result only on success, so a failed
        /// run leaves `self.expr` as it was.
        fn evaluate_with(&mut self, strat: Strategy, max_steps: usize) -> Result<usize, Error> {
            let (value, used) = self.run(self.expr.clone(), strat, max_steps)?;
            self.expr = value;
            Ok(used)
        }

        /// Reduces `expr` to normal form using this term's constants,
        /// builtins and step limit. `expr` is replaced only on success.
        /// Returns the number of steps used.
        pub fn normalize(&mut self, expr: &mut Expr) -> Result<usize, Error> {
            let limit = self.step_limit;
            let (value, used) = self.run(expr.clone(), Strategy::Normal, limit)?;
            *expr = value;
            Ok(used)
        }

        /// Reduces `expr` to weak head normal form. See
        /// [`normalize`](Term::normalize) for the details.
        pub fn whnf(&mut self, expr: &mut Expr) -> Result<usize, Error> {
            let limit = self.step_limit;
            let (value, used) = self.run(expr.clone(), Strategy::Whnf, limit)?;
            *expr = value;
            Ok(used)
        }

        /// Reduces `expr` to weak normal form. See
        /// [`normalize`](Term::normalize) for the details.
        pub fn weak_normalize(&mut self, expr: &mut Expr) -> Result<usize, Error> {
            let limit = self.step_limit;
            let (value, used) = self.run(expr.clone(), Strategy::WeakNormal, limit)?;
            *expr = value;
            Ok(used)
        }

        /// Normalizes the current expression and reads it as a Church numeral.
        ///
        /// The normalized expression replaces the current one even if decoding
        /// then fails.
        ///
        /// # Errors
        ///
        /// [`Error::NotNumeral`] if the result has another shape, plus any
        /// evaluation error.
        pub fn as_numeral(&mut self) -> Result<u32, Error> {
            self.read_current(as_church_numeral, Error::NotNumeral)
        }

        /// Normalizes the current expression and reads it as a Church list.
        ///
        /// # Errors
        ///
        /// [`Error::NotList`] if the result is not a list, plus any evaluation
        /// error.
        pub fn as_list(&mut self) -> Result<Vec<Expr>, Error> {
            self.read_current(as_list, Error::NotList)
        }

        /// Normalizes the current expression and reads it as an ASCII string.
        ///
        /// # Errors
        ///
        /// [`Error::NotString`] if the result is not a list of ASCII numerals,
        /// plus any evaluation error.
        pub fn as_string(&mut self) -> Result<String, Error> {
            self.read_current(as_string, Error::NotString)
        }

        /// Normalizes a copy of `expr` and reads it as a Church numeral,
        /// leaving the term's own expression untouched.
        pub fn numeral_of(&mut self, expr: &[Tok]) -> Result<u32, Error> {
            self.read(expr.to_vec(), as_church_numeral, Error::NotNumeral)
        }

        /// Normalizes a copy of `expr` and reads it as a Church list, leaving
        /// the term's own expression untouched.
        pub fn list_of(&mut self, expr: &[Tok]) -> Result<Vec<Expr>, Error> {
            self.read(expr.to_vec(), as_list, Error::NotList)
        }

        /// Normalizes a copy of `expr` and reads it as an ASCII string,
        /// leaving the term's own expression untouched.
        pub fn string_of(&mut self, expr: &[Tok]) -> Result<String, Error> {
            self.read(expr.to_vec(), as_string, Error::NotString)
        }

        /// Normalizes an owned expression and decodes it with `shape`,
        /// returning `err` if the decoder says `None`. The term's expression
        /// is not involved.
        fn read<T>(
            &mut self,
            mut expr: Expr,
            shape: impl FnOnce(&[Tok]) -> Option<T>,
            err: Error,
        ) -> Result<T, Error> {
            self.normalize(&mut expr)?;
            shape(&expr).ok_or(err)
        }

        /// Normalizes the current expression, stores the result back, then
        /// decodes it with `shape`.
        fn read_current<T>(
            &mut self,
            shape: impl FnOnce(&[Tok]) -> Option<T>,
            err: Error,
        ) -> Result<T, Error> {
            let mut expr = self.expr.clone();
            self.normalize(&mut expr)?;
            self.expr = expr;
            shape(&self.expr).ok_or(err)
        }
    }
}

// ═════════════════════════════ driver ═════════════════════════════

mod driver {
    //! The evaluator proper (`impl Term`): a frame-stack machine.
    //!
    //! # Overview
    //!
    //! Evaluation is a loop in [`Term::drive`]. Each iteration looks at the
    //! **top frame**, asks [`Term::find_action`] for the next redex in that
    //! frame's tokens, and either
    //!
    //! - applies it with [`Term::apply`], producing an [`Outcome`], or
    //! - if no redex is left, **finishes** the frame and hands its result to
    //!   its parent.
    //!
    //! # Frames
    //!
    //! A [`Frame`] is one evaluation in progress: the hand-built analogue of a
    //! stack frame. It owns the tokens it is reducing, says how to reduce them
    //! (`strat`), and records **where its result goes**: a [`Splice`], i.e. a
    //! range in the *parent's* token vector. Only the top frame ever runs; the
    //! frames below it are frozen, so their token vectors do not change while
    //! a child evaluates, and the saved splice range stays valid. That is the
    //! whole reason the index bookkeeping is sound.
    //!
    //! What happens when a frame finishes depends on which of two optional
    //! fields is set (at most one ever is):
    //!
    //! - `thunk: Some(p)`: the frame is forcing a thunk; store the result
    //!   (cached if no effect happened, else restore the original).
    //! - `cont: Some(k)`: a builtin asked for this evaluation; call `k` with the
    //!   result to learn what to do next.
    //! - neither: hand the result back unchanged (the root frame, which has no
    //!   parent, returns it from `drive`).
    //!
    //! # Outcomes
    //!
    //! `apply` never edits tokens. It returns an [`Outcome`] and the loop does
    //! the editing: `Return(value)` splices a value over the redex,
    //! `Eval(..)` pushes a frame for a builtin's request, `Force(..)` pushes a
    //! frame for a thunk.
    //!
    //! # Budget and failure
    //!
    //! One counter `used` lives outside the frames, so every nested evaluation
    //! shares one step budget. On an error, `run` walks the frames and puts
    //! every thunk that was mid-evaluation back into its `Unevaluated` state,
    //! so a failed run never leaves a thunk stuck in `Evaluating`.

    use crate::build::group;
    use crate::error::Error;
    use crate::protocol::{Cont, Purity, Step, Strategy};
    use crate::spans::{items, operand, peel};
    use crate::term::Term;
    use crate::tokens::{Expr, Name, ThunkState, Tok};

    /// What kind of redex [`Term::find_action`] found.
    enum Kind {
        /// `(λp. body) arg`: a lambda applied to an argument.
        Beta {
            /// Range of the *peeled* lambda; its body is `lam.0 + 1 .. lam.1`
            /// (skipping the `Lam` token itself).
            lam: (usize, usize),
            /// Range of the argument item (with its parentheses, if any).
            arg: (usize, usize),
        },

        /// `@name arg`: a registered builtin applied to an argument.
        Builtin {
            /// The builtin's name.
            name: Name,
            /// Range of the (unevaluated) argument item.
            arg: (usize, usize),
        },

        /// A reference to a defined constant, to be replaced by its value.
        Const(Name),

        /// A reference to a thunk, to be forced or replaced by its cached value.
        Thunk(usize),
    }

    /// A redex: where it is, how to replace it, and what kind it is.
    struct Action {
        /// The tokens the redex occupies, half-open: `toks[span.0..span.1]`.
        /// For an application this is the head plus *one* argument.
        span: (usize, usize),

        /// Whether a multi-token replacement must be parenthesized when it is
        /// put in place of the span. Needed when more arguments follow the
        /// span, or when the span is a bare token that will be replaced by a
        /// larger expression.
        wrap: bool,

        /// What to do.
        kind: Kind,
    }

    /// A range of the **parent** frame's tokens to overwrite with a child's
    /// result.
    #[derive(Clone, Copy)]
    struct Splice {
        /// First index to replace.
        start: usize,
        /// One past the last index to replace (half-open).
        end: usize,
        /// Parenthesize a multi-token replacement.
        wrap: bool,
    }

    /// Bookkeeping for a thunk that a frame is forcing.
    struct Pending {
        /// The thunk's index in the store.
        id: usize,
        /// The term's effect counter when forcing started. If it differs when
        /// the frame finishes, an effect happened and the thunk is not cached.
        effects_before: u64,
        /// The thunk's original expression, kept so it can be restored.
        original: Expr,
    }

    /// One evaluation in progress on the driver's stack.
    struct Frame {
        /// The tokens being reduced. Only this frame mutates them, and only
        /// while it is on top.
        toks: Expr,
        /// How far to reduce.
        strat: Strategy,
        /// For frames requested by a builtin: what to call with the result.
        cont: Option<Cont>,
        /// For frames forcing a thunk: what to update with the result.
        thunk: Option<Pending>,
        /// Where in the **parent's** tokens the result goes.
        splice: Splice,
    }

    /// What applying a redex asks the driver to do.
    enum Outcome {
        /// Splice this value over the redex.
        Return(Expr),
        /// Push a frame that evaluates the expression, then call the
        /// continuation with the result.
        Eval(Strategy, Expr, Cont),
        /// Push a frame that forces this thunk.
        Force(Pending),
    }

    impl From<Step> for Outcome {
        /// A [`Step`] returned by a builtin is the same request in public
        /// clothing; the two variants map one to one.
        fn from(step: Step) -> Self {
            match step {
                Step::Return(e) => Outcome::Return(e),
                Step::Eval(s, e, k) => Outcome::Eval(s, e, k),
            }
        }
    }

    /// Overwrites `toks[sp.start..sp.end]` with `result`.
    ///
    /// If `sp.wrap` is set and `result` has more than one token, it is
    /// parenthesized first, so it still behaves as a single operand in the
    /// surrounding token stream. `Vec::splice` removes the old range and
    /// inserts the new tokens in one step; indices after the range shift
    /// accordingly, which is why every other index into `toks` is considered
    /// stale after this call.
    fn splice_into(toks: &mut Expr, sp: Splice, result: Expr) {
        let result = if sp.wrap && result.len() > 1 {
            group(result)
        } else {
            result
        };
        toks.splice(sp.start..sp.end, result);
    }

    /// Carries out an [`Outcome`] on the frame stack.
    ///
    /// - `Return`: splices the value into the **top** frame, over `splice`.
    ///   The top frame is the one whose redex was just applied, and nothing
    ///   has changed its tokens since the range was computed, so the range is
    ///   still correct.
    /// - `Eval` / `Force`: pushes a new frame. `splice` goes *into the new
    ///   frame*: it names the range in the (now suspended) parent that the
    ///   child's result will replace once it finishes. The parent's redex
    ///   stays in place until then.
    ///
    /// # Panics
    ///
    /// If `Return` is delivered with an empty stack. The driver never does
    /// this: a frame exists whenever a redex is applied or a non-root frame is
    /// finished.
    fn deliver(stack: &mut Vec<Frame>, outcome: Outcome, splice: Splice) {
        match outcome {
            Outcome::Return(value) => {
                let top = stack.last_mut().expect("frame stack is never empty here");
                splice_into(&mut top.toks, splice, value);
            }
            Outcome::Eval(strat, toks, k) => stack.push(Frame {
                toks,
                strat,
                cont: Some(k),
                thunk: None,
                splice,
            }),
            Outcome::Force(p) => stack.push(Frame {
                // Cloned because `p` must stay in the frame for the finish
                // step (cache the result, or restore `p.original`).
                toks: p.original.clone(),
                // A thunk is a lazily computed *value*: reduce it to a usable
                // form but do not dig under lambdas.
                strat: Strategy::WeakNormal,
                cont: None,
                thunk: Some(p),
                splice,
            }),
        }
    }

    impl Term {
        /// Reduces `toks` under `strat` with a budget of `limit` steps.
        ///
        /// Returns the result and the number of steps used. On failure every
        /// thunk that was being forced is restored to `Unevaluated`, because
        /// the frames that knew about them are discarded.
        pub(crate) fn run(
            &mut self,
            toks: Expr,
            strat: Strategy,
            limit: usize,
        ) -> Result<(Expr, usize), Error> {
            // The root frame has no parent, so its splice is never used; the
            // `0..0` range is a placeholder.
            let mut stack = vec![Frame {
                toks,
                strat,
                cont: None,
                thunk: None,
                splice: Splice {
                    start: 0,
                    end: 0,
                    wrap: false,
                },
            }];
            let mut used = 0usize;
            match self.drive(&mut stack, limit, &mut used) {
                Ok(value) => Ok((value, used)),
                Err(e) => {
                    // `drain(..)` takes the frames out *by value*, so
                    // `p.original` can be moved into the store without a clone.
                    // Order does not matter: each thunk is `Evaluating` in at
                    // most one frame.
                    for frame in stack.drain(..) {
                        if let Some(p) = frame.thunk {
                            self.store[p.id] = ThunkState::Unevaluated(p.original);
                        }
                    }
                    Err(e)
                }
            }
        }

        /// The main loop: runs until the root frame finishes or an error
        /// occurs. See the module docs for the big picture.
        ///
        /// # Errors
        ///
        /// [`Error::StepLimit`] when the budget is exhausted, and anything
        /// returned by `apply` or a continuation.
        ///
        /// # Panics
        ///
        /// Never in practice: the `expect`s encode "the stack is non-empty
        /// while the loop runs".
        fn drive(
            &mut self,
            stack: &mut Vec<Frame>,
            limit: usize,
            used: &mut usize,
        ) -> Result<Expr, Error> {
            loop {
                // Look for the next redex in the top frame. The borrow of
                // `stack` ends here: `find_action` returns owned data (spans
                // are plain indices into the top frame's tokens).
                let action = {
                    let top = stack.last().expect("frame stack is never empty here");
                    self.find_action(&top.toks, top.strat)
                };
                match action {
                    // ── No redex left: the top frame is finished. ──
                    None => {
                        let Frame {
                            toks,
                            cont,
                            thunk,
                            splice,
                            ..
                        } = stack.pop().expect("frame stack is never empty here");
                        // That was the root frame: its tokens are the answer.
                        if stack.is_empty() {
                            return Ok(toks);
                        }
                        let outcome = if let Some(p) = thunk {
                            // Cache only if no effectful builtin ran meanwhile.
                            self.store[p.id] = if self.effect_count == p.effects_before {
                                ThunkState::Evaluated(toks.clone())
                            } else {
                                ThunkState::Unevaluated(p.original)
                            };
                            Outcome::Return(toks)
                        } else if let Some(k) = cont {
                            // A builtin asked for this: let it decide what next.
                            k(self, toks)?.into()
                        } else {
                            Outcome::Return(toks)
                        };
                        // `splice` is where this frame's result goes in the
                        // parent, which is now the top of the stack.
                        deliver(stack, outcome, splice);
                    }

                    // ── A redex was found: apply it. ──
                    Some(action) => {
                        if *used >= limit {
                            return Err(Error::StepLimit(limit));
                        }
                        *used += 1;
                        // Compute the splice *before* `apply`, which borrows
                        // the tokens; it only copies plain numbers.
                        let splice = Splice {
                            start: action.span.0,
                            end: action.span.1,
                            wrap: action.wrap,
                        };
                        let outcome = {
                            let top = stack.last().expect("frame stack is never empty here");
                            self.apply(&top.toks, &action)?
                        };
                        // Nothing has modified the top frame's tokens since the
                        // span was computed, so the splice is still correct.
                        deliver(stack, outcome, splice);
                    }
                }
            }
        }

        /// Finds the next leftmost-outermost redex in `toks`, or `None`.
        ///
        /// Never modifies anything and never recurses. It keeps a `work` stack
        /// of token ranges still to examine, starting with the whole vector.
        ///
        /// For each range `(lo, hi)`:
        ///
        /// 1. Split it into application items; item 0 is the *head*, the rest
        ///    are arguments.
        /// 2. [`peel`] the head so `((λx. x))` is seen as the lambda.
        ///    `first` is that peeled range.
        /// 3. **One item** (no application): only things that fire on their
        ///    own matter. A defined `#const` or a thunk is a redex; a lambda is
        ///    entered only under [`Strategy::Normal`] (its body is
        ///    `first.0 + 1 .. first.1`, skipping the `Lam` token); a group is
        ///    entered (`first.0 + 1 .. first.1 - 1` skips both parentheses).
        /// 4. **An application:** if the head can fire now (lambda → beta,
        ///    builtin, const, thunk) that is the redex. The span covers the
        ///    head *and the first argument only*, parentheses included:
        ///    `(its[0].0, its[1].1)`. `wrap` is set when more arguments follow
        ///    (`its.len() > 2`), so a multi-token result cannot glue itself to
        ///    them.
        /// 5. **Stuck head:** push the arguments (in *reverse*) and then the
        ///    head's insides. The stack pops last-in first, so the head's
        ///    insides are searched first, then argument 1, then argument 2:
        ///    leftmost-outermost order. Under [`Strategy::Whnf`] the arguments
        ///    are never pushed.
        ///
        /// It returns the first redex it finds. Any change to `toks` would
        /// invalidate every range it holds, so the driver applies the action
        /// and calls this again from scratch.
        fn find_action(&self, toks: &[Tok], strat: Strategy) -> Option<Action> {
            // Ranges `(lo, hi)` that still have to be searched.
            let mut work = vec![(0usize, toks.len())];
            while let Some((lo, hi)) = work.pop() {
                if lo >= hi {
                    continue;
                }
                // Top-level items of this range; `its[0]` is the head.
                let its = items(toks, lo, hi);
                // The head with pointless parentheses stripped (indices only).
                let first = peel(toks, its[0]);

                if its.len() == 1 {
                    // A single item: not an application.
                    match &toks[first.0] {
                        Tok::Const(n) if self.constants.contains_key(&**n) => {
                            return Some(Action {
                                span: its[0],
                                wrap: true,
                                kind: Kind::Const(n.clone()),
                            });
                        }
                        Tok::Thunk(i) => {
                            return Some(Action {
                                span: its[0],
                                wrap: true,
                                kind: Kind::Thunk(*i),
                            });
                        }
                        Tok::Lam(_) => {
                            // Only full normalization reduces under lambdas.
                            if strat == Strategy::Normal {
                                // Skip the `Lam` token: search its body.
                                work.push((first.0 + 1, first.1));
                            }
                        }
                        // A group that survived `peel` has 2+ items inside.
                        // Search the inside: skip `Open` and `Close`.
                        Tok::Open => work.push((first.0 + 1, first.1 - 1)),
                        _ => {}
                    }
                    continue;
                }

                // An application: the redex (if any) covers the head and the
                // first argument.
                let span = (its[0].0, its[1].1);
                // More arguments after the redex? Then a multi-token result
                // must be parenthesized when spliced back.
                let rest = its.len() > 2;
                match &toks[first.0] {
                    Tok::Lam(_) => {
                        return Some(Action {
                            span,
                            wrap: rest,
                            kind: Kind::Beta {
                                lam: first,
                                arg: its[1],
                            },
                        });
                    }
                    Tok::Builtin(n) if self.builtins.contains_key(&**n) => {
                        return Some(Action {
                            span,
                            wrap: rest,
                            kind: Kind::Builtin {
                                name: n.clone(),
                                arg: its[1],
                            },
                        });
                    }
                    // A const or thunk in head position is resolved first: we
                    // must know what the head *is* before applying it. The
                    // span is the head item alone.
                    Tok::Const(n) if self.constants.contains_key(&**n) => {
                        return Some(Action {
                            span: its[0],
                            wrap: true,
                            kind: Kind::Const(n.clone()),
                        });
                    }
                    Tok::Thunk(i) => {
                        return Some(Action {
                            span: its[0],
                            wrap: true,
                            kind: Kind::Thunk(*i),
                        });
                    }
                    _ => {}
                }

                // Stuck head: look inside it, then at the arguments. The work
                // stack is last-in first-out, so push in the *opposite* order
                // to the order we want to search.
                if strat != Strategy::Whnf {
                    // Arguments, last one first, so argument 1 pops before
                    // argument 2.
                    for item in its[1..].iter().rev() {
                        work.push(*item);
                    }
                }
                if matches!(toks[first.0], Tok::Open) {
                    // Pushed last, so it pops first. Skip `Open` and `Close`.
                    work.push((first.0 + 1, first.1 - 1));
                }
            }
            None
        }

        /// Applies one redex found by [`find_action`](Self::find_action).
        ///
        /// Takes the tokens only to *read* them; the result is an [`Outcome`]
        /// that the driver turns into an edit. Ranges inside `action` are valid
        /// because `toks` has not changed since they were computed.
        ///
        /// - **Beta.** `operand(toks, arg)` copies the argument (without its
        ///   wrapping parentheses). If it is a single variable, builtin or thunk
        ///   token it is used as is, since copying it around is already cheap
        ///   and shared. Anything bigger is stored in a new thunk, and every use
        ///   of the parameter becomes the same `Thunk(i)`: call-by-need.
        ///   The lambda's body is `toks[lam.0 + 1 .. lam.1]`: skip the `Lam`
        ///   token itself, stop at the exclusive end. For `λx y. b` the body
        ///   still starts with `Lam(y)`, so currying needs no special case.
        ///   The driver then replaces `span` (head *and* argument) with the
        ///   substituted body.
        /// - **Builtin.** The `Rc` is cloned out of the map so the borrow of
        ///   `self.builtins` ends before the builtin gets `&mut self`. An
        ///   effectful builtin bumps `effect_count` *before* running, so every
        ///   thunk being forced sees the change. The builtin gets the argument
        ///   *unevaluated*.
        /// - **Const.** Resolved (parsed on first use); the value replaces the
        ///   `#name` token.
        /// - **Thunk.** A small state machine on the store entry:
        ///   `Evaluated` returns the cached value; `Evaluating` means the thunk
        ///   depends on itself ([`Error::CyclicThunk`]); an out-of-range index
        ///   is reported as a dangling thunk; `Unevaluated` is marked
        ///   `Evaluating` *first* (so self-reference is detectable) and a
        ///   forcing frame is requested.
        ///
        /// # Errors
        ///
        /// Errors from substitution of constants and builtins, cyclic or
        /// dangling thunks.
        ///
        /// # Panics
        ///
        /// Never in practice: the `expect`s and `unreachable!` encode
        /// invariants that `find_action` establishes (the head is a lambda; the
        /// builtin and constant exist).
        fn apply(&mut self, toks: &[Tok], action: &Action) -> Result<Outcome, Error> {
            match &action.kind {
                Kind::Beta { lam, arg } => {
                    let Tok::Lam(param) = &toks[lam.0] else {
                        unreachable!("beta redexes start at a lambda token");
                    };
                    let rep = operand(toks, *arg);
                    let shared = match rep.as_slice() {
                        [Tok::Var(_) | Tok::Builtin(_) | Tok::Thunk(_)] => rep,
                        _ => vec![Tok::Thunk(self.new_thunk(rep))],
                    };
                    // Body: skip the lambda token (`lam.0 + 1`), end at the
                    // exclusive end of the lambda's range (`lam.1`).
                    Ok(Outcome::Return(self.substitute_tokens(
                        &toks[lam.0 + 1..lam.1],
                        param,
                        &shared,
                    )))
                }
                Kind::Builtin { name, arg } => {
                    let (purity, func) = self
                        .builtins
                        .get(&**name)
                        .cloned()
                        .expect("find_action only reports registered builtins");
                    if purity == Purity::Effectful {
                        self.effect_count = self.effect_count.wrapping_add(1);
                    }
                    Ok(func(self, operand(toks, *arg))?.into())
                }
                Kind::Const(name) => {
                    let value = self
                        .get_constant(name)?
                        .expect("find_action only reports defined constants");
                    Ok(Outcome::Return(value))
                }
                Kind::Thunk(i) => match self.store.get(*i).cloned() {
                    Some(ThunkState::Evaluated(value)) => Ok(Outcome::Return(value)),
                    Some(ThunkState::Evaluating) => Err(Error::CyclicThunk),
                    None => Err(Error::Custom(format!("dangling thunk {i}"))),
                    Some(ThunkState::Unevaluated(original)) => {
                        // Mark first, force second: a thunk that reaches itself
                        // while being forced then sees `Evaluating`.
                        self.store[*i] = ThunkState::Evaluating;
                        Ok(Outcome::Force(Pending {
                            id: *i,
                            effects_before: self.effect_count,
                            original,
                        }))
                    }
                },
            }
        }
    }
}

// ═════════════════════════════ stdlib ═════════════════════════════

mod stdlib {
    //! Builtins and constant libraries, installed through builder-style
    //! methods on [`Term`] (`impl Term`).
    //!
    //! Every method here takes `self` and returns `Self`, so they chain:
    //!
    //! ```
    //! use lambda::prelude::*;
    //!
    //! let mut term = Term::parse("#ADD 2 3")?.with_stdlib();
    //! assert_eq!(term.as_numeral()?, 5);
    //! # Ok::<(), Box<dyn std::error::Error>>(())
    //! ```
    //!
    //! # Builtins
    //!
    //! | Builtin | Installed by | Behaviour |
    //! | --- | --- | --- |
    //! | `@Force x` | [`with_core_builtins`](Term::with_core_builtins) | evaluates `x` to weak normal form, returns `λu. u` |
    //! | `@Let x` | [`with_core_builtins`](Term::with_core_builtins) | evaluates `x` fully, returns `λk. k x'` |
    //! | `@Input u` | [`io`](Term::io) and friends | reads one ASCII character, returns its numeral |
    //! | `@Output n` | [`io`](Term::io) and friends | writes the character with code `n` |
    //!
    //! `Term::new` installs the core builtins automatically.
    //!
    //! # Constants
    //!
    //! All constants are defined from source text and parsed on first use.
    //! They refer to one another with `#name`, and the methods that need
    //! other libraries install them as well. Installing a library twice is
    //! harmless: definitions are simply replaced.
    //!
    //! | Method | Constants |
    //! | --- | --- |
    //! | [`with_combinators`](Term::with_combinators) | `I K KI S B C W Y OMEGA` |
    //! | [`with_booleans`](Term::with_booleans) | `TRUE FALSE NOT AND OR XOR NAND NOR XNOR IF IMPLIES` |
    //! | [`with_arithmetic`](Term::with_arithmetic) | `SUCC PRED ADD SUB MUL POW ISZERO LEQ GEQ LT GT EQ` |
    //! | [`with_pairs`](Term::with_pairs) | `PAIR FST SND SWAP` |
    //! | [`with_lists`](Term::with_lists) | `NIL CONS ISNIL FOLD MAP FILTER LENGTH SUM APPEND` |
    //!
    //! Booleans are Church booleans (`TRUE = λt f. t`, `FALSE = λt f. f`).
    //! `FALSE` is the same term as the numeral `0` up to renaming. `SUB` is
    //! truncated (never below zero). Lists use the same encoding as the
    //! [`list`](crate::list) constructor, so [`CONS`](Term::with_lists) and
    //! literals like `[1, 2, 3]` mix freely. `OMEGA` diverges when evaluated;
    //! it is handy for testing step limits.

    use crate::ascii_io::{read_buffered, write_ascii};
    use crate::build::{church_numeral, unit, wrap};
    use crate::error::Error;
    use crate::names::{fresh_name, names_of};
    use crate::protocol::{Purity, Step, Strategy, cont};
    use crate::readback::as_church_numeral;
    use crate::term::Term;
    use crate::tokens::{Tok, name};
    use std::{
        cell::RefCell,
        collections::VecDeque,
        io::{self, BufReader, Read, Write},
        rc::Rc,
    };

    /// Basic combinators.
    const COMBINATORS: &[(&str, &str)] = &[
        ("I", "λx. x"),
        ("K", "λx y. x"),
        ("KI", "λx y. y"),
        ("S", "λx y z. x z (y z)"),
        ("B", "λf g x. f (g x)"),
        ("C", "λf x y. f y x"),
        ("W", "λf x. f x x"),
        ("Y", "λf. (λx. f (x x)) (λx. f (x x))"),
        ("OMEGA", "(λx. x x) (λx. x x)"),
    ];

    /// Church booleans and logic.
    const BOOLEANS: &[(&str, &str)] = &[
        ("TRUE", "λt f. t"),
        ("FALSE", "λt f. f"),
        ("NOT", "λp. p #FALSE #TRUE"),
        ("AND", "λp q. p q p"),
        ("OR", "λp q. p p q"),
        ("XOR", "λp q. p (#NOT q) q"),
        ("NAND", "λp q. #NOT (#AND p q)"),
        ("NOR", "λp q. #NOT (#OR p q)"),
        ("XNOR", "λp q. p q (#NOT q)"),
        ("IF", "λp a b. p a b"),
        ("IMPLIES", "λp q. p q #TRUE"),
    ];

    /// Church-numeral arithmetic and comparisons.
    const ARITHMETIC: &[(&str, &str)] = &[
        ("SUCC", "λn f x. f (n f x)"),
        ("PRED", "λn f x. n (λg h. h (g f)) (λu. x) (λu. u)"),
        ("ADD", "λm n f x. m f (n f x)"),
        ("SUB", "λm n. n #PRED m"),
        ("MUL", "λm n f. m (n f)"),
        ("POW", "λb e. e b"),
        ("ISZERO", "λn. n (λx. #FALSE) #TRUE"),
        ("LEQ", "λm n. #ISZERO (#SUB m n)"),
        ("GEQ", "λm n. #LEQ n m"),
        ("LT", "λm n. #NOT (#LEQ n m)"),
        ("GT", "λm n. #NOT (#LEQ m n)"),
        ("EQ", "λm n. #AND (#LEQ m n) (#LEQ n m)"),
    ];

    /// Pairs.
    const PAIRS: &[(&str, &str)] = &[
        ("PAIR", "λa b f. f a b"),
        ("FST", "λp. p #TRUE"),
        ("SND", "λp. p #FALSE"),
        ("SWAP", "λp. p (λa b. #PAIR b a)"),
    ];

    /// Church lists (right folds, matching the `list` constructor).
    const LISTS: &[(&str, &str)] = &[
        ("NIL", "λc n. n"),
        ("CONS", "λh t c n. c h (t c n)"),
        ("ISNIL", "λl. l (λh t. #FALSE) #TRUE"),
        ("FOLD", "λf z l. l f z"),
        ("MAP", "λf l. l (λh. #CONS (f h)) #NIL"),
        ("FILTER", "λp l. l (λh t. p h (#CONS h t) t) #NIL"),
        ("LENGTH", "λl. l (λh n. #SUCC n) 0"),
        ("SUM", "λl. l #ADD 0"),
        ("APPEND", "λa b. a #CONS b"),
    ];

    impl Term {
        /// Defines every `(name, source)` pair as a lazily parsed constant.
        fn define_all(mut self, defs: &[(&str, &str)]) -> Self {
            for (n, src) in defs {
                self.define_source(*n, *src);
            }
            self
        }

        /// Installs the core builtins `@Force` and `@Let`.
        ///
        /// [`Term::new`] calls this, so it is only needed after removing or
        /// replacing them.
        ///
        /// - `@Force x` evaluates `x` to weak normal form and returns the unit
        ///   value `λu. u`. Use it to run an effect for its side effect only.
        /// - `@Let x` evaluates `x` to normal form and returns `λk. k x'`, where
        ///   `x'` is the result, so a caller can bind and reuse an
        ///   already-evaluated value.
        ///
        /// Both are [`Purity::Pure`].
        pub fn with_core_builtins(self) -> Self {
            self.builtin("Force", Purity::Pure, |_, arg| {
                Ok(Step::Eval(
                    Strategy::WeakNormal,
                    arg,
                    cont(|_, _| Ok(Step::Return(unit()))),
                ))
            })
            .builtin("Let", Purity::Pure, |_, arg| {
                Ok(Step::Eval(
                    Strategy::Normal,
                    arg,
                    cont(|_, value| {
                        // Pick a binder name that cannot capture anything in
                        // the value: `k`, or `k_0`, ...
                        let k = fresh_name("k", &names_of(&value));
                        let mut out = vec![Tok::Lam(name(&k)), Tok::Var(name(&k))];
                        out.extend(wrap(value));
                        Ok(Step::Return(out))
                    }),
                ))
            })
        }

        /// Installs `@Input` and `@Output` on the given streams.
        ///
        /// Both streams are moved into the builtins. Use
        /// [`io_shared`](Term::io_shared) to keep a handle on the writer.
        /// The streams must be `'static` because the builtin closures own them.
        ///
        /// ```
        /// use lambda::prelude::*;
        /// use std::io::Cursor;
        ///
        /// let term = Term::new(var("x")).io(Cursor::new(b"A".to_vec()), Vec::<u8>::new());
        /// # let _ = term;
        /// ```
        pub fn io<R, W>(self, stdin: R, stdout: W) -> Self
        where
            R: Read + 'static,
            W: Write + 'static,
        {
            self.io_shared(stdin, Rc::new(RefCell::new(stdout)))
        }

        /// Installs `@Input` and `@Output`, sharing the writer with the caller.
        ///
        /// - `@Input u` reads one ASCII character and returns its Church
        ///   numeral. Input is consumed a line at a time (the reader is wrapped
        ///   in a [`BufReader`]), and the writer is flushed before each new
        ///   line is requested, so prompts appear before the program blocks.
        /// - `@Output n` evaluates `n` fully, requires a numeral below 128, and
        ///   writes that byte. The writer is flushed after each newline. It
        ///   returns `λu. u`.
        ///
        /// Both are [`Purity::Effectful`]: a thunk that ran one is never
        /// cached, so a shared effectful argument runs once per use.
        ///
        /// # Errors (at evaluation time)
        ///
        /// [`Error::UnexpectedEof`], [`Error::NotAscii`],
        /// [`Error::InvalidOutput`], or [`Error::Io`].
        ///
        /// ```
        /// use lambda::prelude::*;
        /// use std::{cell::RefCell, io::Cursor, rc::Rc};
        ///
        /// let out = Rc::new(RefCell::new(Vec::<u8>::new()));
        /// let mut term = Term::parse("@Output 'A'")?
        ///     .io_shared(Cursor::new(Vec::new()), Rc::clone(&out));
        /// term.evaluate(1_000)?;
        /// assert_eq!(out.borrow().as_slice(), b"A");
        /// # Ok::<(), Box<dyn std::error::Error>>(())
        /// ```
        pub fn io_shared<R, W>(self, stdin: R, stdout: Rc<RefCell<W>>) -> Self
        where
            R: Read + 'static,
            W: Write + 'static,
        {
            // Buffering makes the one-byte reads inside `read_buffered` cheap.
            // It is safe because the reader is *moved* in: nobody else can
            // observe bytes the `BufReader` read ahead.
            let stdin = Rc::new(RefCell::new(BufReader::new(stdin)));
            let flush_stdout = Rc::clone(&stdout);
            // Holds the not-yet-handed-out rest of the current input line.
            let buffer = Rc::new(RefCell::new(VecDeque::new()));
            self.builtin("Input", Purity::Effectful, move |_, _| {
                let c = read_buffered(&mut buffer.borrow_mut(), &mut *stdin.borrow_mut(), || {
                    Ok(flush_stdout.borrow_mut().flush()?)
                })?;
                Ok(Step::Return(church_numeral(c as u32)))
            })
            .builtin("Output", Purity::Effectful, move |_, arg| {
                let out = Rc::clone(&stdout);
                Ok(Step::Eval(
                    Strategy::Normal,
                    arg,
                    cont(move |_, value| {
                        let n = as_church_numeral(&value).ok_or(Error::InvalidOutput)?;
                        let byte = u8::try_from(n)
                            .ok()
                            .filter(u8::is_ascii)
                            .ok_or(Error::NotAscii(n))?;
                        write_ascii(&mut *out.borrow_mut(), byte as char)?;
                        Ok(Step::Return(unit()))
                    }),
                ))
            })
        }

        /// Installs `@Input` and `@Output` on the process's standard input and
        /// output. Equivalent to `self.io(io::stdin(), io::stdout())`.
        pub fn stdio(self) -> Self {
            self.io(io::stdin(), io::stdout())
        }

        /// Defines the combinators `#I #K #KI #S #B #C #W #Y #OMEGA`.
        ///
        /// `#Y` is the call-by-name fixed-point combinator and `#OMEGA` is
        /// `(λx. x x) (λx. x x)`, which never finishes evaluating.
        pub fn with_combinators(self) -> Self {
            self.define_all(COMBINATORS)
        }

        /// Defines Church booleans and logic:
        /// `#TRUE #FALSE #NOT #AND #OR #XOR #NAND #NOR #XNOR #IF #IMPLIES`.
        ///
        /// `#IF p a b` is just `p a b`: a Church boolean *is* its own
        /// conditional.
        pub fn with_booleans(self) -> Self {
            self.with_booleans_only()
        }

        /// Defines `#SUCC #PRED #ADD #SUB #MUL #POW #ISZERO #LEQ #GEQ #LT #GT
        /// #EQ` for Church numerals (also installs the booleans they return).
        ///
        /// `#SUB` is truncated: `#SUB 3 5` is `0`. Comparisons return Church
        /// booleans.
        pub fn with_arithmetic(self) -> Self {
            self.with_booleans_only().define_all(ARITHMETIC)
        }

        /// Defines `#PAIR #FST #SND #SWAP` (also installs the booleans).
        pub fn with_pairs(self) -> Self {
            self.with_booleans_only().define_all(PAIRS)
        }

        /// Defines `#NIL #CONS #ISNIL #FOLD #MAP #FILTER #LENGTH #SUM #APPEND`
        /// (also installs the booleans and arithmetic they use).
        ///
        /// The encoding matches [`list`](crate::list), so literals such as
        /// `[1, 2, 3]` work as arguments.
        pub fn with_lists(self) -> Self {
            self.with_arithmetic().define_all(LISTS)
        }

        /// Installs every constant library: combinators, booleans, arithmetic,
        /// pairs and lists. Does not install I/O.
        pub fn with_stdlib(self) -> Self {
            self.with_combinators()
                .with_arithmetic()
                .with_pairs()
                .with_lists()
        }

        /// Shared helper so other libraries can depend on the booleans.
        fn with_booleans_only(self) -> Self {
            self.define_all(BOOLEANS)
        }
    }
}

// ═════════════════════════════ tests ═════════════════════════════

/// Unit tests for the whole crate. They use both the public API and a few
/// crate-private helpers (`Term::new_thunk`, `Term::store`).
#[cfg(test)]
mod tests {
    use super::*;
    use crate::tokens::name;
    use std::{
        cell::{Cell, RefCell},
        io::Cursor,
        rc::Rc,
    };

    /// Parses `source`, panicking with a readable message on failure.
    fn p(source: &str) -> Expr {
        parse(source).unwrap_or_else(|e| panic!("failed to parse {source:?}: {e}"))
    }

    /// Parses and fully evaluates `source` (100 000 steps) and prints it.
    fn norm(source: &str) -> String {
        let mut term = Term::parse(source).unwrap();
        term.evaluate(100_000).unwrap();
        term.show(term.expr())
    }

    /// An input stream over the bytes of `text`.
    fn input(text: &str) -> Cursor<Vec<u8>> {
        Cursor::new(text.as_bytes().to_vec())
    }

    /// Substitutes `rep` for `n` in `source` and prints the result.
    fn subst_show(source: &str, n: &str, rep: &str) -> String {
        let mut term = Term::new(p(source));
        term.substitute(n, &p(rep));
        term.to_string()
    }

    /// Builds a term with a `Tick` builtin that counts its calls and returns
    /// the numeral one; returns the term and the counter.
    fn with_tick(source: &str, purity: Purity) -> (Term, Rc<Cell<u32>>) {
        let calls = Rc::new(Cell::new(0));
        let seen = Rc::clone(&calls);
        let term = Term::parse(source)
            .unwrap()
            .builtin("Tick", purity, move |_, _| {
                seen.set(seen.get() + 1);
                Ok(Step::Return(church_numeral(1)))
            });
        (term, calls)
    }

    // ── parsing and printing ──

    /// Parse → show → parse is the identity on representative inputs.
    #[test]
    fn parse_and_show_round_trip() {
        for source in [
            "x",
            "λx. x",
            "(λx. x) y",
            "f (g x) (λy. y)",
            "[1, 'A', \"hi\"]",
            "[[a], []]",
            "@F x",
            "#c d",
            "x'",
            "λx y z. x z (y z)",
            "(g λx. x) y",
        ] {
            let expr = p(source);
            assert_eq!(p(&show(&expr)), expr, "{source}");
        }
    }

    /// Malformed sources produce the expected errors.
    #[test]
    fn parse_errors() {
        let cases: Vec<(&str, ParseError)> = vec![
            ("", ParseError::UnexpectedEof),
            ("(", ParseError::UnexpectedEof),
            ("()", ParseError::Unexpected(')')),
            ("x)", ParseError::Unexpected(')')),
            ("x,", ParseError::Unexpected(',')),
            ("[a", ParseError::UnexpectedEof),
            ("[,]", ParseError::Unexpected(',')),
            ("λ. x", ParseError::Unexpected('.')),
            ("λx", ParseError::UnexpectedEof),
            ("λx.", ParseError::UnexpectedEof),
            ("x.", ParseError::Unexpected('.')),
            ("'ab'", ParseError::Unexpected('b')),
            (r#""\q""#, ParseError::InvalidEscape('q')),
            ("70000", ParseError::NumberTooLarge),
        ];
        for (source, expected) in cases {
            assert_eq!(parse(source), Err(expected), "{source:?}");
        }
    }

    /// The invalid-escape message shows a single backslash.
    #[test]
    fn invalid_escape_message_has_one_backslash() {
        assert_eq!(
            ParseError::InvalidEscape('q').to_string(),
            r"invalid escape sequence '\q'"
        );
    }

    /// Regression: parentheses around a group that ends in a lambda must stay,
    /// otherwise the following argument is swallowed by the lambda.
    #[test]
    fn canon_keeps_parens_around_a_trailing_lambda() {
        assert_eq!(show(&p("(g λx. x) y")), "(g λx. x) y");
        // With nothing after it, the outer parentheses are redundant.
        assert_eq!(show(&p("(g λx. x)")), "g λx. x");
    }

    /// Regression: `app` must parenthesize a function containing a lambda that
    /// is not its first token.
    #[test]
    fn app_groups_functions_with_a_late_lambda() {
        let f = vec![
            Tok::Var(name("g")),
            Tok::Lam(name("x")),
            Tok::Var(name("x")),
        ];
        assert_eq!(show(&app(f, var("y"))), "(g λx. x) y");
    }

    // ── encodings ──

    /// Numerals, lists and strings round-trip through their decoders.
    #[test]
    fn numerals_lists_and_strings() {
        for n in [0, 1, 2, 5, 100] {
            assert_eq!(as_church_numeral(&church_numeral(n)), Some(n));
        }
        assert_eq!(as_church_numeral(&p("12")), Some(12));
        assert_eq!(as_church_numeral(&p("λf. f")), None);

        let items = vec![var("a"), var("b"), p("λx. x")];
        assert_eq!(as_list(&list(items.clone())), Some(items));
        assert_eq!(as_list(&list(vec![])), Some(vec![]));
        assert_eq!(as_list(&church_numeral(0)), Some(vec![]));

        assert_eq!(as_string(&string("hi").unwrap()), Some("hi".into()));
        assert_eq!(as_string(&p("\"a\\nb\"")), Some("a\nb".into()));
        assert_eq!(string("é"), None);
    }

    /// List binders avoid names used by the items.
    #[test]
    fn list_binders_avoid_names_used_by_items() {
        let items = vec![var("c"), var("n")];
        let l = list(items.clone());
        assert_eq!(show(&l), "λc_0. λn_0. c_0 c (c_0 n n_0)");
        assert_eq!(as_list(&l), Some(items));
    }

    // ── substitution ──

    /// Substitution avoids capture and respects shadowing.
    #[test]
    fn substitution_avoids_capture() {
        assert_eq!(subst_show("λy. x", "x", "y"), "λy_0. y");
        assert_eq!(subst_show("λx. x", "x", "y"), "λx. x");
        assert_eq!(subst_show("x x", "x", "f y"), "f y (f y)");
        assert_eq!(subst_show("λy. z", "x", "y"), "λy. z");
    }

    /// Capture checks look through thunks; the original thunk is untouched.
    #[test]
    fn substitution_looks_through_thunks() {
        let mut term = Term::new(vec![]);
        let id = term.new_thunk(var("y"));
        *term.expr_mut() = lam("y", vec![Tok::Var(name("x")), Tok::Thunk(id)]);
        term.substitute("x", &var("y"));
        assert_eq!(term.to_string(), "λy_0. y y_0");
        assert_eq!(term.store[id], ThunkState::Unevaluated(var("y")));
    }

    /// Aliases of one thunk still share one thunk after substitution.
    #[test]
    fn substitution_keeps_aliases_sharing_one_replacement() {
        let mut term = Term::new(vec![]);
        let id = term.new_thunk(var("x"));
        *term.expr_mut() = vec![Tok::Thunk(id), Tok::Thunk(id)];
        term.substitute("x", &var("y"));
        let [Tok::Thunk(a), Tok::Thunk(b)] = term.expr()[..] else {
            panic!("expected two thunks");
        };
        assert_eq!(a, b);
        assert_ne!(a, id);
        assert_eq!(term.to_string(), "y y");
    }

    /// Thunks the substitution does not affect keep their index.
    #[test]
    fn unaffected_thunks_keep_their_index() {
        let mut term = Term::new(vec![]);
        let id = term.new_thunk(var("y"));
        *term.expr_mut() = vec![Tok::Var(name("x")), Tok::Thunk(id)];
        term.substitute("x", &var("z"));
        assert_eq!(term.expr()[1], Tok::Thunk(id));
    }

    /// A binder of the substituted name shadows thunks below it.
    #[test]
    fn a_binder_of_the_name_shadows_thunks_under_it() {
        let mut term = Term::new(vec![]);
        let id = term.new_thunk(var("x"));
        *term.expr_mut() = lam("x", vec![Tok::Thunk(id)]);
        term.substitute("x", &var("y"));
        assert_eq!(term.to_string(), "λx. x");
    }

    // ── reduction ──

    /// Beta reduction takes one step; a normal form takes none.
    #[test]
    fn beta_reduction_and_step_counts() {
        let mut term = Term::parse("(λx. x) y").unwrap();
        assert_eq!(term.evaluate(10).unwrap(), 1);
        assert_eq!(term.expr(), &var("y"));
        assert_eq!(term.evaluate(10).unwrap(), 0);
    }

    /// The three strategies reduce to different depths.
    #[test]
    fn strategies_differ_in_how_deep_they_reduce() {
        let mut t = Term::parse("x ((λy. y) z)").unwrap();
        assert_eq!(t.evaluate_to_whnf(10).unwrap(), 0);
        assert_eq!(t.evaluate_to_weak_normal_form(10).unwrap(), 1);
        assert_eq!(t.show(t.expr()), "x z");

        let mut t = Term::parse("λx. (λy. y) x").unwrap();
        assert_eq!(t.evaluate_to_weak_normal_form(10).unwrap(), 0);
        assert_eq!(t.evaluate(10).unwrap(), 1);
        assert_eq!(t.to_string(), "λx. x");
    }

    /// The step budget is enforced.
    #[test]
    fn step_budget_is_enforced() {
        let mut term = Term::parse("(λx. x x) (λx. x x)").unwrap();
        assert!(matches!(term.evaluate(10), Err(Error::StepLimit(10))));
        let mut term = Term::parse("(λx. x) y").unwrap();
        assert!(matches!(term.evaluate(0), Err(Error::StepLimit(0))));
        assert_eq!(Term::parse("y").unwrap().evaluate(0).unwrap(), 0);
    }

    /// Church addition works through both normalization and decoding.
    #[test]
    fn church_arithmetic() {
        assert_eq!(
            as_church_numeral(&p(&norm("(λn f x. f (n f x)) 2"))),
            Some(3)
        );
        let mut term = Term::parse("(λm n f x. m f (n f x)) 3 4").unwrap();
        assert_eq!(term.as_numeral().unwrap(), 7);
    }

    /// Constants resolve lazily; bad ones report errors on first use.
    #[test]
    fn constants_resolve_during_evaluation() {
        let mut term = Term::parse("#id y").unwrap().constant_source("id", "λx. x");
        assert_eq!(term.evaluate(100).unwrap(), 2);
        assert_eq!(term.expr(), &var("y"));

        let mut term = Term::parse("#bad").unwrap().constant_source("bad", "(");
        assert!(matches!(term.evaluate(10), Err(Error::Parse { .. })));

        let mut term = Term::parse("#nope (@nope x)").unwrap();
        assert_eq!(term.evaluate(10).unwrap(), 0);
    }

    // ── thunks, sharing and effects ──

    /// A pure thunk runs once however often it is used.
    #[test]
    fn pure_thunks_are_shared() {
        let (mut term, calls) = with_tick("(λx. P x x) (@Tick z)", Purity::Pure);
        term.evaluate_to_weak_normal_form(100).unwrap();
        assert_eq!(calls.get(), 1);
    }

    /// An effectful thunk runs once per use.
    #[test]
    fn effectful_thunks_split() {
        let (mut term, calls) = with_tick("(λx. P x x) (@Tick z)", Purity::Effectful);
        term.evaluate_to_weak_normal_form(100).unwrap();
        assert_eq!(calls.get(), 2);
    }

    /// Weak head evaluation does not touch unused arguments.
    #[test]
    fn whnf_does_not_evaluate_arguments() {
        let (mut term, calls) = with_tick("(λx. y) (@Tick z)", Purity::Effectful);
        term.evaluate_to_whnf(20).unwrap();
        assert_eq!(calls.get(), 0);
        assert_eq!(term.expr(), &var("y"));
    }

    /// Forcing a pure thunk caches its value.
    #[test]
    fn forcing_a_pure_thunk_caches_its_value() {
        let mut term = Term::new(vec![]);
        let id = term.new_thunk(p("(λx. x) y"));
        *term.expr_mut() = vec![Tok::Thunk(id)];
        term.evaluate(10).unwrap();
        assert_eq!(term.expr(), &var("y"));
        assert_eq!(term.store[id], ThunkState::Evaluated(var("y")));
    }

    /// Forcing an effectful thunk does not cache it.
    #[test]
    fn forcing_an_effectful_thunk_does_not_cache() {
        let (mut term, calls) = with_tick("z", Purity::Effectful);
        let id = term.new_thunk(p("@Tick z"));
        *term.expr_mut() = vec![Tok::Thunk(id)];
        term.evaluate_to_weak_normal_form(100).unwrap();
        assert_eq!(calls.get(), 1);
        assert!(matches!(term.store[id], ThunkState::Unevaluated(_)));
    }

    /// Forcing a thunk that is already `Evaluating` is a cycle.
    #[test]
    fn forcing_a_thunk_under_evaluation_is_a_cycle() {
        let mut term = Term::new(vec![Tok::Thunk(0)]);
        term.store.push(ThunkState::Evaluating);
        assert!(matches!(term.evaluate(10), Err(Error::CyclicThunk)));
    }

    /// A self-referential thunk is a cycle and is restored afterwards.
    #[test]
    fn a_thunk_that_contains_itself_is_a_cycle() {
        let mut term = Term::new(vec![Tok::Thunk(0)]);
        term.store
            .push(ThunkState::Unevaluated(vec![Tok::Thunk(0)]));
        assert!(matches!(term.evaluate(10), Err(Error::CyclicThunk)));
        assert!(matches!(term.store[0], ThunkState::Unevaluated(_)));
    }

    /// A builtin error restores the thunk being forced.
    #[test]
    fn failed_forcing_restores_the_thunk() {
        let mut term = Term::new(vec![]).builtin("Boom", Purity::Effectful, |_, _| {
            Err(Error::Custom("boom".into()))
        });
        let id = term.new_thunk(p("@Boom x"));
        *term.expr_mut() = vec![Tok::Thunk(id)];
        assert!(matches!(term.evaluate(10), Err(Error::Custom(_))));
        assert!(matches!(term.store[id], ThunkState::Unevaluated(_)));
    }

    /// Running out of budget inside a thunk restores it.
    #[test]
    fn budget_errors_inside_thunks_restore_them() {
        let mut term = Term::new(vec![]);
        let id = term.new_thunk(p("(λx. x x) (λx. x x)"));
        *term.expr_mut() = vec![Tok::Thunk(id)];
        assert!(matches!(term.evaluate(10), Err(Error::StepLimit(10))));
        assert!(matches!(term.store[id], ThunkState::Unevaluated(_)));
    }

    /// `Term` display expands thunks; the free `show` prints a marker.
    #[test]
    fn display_looks_through_thunks() {
        let mut term = Term::new(vec![]);
        let id = term.new_thunk(p("f x"));
        *term.expr_mut() = vec![Tok::Var(name("g")), Tok::Thunk(id)];
        assert_eq!(term.to_string(), "g (f x)");
        assert_eq!(show(term.expr()), format!("g <thunk {id}>"));
    }

    // ── builtins ──

    /// `@Force` returns unit; `@Let` binds the evaluated value.
    #[test]
    fn force_and_let() {
        let mut term = Term::parse("@Force ((λy. y) z)").unwrap();
        term.evaluate(100).unwrap();
        assert_eq!(term.expr(), &unit());

        let mut term = Term::parse("@Let ((λy. y) z)").unwrap();
        term.evaluate(100).unwrap();
        assert_eq!(term.expr(), &lam("k", app(var("k"), var("z"))));

        let mut term = Term::parse("@Let k").unwrap();
        term.evaluate(100).unwrap();
        assert_eq!(term.to_string(), "λk_0. k_0 k");
    }

    /// A custom builtin can continue through the frame stack.
    #[test]
    fn custom_builtins_continue_through_the_frame_stack() {
        let mut term = Term::parse("@Double ((λn. n) 21)").unwrap().builtin(
            "Double",
            Purity::Pure,
            |_, arg| {
                Ok(Step::Eval(
                    Strategy::Normal,
                    arg,
                    cont(|_, v| {
                        let n = as_church_numeral(&v).ok_or(Error::NotNumeral)?;
                        Ok(Step::Return(church_numeral(n * 2)))
                    }),
                ))
            },
        );
        assert_eq!(term.as_numeral().unwrap(), 42);
    }

    // ── standard library ──

    /// The constant libraries evaluate as documented.
    #[test]
    fn stdlib_arithmetic_and_booleans() {
        let num = |src: &str| {
            let mut t = Term::parse(src).unwrap().with_stdlib();
            t.as_numeral().unwrap()
        };
        assert_eq!(num("#ADD 3 4"), 7);
        assert_eq!(num("#MUL 3 4"), 12);
        assert_eq!(num("#SUB 7 3"), 4);
        assert_eq!(num("#SUB 3 7"), 0);
        assert_eq!(num("#IF (#LEQ 2 3) 10 20"), 10);
        assert_eq!(num("#IF (#EQ 2 3) 10 20"), 20);
        assert_eq!(num("#IF (#GT 3 2) 10 20"), 10);
        assert_eq!(num("#IF (#GT 2 3) 10 20"), 20);
        assert_eq!(num("#LENGTH [5, 6, 7]"), 3);
        assert_eq!(num("#SUM (#MAP #SUCC [1, 2, 3])"), 9);
    }

    // ── I/O ──

    /// An effectful argument runs at every use.
    #[test]
    fn effects_rerun_at_every_use() {
        let out = Rc::new(RefCell::new(Vec::<u8>::new()));
        let mut term = Term::parse("(λx. x x) (@Output 33)")
            .unwrap()
            .io_shared(input(""), Rc::clone(&out));
        term.evaluate_to_weak_normal_form(1_000).unwrap();
        assert_eq!(out.borrow().as_slice(), b"!!");
    }

    /// Input and output together can echo a line.
    #[test]
    fn echo_program_copies_input_to_output() {
        let out = Rc::new(RefCell::new(Vec::<u8>::new()));
        let mut term = Term::new(var("start")).io_shared(input("Hi\n"), Rc::clone(&out));
        for _ in 0..3 {
            *term.expr_mut() = p("@Output (@Input u)");
            term.evaluate(1_000).unwrap();
        }
        assert_eq!(out.borrow().as_slice(), b"Hi\n");
    }

    /// Input errors: empty stream and non-ASCII byte.
    #[test]
    fn input_errors() {
        let mut term = Term::parse("@Input u")
            .unwrap()
            .io(input(""), Vec::<u8>::new());
        assert!(matches!(term.evaluate(10), Err(Error::UnexpectedEof)));
        let mut term = Term::parse("@Input u")
            .unwrap()
            .io(Cursor::new(vec![0xC3, 0xA9, b'\n']), Vec::<u8>::new());
        assert!(matches!(term.evaluate(10), Err(Error::NotAscii(195))));
    }

    /// Output errors: non-numeral and out-of-range numeral.
    #[test]
    fn output_rejects_bad_arguments() {
        let mut t = Term::parse("@Output x")
            .unwrap()
            .io(input(""), Vec::<u8>::new());
        assert!(matches!(t.evaluate(100), Err(Error::InvalidOutput)));
        let mut t = Term::parse("@Output 200")
            .unwrap()
            .io(input(""), Vec::<u8>::new());
        assert!(matches!(t.evaluate(1_000), Err(Error::NotAscii(200))));
    }
}