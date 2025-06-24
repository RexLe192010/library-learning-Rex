pub fn add(left: u64, right: u64) -> u64 {
    left + right
}

pub fn hello_from_library() {
    println!("Hello from the `lambda_gym` library!");
}

/// --------------
/// 10. main for standalone testing
/// --------------

pub fn main_test() {
    let defs = r#"
        def plus (x : Int) (y : Int) : Int := x + y;
        def mkpair (a : Int) (b : Bool) : (Int × Bool) := (a, b);
        def head (p : (Int × Bool)) : Int := fst p;
        def tail (p : (Int × Bool)) : Bool := snd p;
    "#;
    let tests = vec![
        ("plus 3 5".to_string(), "8".to_string()),
        ("mkpair 7 false".to_string(), "(7, false)".to_string()),
        ("head (mkpair 3 true)".to_string(), "3".to_string()),
        ("tail (mkpair 3 false)".to_string(), "false".to_string()),
        ("plus true 5".to_string(), "".to_string()),
    ];

    match typecheck_and_tests(defs, &tests) {
        Ok((time_ns, mem_bytes, results, all_ok, score)) => {
            println!("time_ns = {}", time_ns);
            println!("memory_bytes = {}", mem_bytes);
            println!("test_results = {:?}", results);
            println!("typechecked all defs: {}", all_ok);
            println!("subterm_score = {:.3}", score);
        }
        Err(e) => println!("Error: {}", e),
    }
}

// Imported crates and what they’re used for:
// ------------------------------------------
// `anyhow::{anyhow, Result}`     → error handling with `anyhow!` and `Result<T>` aliases.
// `lazy_static::lazy_static`      → for defining global, lazily-initialized `RwLock<HashMap<…>>`.
// `libc`                          → to call `sysconf(_SC_PAGESIZE)` when measuring RSS memory.
// `parking_lot::RwLock`           → a fast read-write lock around our global type/runtime environments.
// `pyo3::exceptions::PyRuntimeError` → to report errors back into Python.
// `pyo3::prelude::*`              → common PyO3 traits and types (e.g., `PyResult`, `Python`, `PyModule`).
// `pyo3::types::{PyBool, PyDict, PyList}` → concrete Python types we build to return `test_results`, etc.
// `rayon::prelude::*`             → for parallel iteration when batching typechecks.
// `std::collections::HashMap`     → our environments mapping names to types/values.
// `std::fs::File`                 → to open `/proc/self/statm`.
// `std::io::{BufRead, BufReader}` → to read from `/proc/self/statm`.
// `std::os::raw::c_long`          → type for `sysconf`’s return value.
// `std::time::Instant`            → to measure execution time for tests.

use anyhow::{anyhow, Result};
use lazy_static::lazy_static;     // for GLOBAL_TYPE_ENV / GLOBAL_RUNTIME_ENV
use libc;                          // for get_rss_bytes() with sysconf
use parking_lot::RwLock;          // for global type/runtime HashMaps
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyList};
use rayon::prelude::*;
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::os::raw::c_long;
use std::time::Instant;


/// --------------
/// 1. AST: Types & Terms with products and built-in ops
/// --------------

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BaseType {
    Int,
    Bool,
    String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Type {
    TBase(BaseType),
    TArrow(Box<Type>, Box<Type>),
    TProd(Box<Type>, Box<Type>),
}

impl std::fmt::Display for Type {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Type::TBase(BaseType::Int) => write!(f, "Int"),
            Type::TBase(BaseType::Bool) => write!(f, "Bool"),
            Type::TBase(BaseType::String) => write!(f, "String"),
            Type::TArrow(t1, t2) => write!(f, "({} → {})", t1, t2),
            Type::TProd(t1, t2) => write!(f, "({} × {})", t1, t2),
        }
    }
}

#[derive(Clone, Debug)]
pub enum Term {
    Var(String),
    Top(String),
    Lam(String, Type, Box<Term>),
    App(Box<Term>, Box<Term>),

    // Literals
    True,
    False,
    IntLit(i64),
    StrLit(String),

    // If-then-else
    If(Box<Term>, Box<Term>, Box<Term>),

    // Pairs
    Pair(Box<Term>, Box<Term>),
    Fst(Box<Term>),
    Snd(Box<Term>),
}

#[derive(Clone, Debug)]
pub struct Definition {
    pub name: String,
    pub ty: Type,
    pub body: Term,
}

#[derive(Clone, Debug)]
pub struct Program {
    pub defs: Vec<Definition>,
    pub main: Term,
}


/// --------------
/// 2. Parser (Lean‐style + Pratt for infix, plus multi-arg defs)
/// --------------

struct Parser<'a> {
    src: &'a str,
    pos: usize,
    len: usize,
}

impl<'a> Parser<'a> {
    fn new(src: &'a str) -> Self {
        Self {
            src,
            pos: 0,
            len: src.len(),
        }
    }

    fn peek_char(&self) -> Option<char> {
        self.src[self.pos..].chars().next()
    }
    fn bump(&mut self) -> Option<char> {
        if self.pos >= self.len {
            return None;
        }
        let c = self.src[self.pos..].chars().next().unwrap();
        self.pos += c.len_utf8();
        Some(c)
    }
    fn eat_whitespace(&mut self) {
        while let Some(c) = self.peek_char() {
            if c.is_whitespace() {
                self.bump();
            } else {
                break;
            }
        }
    }
    fn expect_str(&mut self, s: &str) -> Result<()> {
        self.eat_whitespace();
        if self.src[self.pos..].starts_with(s) {
            self.pos += s.len();
            Ok(())
        } else {
            Err(anyhow!("Expected “{}” at pos {}", s, self.pos))
        }
    }
    fn parse_ident(&mut self) -> Result<String> {
        self.eat_whitespace();
        let mut id = String::new();
        if let Some(c) = self.peek_char() {
            if c.is_ascii_alphabetic() || c == '_' {
                id.push(self.bump().unwrap());
            } else {
                return Err(anyhow!(
                    "Identifier must start with letter/underscore at pos {}",
                    self.pos
                ));
            }
        } else {
            return Err(anyhow!("Unexpected EOF while parsing ident"));
        }
        while let Some(c) = self.peek_char() {
            if c.is_ascii_alphanumeric() || c == '_' {
                id.push(self.bump().unwrap());
            } else {
                break;
            }
        }
        Ok(id)
    }

    /// Parse a base type or a parenthesized arrow/product type.
    fn parse_type(&mut self) -> Result<Type> {
        self.eat_whitespace();
        // Base types
        if self.src[self.pos..].starts_with("Int") {
            self.pos += 3;
            return Ok(Type::TBase(BaseType::Int));
        }
        if self.src[self.pos..].starts_with("Bool") {
            self.pos += 4;
            return Ok(Type::TBase(BaseType::Bool));
        }
        if self.src[self.pos..].starts_with("String") {
            self.pos += 6;
            return Ok(Type::TBase(BaseType::String));
        }
        // Parenthesized arrow or product
        if self.src[self.pos..].starts_with('(') {
            self.expect_str("(")?;
            let t1 = self.parse_type()?;
            self.eat_whitespace();
            // Could be “→” or “->” or “×” or “*”
            if self.src[self.pos..].starts_with('→') {
                self.pos += '→'.len_utf8();
                let t2 = self.parse_type()?;
                self.eat_whitespace();
                self.expect_str(")")?;
                return Ok(Type::TArrow(Box::new(t1), Box::new(t2)));
            } else if self.src[self.pos..].starts_with("->") {
                self.pos += 2;
                let t2 = self.parse_type()?;
                self.eat_whitespace();
                self.expect_str(")")?;
                return Ok(Type::TArrow(Box::new(t1), Box::new(t2)));
            } else if self.src[self.pos..].starts_with('×') {
                self.pos += '×'.len_utf8();
                let t2 = self.parse_type()?;
                self.eat_whitespace();
                self.expect_str(")")?;
                return Ok(Type::TProd(Box::new(t1), Box::new(t2)));
            } else if self.src[self.pos..].starts_with('*') {
                self.pos += 1;
                let t2 = self.parse_type()?;
                self.eat_whitespace();
                self.expect_str(")")?;
                return Ok(Type::TProd(Box::new(t1), Box::new(t2)));
            } else {
                return Err(anyhow!(
                    "Expected “→/->/×/*” in type at pos {}",
                    self.pos
                ));
            }
        }
        Err(anyhow!("Unknown type at pos {}", self.pos))
    }

    /// Parse zero or more `(arg : T)` before `: ReturnType := body;`
    fn parse_definition(&mut self) -> Result<Definition> {
        self.eat_whitespace();
        self.expect_str("def")?;
        let name = self.parse_ident()?;
        self.eat_whitespace();

        // 1) Parse zero or more parameters of the form `(x : T)`
        let mut args: Vec<(String, Type)> = Vec::new();
        while self.src[self.pos..].starts_with('(') {
            self.expect_str("(")?;
            let arg_name = self.parse_ident()?;
            self.eat_whitespace();
            self.expect_str(":")?;
            let arg_ty = self.parse_type()?;
            self.eat_whitespace();
            self.expect_str(")")?;
            args.push((arg_name, arg_ty));
            self.eat_whitespace();
        }

        // 2) Parse `: ReturnType`
        self.expect_str(":")?;
        let mut ret_ty = self.parse_type()?;
        self.eat_whitespace();

        // 3) Expect `:=`
        self.expect_str(":=")?;
        // 4) Parse the body expression
        let body_expr = self.parse_expr()?;
        self.eat_whitespace();
        // 5) Expect semicolon
        self.expect_str(";")?;

        // 6) Build the fully-curried function type:
        //    e.g. if args = [(x,T1), (y,T2), (z,T3)], ret_ty = R,
        //    then fun_ty = T1 → (T2 → (T3 → R)).
        let mut fun_ty = ret_ty.clone();
        for &(_, ref arg_ty) in args.iter().rev() {
            fun_ty = Type::TArrow(Box::new(arg_ty.clone()), Box::new(fun_ty));
        }

        // 7) Wrap `body_expr` in nested Lambdas for each arg:
        //    e.g. Lam(x,T1, Lam(y,T2, Lam(z,T3, body_expr))).
        let mut lam_body = body_expr;
        for (arg_name, arg_ty) in args.iter().rev() {
            lam_body = Term::Lam(arg_name.clone(), arg_ty.clone(), Box::new(lam_body));
        }

        Ok(Definition {
            name,
            ty: fun_ty,
            body: lam_body,
        })
    }

    /// Top‐level: zero or more `def …;` then one expression.
    fn parse_program(&mut self) -> Result<Program> {
        let mut defs = Vec::new();
        loop {
            self.eat_whitespace();
            if self.pos >= self.len {
                return Err(anyhow!("Unexpected EOF: missing main expression"));
            }
            if self.src[self.pos..].starts_with("def") {
                let d = self.parse_definition()?;
                defs.push(d);
            } else {
                break;
            }
        }
        let main_expr = self.parse_expr()?;
        Ok(Program {
            defs,
            main: main_expr,
        })
    }

    /// Parse an expression with full precedence.
    fn parse_expr(&mut self) -> Result<Term> {
        self.parse_or_expr()
    }

    /// OrExpr ::= AndExpr { "or" AndExpr }
    fn parse_or_expr(&mut self) -> Result<Term> {
        let mut lhs = self.parse_and_expr()?;
        loop {
            self.eat_whitespace();
            if self.src[self.pos..].starts_with("or") {
                self.pos += 2;
                let rhs = self.parse_and_expr()?;
                lhs = Term::App(
                    Box::new(Term::App(Box::new(Term::Top("or".into())), Box::new(lhs))),
                    Box::new(rhs),
                );
            } else {
                break;
            }
        }
        Ok(lhs)
    }

    /// AndExpr ::= EqExpr { "and" EqExpr }
    fn parse_and_expr(&mut self) -> Result<Term> {
        let mut lhs = self.parse_eq_expr()?;
        loop {
            self.eat_whitespace();
            if self.src[self.pos..].starts_with("and") {
                self.pos += 3;
                let rhs = self.parse_eq_expr()?;
                lhs = Term::App(
                    Box::new(Term::App(Box::new(Term::Top("and".into())), Box::new(lhs))),
                    Box::new(rhs),
                );
            } else {
                break;
            }
        }
        Ok(lhs)
    }

    /// EqExpr ::= RelExpr { ("=" | "<=" | ">=") RelExpr }
    fn parse_eq_expr(&mut self) -> Result<Term> {
        let mut lhs = self.parse_rel_expr()?;
        loop {
            self.eat_whitespace();
            if self.src[self.pos..].starts_with("<=") {
                self.pos += 2;
                let rhs = self.parse_rel_expr()?;
                lhs = Term::App(
                    Box::new(Term::App(Box::new(Term::Top("<=".into())), Box::new(lhs))),
                    Box::new(rhs),
                );
            } else if self.src[self.pos..].starts_with(">=") {
                self.pos += 2;
                let rhs = self.parse_rel_expr()?;
                lhs = Term::App(
                    Box::new(Term::App(Box::new(Term::Top(">=".into())), Box::new(lhs))),
                    Box::new(rhs),
                );
            } else if self.src[self.pos..].starts_with('=') {
                self.pos += 1;
                let rhs = self.parse_rel_expr()?;
                lhs = Term::App(
                    Box::new(Term::App(Box::new(Term::Top("=".into())), Box::new(lhs))),
                    Box::new(rhs),
                );
            } else {
                break;
            }
        }
        Ok(lhs)
    }

    /// RelExpr ::= AddExpr { ("<" | ">") AddExpr }
    fn parse_rel_expr(&mut self) -> Result<Term> {
        let mut lhs = self.parse_add_expr()?;
        loop {
            self.eat_whitespace();
            if self.src[self.pos..].starts_with('<') {
                self.pos += 1;
                let rhs = self.parse_add_expr()?;
                lhs = Term::App(
                    Box::new(Term::App(Box::new(Term::Top("<".into())), Box::new(lhs))),
                    Box::new(rhs),
                );
            } else if self.src[self.pos..].starts_with('>') {
                self.pos += 1;
                let rhs = self.parse_add_expr()?;
                lhs = Term::App(
                    Box::new(Term::App(Box::new(Term::Top(">".into())), Box::new(lhs))),
                    Box::new(rhs),
                );
            } else {
                break;
            }
        }
        Ok(lhs)
    }

    /// AddExpr ::= MulExpr { ("+" | "-") MulExpr }
    fn parse_add_expr(&mut self) -> Result<Term> {
        let mut lhs = self.parse_mul_expr()?;
        loop {
            self.eat_whitespace();
            if self.src[self.pos..].starts_with('+') {
                self.pos += 1;
                let rhs = self.parse_mul_expr()?;
                lhs = Term::App(
                    Box::new(Term::App(Box::new(Term::Top("+".into())), Box::new(lhs))),
                    Box::new(rhs),
                );
            } else if self.src[self.pos..].starts_with('-') {
                self.pos += 1;
                let rhs = self.parse_mul_expr()?;
                lhs = Term::App(
                    Box::new(Term::App(Box::new(Term::Top("-".into())), Box::new(lhs))),
                    Box::new(rhs),
                );
            } else {
                break;
            }
        }
        Ok(lhs)
    }

    /// MulExpr ::= UnaryExpr { "*" UnaryExpr }
    fn parse_mul_expr(&mut self) -> Result<Term> {
        let mut lhs = self.parse_unary_expr()?;
        loop {
            self.eat_whitespace();
            if self.src[self.pos..].starts_with('*') {
                self.pos += 1;
                let rhs = self.parse_unary_expr()?;
                lhs = Term::App(
                    Box::new(Term::App(Box::new(Term::Top("*".into())), Box::new(lhs))),
                    Box::new(rhs),
                );
            } else {
                break;
            }
        }
        Ok(lhs)
    }

    /// UnaryExpr ::= "not" UnaryExpr | Primary
    fn parse_unary_expr(&mut self) -> Result<Term> {
        self.eat_whitespace();
        if self.src[self.pos..].starts_with("not") {
            self.pos += 3;
            let inner = self.parse_unary_expr()?;
            Ok(Term::App(Box::new(Term::Top("not".into())), Box::new(inner)))
        } else {
            self.parse_primary()
        }
    }

    /// Primary ::= true | false | IntLit | StrLit
    ///           | "fst" Primary | "snd" Primary | "cons" Primary Primary
    ///           | Ident [application] | "(" Expr ")"
    fn parse_primary(&mut self) -> Result<Term> {
        self.eat_whitespace();
        // true/false
        if self.src[self.pos..].starts_with("true") {
            self.pos += 4;
            return Ok(Term::True);
        }
        if self.src[self.pos..].starts_with("false") {
            self.pos += 5;
            return Ok(Term::False);
        }
        // if-then-else
        if self.src[self.pos..].starts_with("if") {
            self.pos += 2;
            let cond = self.parse_expr()?;
            self.eat_whitespace();
            self.expect_str("then")?;
            let e2 = self.parse_expr()?;
            self.eat_whitespace();
            self.expect_str("else")?;
            let e3 = self.parse_expr()?;
            return Ok(Term::If(Box::new(cond), Box::new(e2), Box::new(e3)));
        }
        // integer literal
        if let Some(c) = self.peek_char() {
            if c.is_ascii_digit() {
                let mut num = 0i64;
                while let Some(d) = self.peek_char() {
                    if d.is_ascii_digit() {
                        num = num * 10 + (d as u8 - b'0') as i64;
                        self.bump();
                    } else {
                        break;
                    }
                }
                return Ok(Term::IntLit(num));
            }
        }
        // string literal
        if self.src[self.pos..].starts_with('"') {
            self.pos += 1;
            let mut s = String::new();
            while let Some(c) = self.peek_char() {
                if c == '"' {
                    self.pos += 1;
                    break;
                }
                s.push(self.bump().unwrap());
            }
            return Ok(Term::StrLit(s));
        }
        // fst e / snd e / cons e1 e2
        if self.src[self.pos..].starts_with("fst") {
            self.pos += 3;
            let e = self.parse_primary()?;
            return Ok(Term::Fst(Box::new(e)));
        }
        if self.src[self.pos..].starts_with("snd") {
            self.pos += 3;
            let e = self.parse_primary()?;
            return Ok(Term::Snd(Box::new(e)));
        }
        if self.src[self.pos..].starts_with("cons") {
            self.pos += 4;
            let e1 = self.parse_primary()?;
            let e2 = self.parse_primary()?;
            return Ok(Term::Pair(Box::new(e1), Box::new(e2)));
        }
        // parenthesized expression or pair
        if self.src[self.pos..].starts_with('(') {
            self.expect_str("(")?;
            let inner = self.parse_expr()?;
            self.eat_whitespace();
            if self.src[self.pos..].starts_with(',') {
                self.pos += 1;
                let inner2 = self.parse_expr()?;
                self.eat_whitespace();
                self.expect_str(")")?;
                return Ok(Term::Pair(Box::new(inner), Box::new(inner2)));
            } else {
                self.eat_whitespace();
                self.expect_str(")" )?;
                return Ok(inner);
            }
        }
        // identifier (variable or Top) and optional single-argument application
        let id = self.parse_ident()?;
        self.eat_whitespace();
        if let Some(c) = self.peek_char() {
            if c == '(' || c.is_ascii_alphanumeric() || c == '"' || c.is_ascii_digit() {
                // treat as application: Top(id) applied to the next primary
                let arg = self.parse_primary()?;
                return Ok(Term::App(Box::new(Term::Top(id.clone())), Box::new(arg)));
            }
        }
        if id.chars().next().unwrap().is_lowercase() {
            Ok(Term::Var(id))
        } else {
            Ok(Term::Top(id))
        }
    }
}


/// --------------
/// 3. Type-Checker (with built-in operators +, -, *, =, <, >, <=, >=, and, or, not)
/// --------------

type TypeEnv = HashMap<String, Type>;
type LocalEnv = HashMap<String, Type>;

fn type_check_term(gamma: &LocalEnv, sigma: &TypeEnv, t: &Term) -> Result<Type> {
    match t {
        Term::Var(x) => gamma
            .get(x)
            .cloned()
            .ok_or_else(|| anyhow!("Unbound variable: {}", x)),

        Term::Top(f) => {
            match f.as_str() {
                "+" | "-" | "*" => {
                    // Int → (Int → Int)
                    Ok(Type::TArrow(
                        Box::new(Type::TBase(BaseType::Int)),
                        Box::new(Type::TArrow(
                            Box::new(Type::TBase(BaseType::Int)),
                            Box::new(Type::TBase(BaseType::Int)),
                        )),
                    ))
                }
                "=" | "<" | ">" | "<=" | ">=" => {
                    // Int → (Int → Bool)
                    Ok(Type::TArrow(
                        Box::new(Type::TBase(BaseType::Int)),
                        Box::new(Type::TArrow(
                            Box::new(Type::TBase(BaseType::Int)),
                            Box::new(Type::TBase(BaseType::Bool)),
                        )),
                    ))
                }
                "and" | "or" => {
                    // Bool → (Bool → Bool)
                    Ok(Type::TArrow(
                        Box::new(Type::TBase(BaseType::Bool)),
                        Box::new(Type::TArrow(
                            Box::new(Type::TBase(BaseType::Bool)),
                            Box::new(Type::TBase(BaseType::Bool)),
                        )),
                    ))
                }
                "not" => {
                    // Bool → Bool
                    Ok(Type::TArrow(
                        Box::new(Type::TBase(BaseType::Bool)),
                        Box::new(Type::TBase(BaseType::Bool)),
                    ))
                }
                "cons" => {
                    // Must be applied to two args; treat at App time
                    Err(anyhow!("`cons` must be applied"))
                }
                "fst" | "snd" => {
                    Err(anyhow!("`fst`/`snd` must be applied to a pair"))
                }
                _ => sigma
                    .get(f)
                    .cloned()
                    .ok_or_else(|| anyhow!("Unbound top-level name: {}", f)),
            }
        }

        Term::Lam(x, ty_x, body) => {
            let mut gamma2 = gamma.clone();
            gamma2.insert(x.clone(), ty_x.clone());
            let ty_body = type_check_term(&gamma2, sigma, body)?;
            Ok(Type::TArrow(Box::new(ty_x.clone()), Box::new(ty_body)))
        }

        Term::App(e1, e2) => {
            let tf = type_check_term(gamma, sigma, e1)?;
            match tf {
                Type::TArrow(ta_box, tr_box) => {
                    // move the inner Type out of each Box<Type>
                    let ta: Type = *ta_box;
                    let tr: Type = *tr_box;
                    let t2 = type_check_term(gamma, sigma, e2)?;
                    if t2 == ta {
                        Ok(tr)
                    } else {
                        Err(anyhow!(
                            "Type mismatch in application: got {} but expected {}",
                            t2,
                            ta
                        ))
                    }
                }
                other => Err(anyhow!("Expected arrow type, found {}", other)),
            }
        }

        Term::True | Term::False => Ok(Type::TBase(BaseType::Bool)),

        Term::If(e1, e2, e3) => {
            let t1 = type_check_term(gamma, sigma, e1)?;
            if t1 != Type::TBase(BaseType::Bool) {
                return Err(anyhow!("Guard of if not Bool, found {}", t1));
            }
            let t2 = type_check_term(gamma, sigma, e2)?;
            let t3 = type_check_term(gamma, sigma, e3)?;
            if t2 == t3 {
                Ok(t2)
            } else {
                Err(anyhow!(
                    "Branches of if have different types: {} vs {}",
                    t2, t3
                ))
            }
        }

        Term::IntLit(_) => Ok(Type::TBase(BaseType::Int)),

        Term::StrLit(_) => Ok(Type::TBase(BaseType::String)),

        Term::Pair(a, b) => {
            let ta = type_check_term(gamma, sigma, a)?;
            let tb = type_check_term(gamma, sigma, b)?;
            Ok(Type::TProd(Box::new(ta), Box::new(tb)))
        }

        Term::Fst(e0) => {
            let t0 = type_check_term(gamma, sigma, e0)?;
            match t0 {
                Type::TProd(t1_box, _t2_box) => {
                    let t1: Type = *t1_box;
                    Ok(t1)
                }
                other => Err(anyhow!("fst applied to non-pair type: {}", other)),
            }
        }

        Term::Snd(e0) => {
            let t0 = type_check_term(gamma, sigma, e0)?;
            match t0 {
                Type::TProd(_t1_box, t2_box) => {
                    let t2: Type = *t2_box;
                    Ok(t2)
                }
                other => Err(anyhow!("snd applied to non-pair type: {}", other)),
            }
        }
    }
}


/// --------------
/// 4. Evaluator (with built-in ops and products)
/// --------------

#[derive(Clone, Debug)]
pub enum Value {
    VBool(bool),
    VInt(i64),
    VStr(String),
    VClos(String, Type, Box<Term>, Env),
    VTop(String),
    VPair(Box<Value>, Box<Value>),
}

type Env = HashMap<String, Value>;

fn eval_term(rho: &mut Env, t: &Term) -> Result<Value> {
    match t {
        Term::Var(x) => rho
            .get(x)
            .cloned()
            .ok_or_else(|| anyhow!("Unbound variable at runtime: {}", x)),

        Term::Top(f) => match f.as_str() {
            // Built-ins must be applied
            "+" | "-" | "*" | "=" | "<" | ">" | "<=" | ">=" | "and" | "or" | "not"
            | "cons"
            | "fst"
            | "snd" => Err(anyhow!("Built-in `{}` must be applied", f)),
            _ => GLOBAL_RUNTIME_ENV.read()
                .get(f)
                .cloned()
                .ok_or_else(|| anyhow!("Unbound top-level at runtime: {}", f)),
        },

        Term::Lam(x, ty_x, body) => {
            let env_closure = rho.clone();
            Ok(Value::VClos(x.clone(), ty_x.clone(), body.clone(), env_closure))
        }

        Term::App(e1, e2) => {
            let v1 = eval_term(rho, e1)?;
            let v2 = eval_term(rho, e2)?;
            match v1 {
                Value::VClos(x, _ty_x, body, mut env_closure) => {
                    env_closure.insert(x.clone(), v2);
                    eval_term(&mut env_closure, &body)
                }
                Value::VTop(ref op) => {
                    // Built-in operators: expecting curried application
                    match op.as_str() {
                        "+" | "-" | "*" => {
                            let first = v2;
                            let op_name = op.clone();
                            Ok(Value::VClos(
                                "__y".into(),
                                Type::TBase(BaseType::Int),
                                Box::new(Term::App(
                                    Box::new(Term::App(
                                        Box::new(Term::Top(op_name)),
                                        Box::new(Term::IntLit(match first {
                                            Value::VInt(n) => n,
                                            _ => panic!("Expected Int for first arg of {}", op),
                                        })),
                                    )),
                                    Box::new(Term::Var("__y".into())),
                                )),
                                {
                                    let mut m = HashMap::new();
                                    m.insert("__y".into(), first);
                                    m
                                },
                            ))
                        }
                        "=" | "<" | ">" | "<=" | ">=" => {
                            let first = v2;
                            let op_name = op.clone();
                            Ok(Value::VClos(
                                "__y".into(),
                                Type::TBase(BaseType::Int),
                                Box::new(Term::App(
                                    Box::new(Term::App(
                                        Box::new(Term::Top(op_name)),
                                        Box::new(Term::IntLit(match first {
                                            Value::VInt(n) => n,
                                            _ => panic!("Expected Int for first arg of {}", op),
                                        })), 
                                    )),
                                    Box::new(Term::Var("__y".into())),
                                )),
                                {
                                    let mut m = HashMap::new();
                                    m.insert("__y".into(), first);
                                    m
                                },
                            ))
                        }
                        "and" | "or" => {
                            let first = v2;
                            let op_name = op.clone();
                            Ok(Value::VClos(
                                "__y".into(),
                                Type::TBase(BaseType::Bool),
                                Box::new(Term::App(
                                    Box::new(Term::App(
                                        Box::new(Term::Top(op_name)),
                                        Box::new(Term::True), // placeholder; will be replaced when the second arg is applied
                                    )),
                                    Box::new(Term::Var("__y".into())),
                                )),
                                {
                                    let mut m = HashMap::new();
                                    m.insert("__y".into(), first);
                                    m
                                },
                            ))
                        }
                        "not" => match v2 {
                            Value::VBool(b) => Ok(Value::VBool(!b)),
                            _ => Err(anyhow!("`not` applied to non-Bool")),
                        },
                        "cons" => {
                            Err(anyhow!("`cons` should have been desugared to Pair"))
                        }
                        "fst" => match v2 {
                            Value::VPair(v1_box, _v2_box) => {
                                let v1: Value = *v1_box;
                                Ok(v1)
                            }
                            _ => Err(anyhow!("`fst` on non-pair: {:?}", v2)),
                        },
                        "snd" => match v2 {
                            Value::VPair(_v1_box, v2_box) => {
                                let v2: Value = *v2_box;
                                Ok(v2)
                            }
                            _ => Err(anyhow!("`snd` on non-pair: {:?}", v2)),
                        },
                        _ => Err(anyhow!("Unexpected built-in `{}`", op)),
                    }
                }
                other => Err(anyhow!("Attempt to apply non-function: {:?}", other)),
            }
        }

        Term::If(e1, e2, e3) => {
            let v1 = eval_term(rho, e1)?;
            match v1 {
                Value::VBool(true) => eval_term(rho, e2),
                Value::VBool(false) => eval_term(rho, e3),
                _ => Err(anyhow!("Guard of if not Bool: {:?}", v1)),
            }
        }

        Term::True => Ok(Value::VBool(true)),
        Term::False => Ok(Value::VBool(false)),
        Term::IntLit(n) => Ok(Value::VInt(*n)),
        Term::StrLit(s) => Ok(Value::VStr(s.clone())),

        Term::Pair(a, b) => {
            let va = eval_term(rho, a)?;
            let vb = eval_term(rho, b)?;
            Ok(Value::VPair(Box::new(va), Box::new(vb)))
        }

        Term::Fst(e0) => {
            let v0 = eval_term(rho, e0)?;
            match v0 {
                Value::VPair(v1_box, _) => {
                    let v1: Value = *v1_box;
                    Ok(v1)
                }
                _ => Err(anyhow!("fst applied to non-pair: {:?}", v0)),
            }
        }

        Term::Snd(e0) => {
            let v0 = eval_term(rho, e0)?;
            match v0 {
                Value::VPair(_, v2_box) => {
                    let v2: Value = *v2_box;
                    Ok(v2)
                }
                _ => Err(anyhow!("snd applied to non-pair: {:?}", v0)),
            }
        }
    }
}


/// --------------
/// 5. Global Environments
/// --------------

lazy_static! {
    static ref GLOBAL_TYPE_ENV: RwLock<HashMap<String, Type>> = RwLock::new(HashMap::new());
    static ref GLOBAL_RUNTIME_ENV: RwLock<HashMap<String, Value>> = RwLock::new(HashMap::new());
}


/// --------------
/// 6. Helpers for Memory & Time
/// --------------

fn get_rss_bytes() -> Result<u64> {
    let file = File::open("/proc/self/statm")
        .map_err(|e| anyhow!("Failed to open /proc/self/statm: {}", e))?;
    let mut reader = BufReader::new(file);
    let mut line = String::new();
    reader.read_line(&mut line)?;
    let parts: Vec<&str> = line.split_whitespace().collect();
    if parts.len() < 2 {
        return Err(anyhow!("Unexpected /proc/self.statm format: {}", line));
    }
    let resident_pages: u64 = parts[1].parse().map_err(|e| {
        anyhow!("Failed to parse resident pages from statm “{}”: {}", parts[1], e)
    })?;
    let page_size: c_long = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    if page_size < 0 {
        return Err(anyhow!("sysconf(_SC_PAGESIZE) returned negative"));
    }
    Ok(resident_pages * (page_size as u64))
}


/// --------------
/// 7. Subterm Counting (partial type‐checking score)
/// --------------

fn count_typeable(
    gamma: &LocalEnv,
    sigma: &TypeEnv,
    t: &Term,
) -> (usize, usize) {
    let is_ok = type_check_term(gamma, sigma, t).is_ok();
    let mut num = if is_ok { 1 } else { 0 };
    let mut den = 1;

    match t {
        Term::Var(_) | Term::Top(_) | Term::True | Term::False | Term::IntLit(_) | Term::StrLit(_) => {}

        Term::Lam(x, ty_x, body) => {
            let mut gamma2 = gamma.clone();
            gamma2.insert(x.clone(), ty_x.clone());
            let (cn, cd) = count_typeable(&gamma2, sigma, body);
            num += cn;
            den += cd;
        }
        Term::App(e1, e2) => {
            let (n1, d1) = count_typeable(gamma, sigma, e1);
            let (n2, d2) = count_typeable(gamma, sigma, e2);
            num += n1 + n2;
            den += d1 + d2;
        }
        Term::If(e1, e2, e3) => {
            for e in [e1, e2, e3].iter() {
                let (n, d) = count_typeable(gamma, sigma, e);
                num += n;
                den += d;
            }
        }
        Term::Pair(a, b) => {
            let (na, da) = count_typeable(gamma, sigma, a);
            let (nb, db) = count_typeable(gamma, sigma, b);
            num += na + nb;
            den += da + db;
        }
        Term::Fst(e0) | Term::Snd(e0) => {
            let (n0, d0) = count_typeable(gamma, sigma, e0);
            num += n0;
            den += d0;
        }
    }
    (num, den)
}


/// --------------
/// 8. Typecheck + Tests + Profiling + Subterm Score
/// --------------

fn typecheck_and_tests(
    defs_src: &str,
    tests: &[(String, String)],
) -> Result<(i64, i64, Vec<bool>, bool, f64)> {
    // 1. Parse definitions
    let mut parser = Parser::new(defs_src);
    let mut defs = Vec::new();
    loop {
        parser.eat_whitespace();
        if parser.pos >= parser.len {
            break;
        }
        if parser.src[parser.pos..].starts_with("def") {
            let d = parser.parse_definition()?;
            defs.push(d);
        } else {
            return Err(anyhow!("Expected only `def …;` in defs_src"));
        }
    }

    // 2. Clear global environments
    {
        GLOBAL_TYPE_ENV.write().clear();
        GLOBAL_RUNTIME_ENV.write().clear();
    }

    // 3. Type-check each definition (with subterm count). If any fail, all_defs_ok=false.
    let mut total_typeable = 0;
    let mut total_subterms = 0;
    let mut all_defs_ok = true;

    for def in &defs {
        let f = &def.name;
        let tyf = &def.ty;
        let body = &def.body;
        if GLOBAL_TYPE_ENV.read().contains_key(f) {
            all_defs_ok = false;
            break;
        }
        GLOBAL_TYPE_ENV.write().insert(f.clone(), tyf.clone());

        // a) Subterm count under empty gamma
        let gamma_empty = HashMap::new();
        let (num, den) = count_typeable(&gamma_empty, &GLOBAL_TYPE_ENV.read(), body);
        total_typeable += num;
        total_subterms += den;

        // b) Full type-check of `body` under empty gamma
        let gamma0 = HashMap::new();
        match type_check_term(&gamma0, &GLOBAL_TYPE_ENV.read(), body) {
            Ok(t_body) => {
                if t_body != *tyf {
                    all_defs_ok = false;
                    break;
                }
            }
            Err(_) => {
                all_defs_ok = false;
                break;
            }
        }

        // c) If OK, insert closure into GLOBAL_RUNTIME_ENV
        if all_defs_ok {
            let mut rho = HashMap::new();
            let clos =
                eval_term(&mut rho, &Term::Lam(f.clone(), tyf.clone(), Box::new(body.clone())))?;
            GLOBAL_RUNTIME_ENV.write().insert(f.clone(), clos);
        } else {
            break;
        }
    }

    // 4. Measure time & memory before tests
    let start = Instant::now();
    let rss_before = get_rss_bytes()?;

    // 5. Run tests (if defs were OK)
    let mut test_results = Vec::new();
    if all_defs_ok {
        let gamma_empty = HashMap::new();
        for (expr, expected) in tests {
            let mut p2 = Parser::new(expr);
            let test_term = p2.parse_expr()?;
            // Type-check under empty gamma
            let _ = type_check_term(&gamma_empty, &GLOBAL_TYPE_ENV.read(), &test_term)?;
            // Evaluate
            let mut rho_test = HashMap::new();
            let v = eval_term(&mut rho_test, &test_term)?;
            // Serialize
            let s = match v {
                Value::VBool(b) => format!("{}", b),
                Value::VInt(i) => format!("{}", i),
                Value::VStr(s) => format!("\"{}\"", s),
                Value::VTop(f) => format!("<toplevel {}>", f),
                Value::VClos(_, _, _, _) => "<closure>".to_string(),
                Value::VPair(v1_box, v2_box) => {
                    let v1: Value = *v1_box;
                    let v2: Value = *v2_box;
                    fn serialize_val(val: &Value) -> String {
                        match val {
                            Value::VBool(b) => format!("{}", b),
                            Value::VInt(i) => format!("{}", i),
                            Value::VStr(s) => format!("\"{}\"", s),
                            Value::VTop(f) => format!("<toplevel {}>", f),
                            Value::VClos(_, _, _, _) => "<closure>".to_string(),
                            Value::VPair(vx_box, vy_box) => {
                                // `vx_box: &Box<Value>`.  Dereference twice to get `&Value`.
                                let vx_ref: &Value = &**vx_box;
                                let vy_ref: &Value = &**vy_box;
                                format!("({}, {})", serialize_val(vx_ref), serialize_val(vy_ref))
                            }
                        }
                    }
                    format!("({}, {})", serialize_val(&v1), serialize_val(&v2))
                }
            };
            test_results.push(s == *expected);
        }
    } else {
        test_results.resize(tests.len(), false);
    }

    // 6. Measure end time & memory
    let duration = start.elapsed().as_nanos() as i64;
    let rss_after = get_rss_bytes()?;
    let mem_diff = if rss_after >= rss_before {
        (rss_after - rss_before) as i64
    } else {
        0
    };

    // 7. Compute subterm score
    let subterm_score = if total_subterms > 0 {
        (total_typeable as f64) / (total_subterms as f64)
    } else {
        1.0
    };

    Ok((duration, mem_diff, test_results, all_defs_ok, subterm_score))
}


/// --------------
/// 9. Python FFI via PyO3
/// --------------

#[pyfunction]
fn py_typecheck_only(py_defs: String) -> PyResult<bool> {
    match typecheck_only(&py_defs) {
        Ok(()) => Ok(true),
        Err(_) => Ok(false),
    }
}

#[pyfunction]
fn py_typecheck_only_batch(py_defs: Vec<String>) -> PyResult<Vec<bool>> {
    let results: Vec<bool> = py_defs
        .par_iter()
        .map(|defs| match typecheck_only(defs) {
            Ok(()) => true,
            Err(_) => false,
        })
        .collect();
    Ok(results)
}

#[pyfunction]
fn py_typecheck_and_tests(
    py_defs: String,
    py_tests: Vec<(String, String)>,
) -> PyResult<PyObject> {
    Python::with_gil(|py| {
        match typecheck_and_tests(&py_defs, &py_tests) {
            Ok((time_ns, mem_bytes, test_results, typechecked, sub_score)) => {
                let dict = PyDict::new(py);
                dict.set_item("time_ns", time_ns)?;
                dict.set_item("memory_bytes", mem_bytes)?;
                let py_list = PyList::empty(py);
                for &b in &test_results {
                    py_list.append(PyBool::new(py, b))?;
                }
                dict.set_item("test_results", py_list)?;
                dict.set_item("typechecked", typechecked)?;
                dict.set_item("subterm_score", sub_score)?;
                Ok(dict.to_object(py))
            }
            Err(e) => Err(PyRuntimeError::new_err(format!("Error: {}", e))),
        }
    })
}

#[pymodule]
fn lambda_gym_py(_py: Python, m: &PyModule) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(py_typecheck_only, m)?)?;
    m.add_function(wrap_pyfunction!(py_typecheck_only_batch, m)?)?;
    m.add_function(wrap_pyfunction!(py_typecheck_and_tests, m)?)?;
    Ok(())
}

/// --------------
/// 11. Typecheck-only Helper
/// --------------

fn typecheck_only(src: &str) -> Result<()> {
    let mut parser = Parser::new(src);
    let mut defs = Vec::new();
    loop {
        parser.eat_whitespace();
        if parser.pos >= parser.len {
            break;
        }
        if parser.src[parser.pos..].starts_with("def") {
            let d = parser.parse_definition()?;
            defs.push(d);
        } else {
            return Err(anyhow!("Expected only `def …;` in typecheck-only mode"));
        }
    }
    {
        GLOBAL_TYPE_ENV.write().clear();
        GLOBAL_RUNTIME_ENV.write().clear();
    }
    for def in &defs {
        let f = &def.name;
        let tyf = &def.ty;
        let body = &def.body;
        if GLOBAL_TYPE_ENV.read().contains_key(f) {
            return Err(anyhow!("Duplicate top-level name: {}", f));
        }
        GLOBAL_TYPE_ENV.write().insert(f.clone(), tyf.clone());
        let gamma0 = HashMap::new();
        let t_body = type_check_term(&gamma0, &GLOBAL_TYPE_ENV.read(), body)?;
        if t_body != *tyf {
            return Err(anyhow!(
                "Type mismatch in definition “{}”: declared {} but body has {}",
                f,
                tyf,
                t_body
            ));
        }
    }
    // Check dummy `true : Bool`
    let gamma0 = HashMap::new();
    let t_main = type_check_term(&gamma0, &GLOBAL_TYPE_ENV.read(), &Term::True)?;
    if t_main != Type::TBase(BaseType::Bool) {
        return Err(anyhow!("Unexpected main type {:?}", t_main));
    }
    Ok(())
}
