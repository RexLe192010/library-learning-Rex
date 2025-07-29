open Sexplib.Std

type typ =
  | TInt
  | TString
  | TBool
  | TList of typ
  | TFun  of typ list * typ
[@@deriving sexp]

type expr =
  | EInt    of int
  | EString of string
  | EBool   of bool
  | EVar    of string
  | EApp    of string * expr list
  | EIf     of expr * expr * expr
  | ELam    of (string * typ) list * typ * expr
  | ENil
  | ECons   of expr * expr
  | EHead   of expr
  | ETail   of expr
[@@deriving sexp]

type definition = {
  def_name      : string;
  def_params    : (string * typ) list;
  def_return    : typ;
  def_body      : expr;
} [@@deriving sexp]

type program = {
  definitions : definition list;
  main_expr   : expr;
} [@@deriving sexp]