open Sexplib.Std

(* surface type syntax, could be identical in shape or allow sugar *)
type typ =
  | TVar of string
  | TAtom of string
  | TImplies of typ * typ       (* A → B *)
  | TAnd of typ * typ           (* A ∧ B *)
  | TOr of typ * typ            (* A ∨ B *)
  | TTop                        (* ⊤ *)
  | TBot                        (* ⊥ *)
  | TForall of string * typ      (* ∀α. τ *)
[@@deriving sexp]

type expr =
  | EVar of string
  | EImplyIntro of string * typ * expr          (* λx:A. e   *)
  | EImplyElim  of expr * expr                  (* application f a *)
  | EAndIntro   of expr * expr                  (* (e1,e2) *)
  | EAndElimLeft  of expr                        (* fst *)
  | EAndElimRight of expr                        (* snd *)
  | EOrIntroLeft  of expr * typ                 (* inl e as B *)
  | EOrIntroRight of typ * expr                 (* inr e as A *)
  | EOrElim of expr * (string * expr) * (string * expr)  (* case c of inl x⇒e1 | inr y⇒e2 *)
  | ETopIntro                                   (* () *)
  | EBottomElim of expr * typ                   (* abort e to type *)
  | ELet of string * typ * expr * expr          (* let x:τ = e1 in e2 *)
[@@deriving sexp]

type definition = {
  def_name      : string;
  def_params    : (string * typ) list;
  def_return    : typ;
  def_body      : expr;
} [@@deriving sexp]

type program = {
  definitions : definition list;
} [@@deriving sexp]
