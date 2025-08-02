open Sexplib
open Ast

(************** Parsing (string -> ast data structure -> prover data structure) **************)
let rec ast_typ_to_prover_typ : Ast.typ -> Prover.typ = function
  | Ast.TVar s -> Prover.TVar s
  | Ast.TAtom s -> Prover.TAtom s
  | Ast.TImplies (a, b) -> 
      Prover.TArrow (ast_typ_to_prover_typ a, ast_typ_to_prover_typ b)
  | Ast.TAnd (a, b) -> 
      Prover.TProd (ast_typ_to_prover_typ a, ast_typ_to_prover_typ b)
  | Ast.TOr (a, b) -> 
      Prover.TSum (ast_typ_to_prover_typ a, ast_typ_to_prover_typ b)
  | Ast.TTop -> Prover.TUnit
  | Ast.TBot -> Prover.TVoid
  | Ast.TForall (s, t) -> 
      Prover.TForall (s, ast_typ_to_prover_typ t)

let rec ast_expr_to_prover_expr : Ast.expr -> Prover.expr = function
  | Ast.EVar s -> Prover.Var s
  | Ast.EImplyIntro (x, t, e) -> 
      Prover.Lam (x, ast_typ_to_prover_typ t, ast_expr_to_prover_expr e)
  | Ast.EImplyElim (f, a) -> 
      Prover.App (ast_expr_to_prover_expr f, ast_expr_to_prover_expr a)
  | Ast.EAndIntro (e1, e2) -> 
      Prover.Pair (ast_expr_to_prover_expr e1, ast_expr_to_prover_expr e2)
  | Ast.EAndElimLeft e -> 
      Prover.Fst (ast_expr_to_prover_expr e)
  | Ast.EAndElimRight e -> 
      Prover.Snd (ast_expr_to_prover_expr e)
  | Ast.EOrIntroLeft (e, t) -> 
      Prover.Inl (ast_expr_to_prover_expr e, ast_typ_to_prover_typ t)
  | Ast.EOrIntroRight (t, e) -> 
      Prover.Inr (ast_expr_to_prover_expr e, ast_typ_to_prover_typ t)
  | Ast.EOrElim (c, (x, e1), (y, e2)) -> 
      Prover.Case (ast_expr_to_prover_expr c, 
                   (x, ast_expr_to_prover_expr e1),
                   (y, ast_expr_to_prover_expr e2))
  | Ast.ETopIntro -> 
      Prover.Unit
  | Ast.EBottomElim (e, t) -> 
      Prover.Abort (ast_expr_to_prover_expr e, ast_typ_to_prover_typ t)
  | Ast.ELet (x, t, e1, e2) -> 
      Prover.Let (x, ast_typ_to_prover_typ t, 
                  ast_expr_to_prover_expr e1, 
                  ast_expr_to_prover_expr e2)

let convert_definition (def : Ast.definition) : Prover.prover_definition = {
  name = def.def_name;
  params = List.map (fun (x, t) -> (x, ast_typ_to_prover_typ t)) def.def_params;
  return_type = ast_typ_to_prover_typ def.def_return;
  body = ast_expr_to_prover_expr def.def_body;
}

(* Convert entire program *)
let convert_program (prog : Ast.program) : Prover.prover_definition list =
  List.map convert_definition prog.definitions

(* Main parsing function *)
let parse_program (s : string) : (Prover.prover_definition list, exn) result =
  try 
    let ast_program = s |> Sexp.of_string |> Ast.program_of_sexp in
    Ok (convert_program ast_program)
  with exn -> Error exn

(************** Reverse parsing (prover data structure -> ast data structure -> string) **************)
let rec prover_typ_to_ast_typ : Prover.typ -> Ast.typ = function
  | Prover.TVar a -> TVar a
  | Prover.TAtom p -> TAtom p
  | Prover.TArrow (a, b) ->
      TImplies (prover_typ_to_ast_typ a, prover_typ_to_ast_typ b)
  | Prover.TProd (a, b) ->
      TAnd (prover_typ_to_ast_typ a, prover_typ_to_ast_typ b)
  | Prover.TSum (a, b) ->
      TOr (prover_typ_to_ast_typ a, prover_typ_to_ast_typ b)
  | Prover.TUnit -> TTop
  | Prover.TVoid -> TBot
  | Prover.TForall (v, t) ->
      TForall (v, prover_typ_to_ast_typ t)

(* 2. Prover.expr -> Ast.expr *)
let rec prover_expr_to_ast_expr : Prover.expr -> Ast.expr = function
  | Prover.Var x -> EVar x
  | Prover.Lam (x, t, body) ->
      EImplyIntro (x, prover_typ_to_ast_typ t, prover_expr_to_ast_expr body)
  | Prover.App (f, a) ->
      EImplyElim (prover_expr_to_ast_expr f, prover_expr_to_ast_expr a)
  | Prover.Pair (e1, e2) ->
      EAndIntro (prover_expr_to_ast_expr e1, prover_expr_to_ast_expr e2)
  | Prover.Fst e ->
      EAndElimLeft (prover_expr_to_ast_expr e)
  | Prover.Snd e ->
      EAndElimRight (prover_expr_to_ast_expr e)
  | Prover.Inl (e, t) ->
      EOrIntroLeft (prover_expr_to_ast_expr e, prover_typ_to_ast_typ t)
  | Prover.Inr (e, t) ->
      EOrIntroRight (prover_typ_to_ast_typ t, prover_expr_to_ast_expr e)
  | Prover.Case (c, (x, e1), (y, e2)) ->
      EOrElim (prover_expr_to_ast_expr c,
               (x, prover_expr_to_ast_expr e1),
               (y, prover_expr_to_ast_expr e2))
  | Prover.Unit -> ETopIntro
  | Prover.Abort (e, t) ->
      EBottomElim (prover_expr_to_ast_expr e, prover_typ_to_ast_typ t)
  | Prover.Let (x, t, e1, e2) ->
      ELet (x, prover_typ_to_ast_typ t,
            prover_expr_to_ast_expr e1,
            prover_expr_to_ast_expr e2)

(* 3. Convert a single prover_definition to surface definition *)
let convert_prover_definition (def : Prover.prover_definition) : Ast.definition =
  let params = List.map (fun (x, t) -> (x, prover_typ_to_ast_typ t)) def.params in
  let return_type = prover_typ_to_ast_typ def.return_type in
  let body = prover_expr_to_ast_expr def.body in
  { def_name = def.name; def_params = params; def_return = return_type; def_body = body }

(* 4. Convert entire list into program *)
let ast_of_prover_defs (defs : Prover.prover_definition list) : Ast.program =
  let definitions = List.map convert_prover_definition defs in
  { definitions }

let ast_to_string (ast : Ast.program) : string =
  ast |> sexp_of_program |> Sexplib.Sexp.to_string_hum
