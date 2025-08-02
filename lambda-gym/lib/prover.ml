(*--------------------------------------------------------------------*
   prover.ml  -  Hindley-Milner type theory.
   intuitionistic, prenex‑rank‑1, second‑order propositional logic with
   sums (disjunction), products (conjunction), unit (true/top), void (false/bottom) and implication.
 *--------------------------------------------------------------------*)

open Sexplib.Std
open Printf
[@@@ocamlformat "disable"]

(*────────────────────────── Types (propositions) ────────────────────*)

type typ =
  | TVar  of string             (** type variable α,β,…               *)
  | TAtom of string             (** ground atom  P,Q,…                *)
  | TArrow of typ * typ         (** A → B                             *)
  | TProd  of typ * typ         (** A ∧ B                             *)
  | TSum   of typ * typ         (** A ∨ B                             *)
  | TUnit                       (** ⊤                                 *)
  | TVoid                       (** ⊥   (uninhabitable)               *)
  | TForall of string * typ     (** ∀α. τ                             *)

let rec pp_typ = function
  | TVar a        -> a
  | TAtom p       -> p
  | TArrow (a,b)  -> sprintf "(%s → %s)" (pp_typ a) (pp_typ b)
  | TProd  (a,b)  -> sprintf "(%s ∧ %s)" (pp_typ a) (pp_typ b)
  | TSum   (a,b)  -> sprintf "(%s ∨ %s)" (pp_typ a) (pp_typ b)
  | TUnit         -> "⊤"
  | TVoid         -> "⊥"
  | TForall(a,t)  -> sprintf "∀%s. %s" a (pp_typ t)

(*──────────────────── Typing environment & helpers ──────────────────*)

type env = (string * typ) list

let rec lookup (gamma : env) (x : string) =
  match gamma with
  | [] -> None
  | (y,t)::rest -> if x = y then Some t else lookup rest x

exception Type_error of string
let type_error fmt = ksprintf (fun s -> raise (Type_error s)) fmt

(*────────────────── Helper modules and functions ─────────────────────*)

module StringSet = Set.Make(String)

(* Compute free type variables in a type *)
let rec free_vars = function
  | TVar a -> StringSet.singleton a
  | TArrow (u,v) | TProd (u,v) | TSum (u,v) -> 
      StringSet.union (free_vars u) (free_vars v)
  | TForall(a,t) -> StringSet.remove a (free_vars t)
  | TAtom _ | TUnit | TVoid -> StringSet.empty

(* Generate a fresh variable name based on a given name *)
let fresh_var_counter = ref 0
let fresh_var_name base =
  incr fresh_var_counter;
  sprintf "%s_%d" base !fresh_var_counter

(* Rename a type variable throughout a type *)
let rec rename_var old_name new_name = function
  | TVar a when a = old_name -> TVar new_name
  | TVar a -> TVar a
  | TArrow (u,v) -> TArrow (rename_var old_name new_name u, 
                            rename_var old_name new_name v)
  | TProd (u,v) -> TProd (rename_var old_name new_name u, 
                          rename_var old_name new_name v)
  | TSum (u,v) -> TSum (rename_var old_name new_name u, 
                        rename_var old_name new_name v)
  | TForall(a,t) when a = old_name -> TForall(a,t)  (* Don't rename bound var *)
  | TForall(a,t) -> TForall(a, rename_var old_name new_name t)
  | t -> t

(*──────────────── Substitutions & unification (Robinson) ────────────*)

type subst = (string * typ) list            (* α ↦ τ *)

(* Apply substitution with capture-avoiding for forall *)
let rec apply_subst t s =
  match t with
  | TVar a ->
      (match List.assoc_opt a s with
       | Some t' -> apply_subst t' s  (* Continue to fixpoint *)
       | None    -> TVar a)
  | TArrow (u,v) -> TArrow (apply_subst u s, apply_subst v s)
  | TProd  (u,v) -> TProd  (apply_subst u s, apply_subst v s)
  | TSum   (u,v) -> TSum   (apply_subst u s, apply_subst v s)
  | TForall(a,t) -> 
      (* Compute free variables in all substitution targets *)
      let fvs_in_subst = 
        List.fold_left (fun acc (_,ty) -> 
          StringSet.union acc (free_vars ty)) 
        StringSet.empty s in
      
      if StringSet.mem a fvs_in_subst then
        (* Need to rename to avoid capture *)
        let a' = fresh_var_name a in
        let t' = rename_var a a' t in
        TForall(a', apply_subst t' s)
      else
        (* Safe to proceed, but remove 'a' from substitution domain *)
        let s' = List.filter (fun (x,_) -> x <> a) s in
        TForall(a, apply_subst t s')
  | TAtom _ | TUnit | TVoid -> t

exception Unify_error of string

let rec occurs a t s =
  match apply_subst t s with
  | TVar b           -> a = b
  | TArrow (u,v)
  | TProd  (u,v)
  | TSum   (u,v)     -> occurs a u s || occurs a v s
  | TForall(_,t)     -> occurs a t s
  | _                -> false

let rec unify t1 t2 s =
  let t1 = apply_subst t1 s
  and t2 = apply_subst t2 s in
  match t1, t2 with
  | _ when t1 = t2 -> s
  | TVar a, _ ->
      if occurs a t2 s then raise (Unify_error "cycle")
      else (a,t2)::s
  | _, TVar a -> unify (TVar a) t1 s
  | TArrow (u1,v1), TArrow (u2,v2)
  | TProd  (u1,v1), TProd  (u2,v2)
  | TSum   (u1,v1), TSum   (u2,v2) ->
      let s' = unify u1 u2 s in
      unify (apply_subst v1 s') (apply_subst v2 s') s'
  | TUnit, TUnit
  | TVoid, TVoid -> s
  (* | TForall(a1,t1), TForall(a2,t2) ->
      (* Alpha-equivalence: rename a2 to a1 in t2 if different *)
      let t2' = if a1 = a2 then t2 else rename_var a2 a1 t2 in
      unify t1 t2' s *)
  | TForall(a1,t1), TForall(a2,t2) ->
      (* Alpha‑equivalence by renaming both binders to a fresh name *)
      let z  = fresh_var_name "z" in
      let t1' = rename_var a1 z t1
      and t2' = rename_var a2 z t2 in
      unify t1' t2' s

  | _ ->
      raise (Unify_error
               (sprintf "cannot unify %s with %s" (pp_typ t1) (pp_typ t2)))

let unify_or_error t1 t2 =
  try unify t1 t2 []
  with Unify_error msg ->
       type_error "Type mismatch: %s" msg

(*──────────────── Freshening of type‑schemes ────────────────────────*)

let counter = ref 0
let fresh_tvar () = incr counter; TVar (sprintf "'a%d" !counter)

let fresh_instance t =
  let tbl = Hashtbl.create 8 in
  let rec go = function
    | TVar a ->
        (match Hashtbl.find_opt tbl a with
         | Some t' -> t'
         | None    ->
             let v = fresh_tvar () in
             Hashtbl.add tbl a v; v)
    | TArrow (u,v) -> TArrow (go u, go v)
    | TProd  (u,v) -> TProd  (go u, go v)
    | TSum   (u,v) -> TSum   (go u, go v)
    | TForall(a,t) -> 
        let v = fresh_tvar () in
        Hashtbl.add tbl a v;
        go t
    | t            -> t
  in go t

(*──────────────────────── Terms (proof objects) ─────────────────────*)

type expr =
  | Var   of string
  | Lam   of string * typ * expr
  | App   of expr  * expr
  | Let   of string * typ * expr * expr  (* let x : τ = e₁ in e₂ *)
  | Pair  of expr  * expr
  | Fst   of expr
  | Snd   of expr
  | Inl   of expr * typ
  | Inr   of expr * typ
  | Case  of expr * (string * expr) * (string * expr)
  | Unit
  | Abort of expr * typ

let rec pp_expr = function
  | Var x                 -> x
  | Lam (x,t,e)           -> sprintf "λ%s:%s. %s" x (pp_typ t) (pp_expr e)
  | App (e1,e2)           -> sprintf "(%s %s)" (pp_expr e1) (pp_expr e2)
  | Let (x,t,e1,e2)       -> sprintf "let %s : %s = %s in %s" x (pp_typ t) (pp_expr e1) (pp_expr e2)
  | Pair (e1,e2)          -> sprintf "(%s,%s)" (pp_expr e1) (pp_expr e2)
  | Fst e                 -> sprintf "fst %s" (pp_expr e)
  | Snd e                 -> sprintf "snd %s" (pp_expr e)
  | Inl (e,_)             -> sprintf "inl %s" (pp_expr e)
  | Inr (e,_)             -> sprintf "inr %s" (pp_expr e)
  | Case (c,(x,e1),(y,e2))-> sprintf "case %s of inl %s ⇒ %s | inr %s ⇒ %s"
                               (pp_expr c) x (pp_expr e1) y (pp_expr e2)
  | Unit                  -> "()"
  | Abort (e,_)           -> sprintf "abort %s" (pp_expr e)

(*────────────────────────── Type checker ────────────────────────────*)

let rec well_formed_type = function
  | TVar _ | TAtom _ | TUnit | TVoid -> true
  | TArrow (a,b) | TProd (a,b) | TSum (a,b) ->
      well_formed_type a && well_formed_type b
  | TForall(_,t) -> well_formed_type t

let rec type_check gamma e =
  match e with
  | Var x ->
      (match lookup gamma x with
       | Some (TForall _ as t) -> fresh_instance t
       | Some t -> t
       | None   -> type_error "Unbound variable %s" x)

  | Lam (x,t_x,body) ->
      if not (well_formed_type t_x) then
        type_error "Ill‑formed type annotation %s" (pp_typ t_x);
      let t_body = type_check ((x,t_x)::gamma) body in
      TArrow (t_x, t_body)

  | App (e1,e2) ->
      let t_fun = type_check gamma e1 in
      let t_arg = type_check gamma e2 in
      (match t_fun with
       | TArrow (dom,codom) ->
           let sigma = unify_or_error dom t_arg in
           apply_subst codom sigma
       | t -> type_error "Attempt to apply non‑function of type %s" (pp_typ t))

  | Let (x, t_annot, e1, e2) ->
      if not (well_formed_type t_annot) then
        type_error "Ill‑formed type annotation %s" (pp_typ t_annot);
      
      (* Type check e1 *)
      let t_e1 = type_check gamma e1 in
      
      (* For polymorphic annotations, check against the monomorphic instance *)
      let t_check = match t_annot with
        | TForall _ -> fresh_instance t_annot
        | t -> t
      in
      
      (* Verify e1 has the expected type *)
      let _ = unify_or_error t_check t_e1 in
      
      (* Add polymorphic binding and check body *)
      type_check ((x, t_annot) :: gamma) e2

  | Pair (e1,e2) -> TProd (type_check gamma e1, type_check gamma e2)

  | Fst e ->
      (match type_check gamma e with
       | TProd (t,_) -> t
       | t -> type_error "fst expects a pair, got %s" (pp_typ t))

  | Snd e ->
      (match type_check gamma e with
       | TProd (_,t) -> t
       | t -> type_error "snd expects a pair, got %s" (pp_typ t))

  | Inl (e,sum) ->
      if not (well_formed_type sum) then
        type_error "Ill‑formed sum type annotation %s" (pp_typ sum);
      (match sum with
       | TSum (l,_) ->
           let sigma = unify_or_error l (type_check gamma e) in
           apply_subst sum sigma
       | _ -> type_error "inl annotation must be a sum")

  | Inr (e,sum) ->
      if not (well_formed_type sum) then
        type_error "Ill‑formed sum type annotation %s" (pp_typ sum);
      (match sum with
       | TSum (_,r) ->
           let sigma = unify_or_error r (type_check gamma e) in
           apply_subst sum sigma
       | _ -> type_error "inr annotation must be a sum")

  | Case (c,(x,e1),(y,e2)) ->
      (match type_check gamma c with
       | TSum (l,r) ->
           let t1 = type_check ((x,l)::gamma) e1 in
           let t2 = type_check ((y,r)::gamma) e2 in
           let sigma = unify_or_error t1 t2 in
           apply_subst t1 sigma
       | t -> type_error "case expects a sum, got %s" (pp_typ t))

  | Unit -> TUnit

  | Abort _ ->
    type_error "Abort (⊥‑elimination) is not permitted in this kernel"

(*──────────────────── Polymorphic combinator library ───────────────*)

module Library = struct
  let id_name = "id"
  let id_type = TForall("A", TArrow (TVar "A", TVar "A"))
  
  let mp_name = "mp"  
  let mp_type = TForall("A", TForall("B", 
                  TArrow (TArrow (TVar "A", TVar "B"), 
                         TArrow (TVar "A", TVar "B"))))
  
  let comp_name = "comp"
  let comp_type = TForall("A", TForall("B", TForall("C",
                    TArrow (TArrow (TVar "A", TVar "B"),
                           TArrow (TArrow (TVar "B", TVar "C"),
                                  TArrow (TVar "A", TVar "C"))))))
  
  let const_name = "const"
  let const_type = TForall("A", TForall("B", 
                     TArrow (TVar "A", TArrow (TVar "B", TVar "A"))))
  
  let pair_intro_name = "pair_intro"
  let pair_intro_type = TForall("A", TForall("B",
                          TArrow (TVar "A", TArrow (TVar "B", TProd (TVar "A", TVar "B")))))
  
  let pair_elim_left_name = "pair_elim_left"
  let pair_elim_left_type = TForall("A", TForall("B",
                              TArrow (TProd (TVar "A", TVar "B"), TVar "A")))
  
  let pair_elim_right_name = "pair_elim_right"
  let pair_elim_right_type = TForall("A", TForall("B",
                               TArrow (TProd (TVar "A", TVar "B"), TVar "B")))
  
  let unit_intro_name = "unit_intro"
  let unit_intro_type = TUnit
  
  let env : env =
    [ id_name, id_type
    ; mp_name, mp_type
    ; comp_name, comp_type
    ; const_name, const_type
    ; pair_intro_name, pair_intro_type
    ; pair_elim_left_name, pair_elim_left_type
    ; pair_elim_right_name, pair_elim_right_type
    ; unit_intro_name, unit_intro_type
    ]
end

(*────────────────────── Proof enumeration ────────────────────────────*)

module Generator = struct
  type goal = typ
  type node = { term:expr; term_ty:typ; size:int; term_string:string }

  let rec size_of_expr = function
    | Var _ -> 1
    | Lam(_,_,e) -> 1 + size_of_expr e
    | App(e1,e2) -> 1 + size_of_expr e1 + size_of_expr e2
    | Let(_,_,e1,e2) -> 1 + size_of_expr e1 + size_of_expr e2
    | Pair(e1,e2)-> 1 + size_of_expr e1 + size_of_expr e2
    | Fst e | Snd e -> 1 + size_of_expr e
    | Inl(e,_)|Inr(e,_) -> 1 + size_of_expr e
    | Case(c,(_,e1),(_,e2))->
        1 + size_of_expr c + size_of_expr e1 + size_of_expr e2
    | Unit -> 1
    | Abort(e,_) -> 1 + size_of_expr e

  (* Ground atoms for the generator *)
  let atom_p = TAtom "P"
  let atom_q = TAtom "Q"
  let atom_r = TAtom "R"

  (* Generate all well-typed terms by composing library primitives *)
  (* N.B. I should probably just make this find a single well-typed term for speed,
      since the point is type inhabitation,
      not enumerating every possible proof *)
  let generate_all_terms ?(max_size=5) () =
    let module S = Set.Make(String) in
    let seen   = ref S.empty in
    let results= ref [] in
    let q      = Queue.create () in

    (* Start with library primitives *)
    List.iter (fun (n,ty) ->
      Queue.push {term=Var n; term_ty=ty; size=1; term_string=n} q;
      seen := S.add n !seen) Library.env;

    (* Add unit constructor *)
    Queue.push {term=Unit; term_ty=TUnit; size=1; term_string="()"} q;

    let try_add t =
      try
        let ty = type_check Library.env t in
        let sz = size_of_expr t in
        let code = pp_expr t in
        if sz <= max_size && not (S.mem code !seen) then begin
          Queue.push {term=t; term_ty=ty; size=sz; term_string=code} q;
          seen := S.add code !seen;
          results := (t,ty)::!results
        end
      with Type_error _ -> () in

    while not (Queue.is_empty q) do
      let cur = Queue.pop q in
      
      (* Application: compose library functions *)
      Queue.iter (fun other ->
        if cur.size + other.size + 1 <= max_size then begin
          try_add (App(cur.term,other.term));
          try_add (App(other.term,cur.term))
        end) q;
      
      (* Lambda abstraction with ground atoms *)
      if cur.size + 2 <= max_size then begin
        let v = sprintf "x%d" (S.cardinal !seen) in
        List.iter (fun atom ->
          try_add (Lam(v, atom, cur.term))
        ) [atom_p; atom_q; atom_r]
      end;
      
      (* Let bindings for discovered lemmas *)
      if cur.size + 3 <= max_size then begin
        Queue.iter (fun other ->
          if cur.size + other.size + 3 <= max_size then begin
            let lemma_name = sprintf "lemma%d" (S.cardinal !seen) in
            (* Monomorphic let *)
            try_add (Let(lemma_name, cur.term_ty, cur.term, other.term));
            
            (* Try to create polymorphic versions for simple types *)
            match cur.term_ty with
            | TArrow(TAtom _, TAtom _) ->
                let poly_type = TForall("X", TArrow(TVar "X", TVar "X")) in
                try_add (Let(lemma_name, poly_type, cur.term, other.term))
            | _ -> ()
          end) q
      end;
      
      (* Pairing *)
      Queue.iter (fun other ->
        if cur.size + other.size + 1 <= max_size then
          try_add (Pair(cur.term,other.term))) q;
      
      (* Projections *)
      (match cur.term_ty with
       | TProd _ -> 
           try_add (Fst cur.term); 
           try_add (Snd cur.term)
       | _ -> ());
      
      (* Sum injections *)
      if cur.size + 2 <= max_size then begin
        List.iter (fun atom ->
          try_add (Inl(cur.term, TSum(cur.term_ty, atom)));
          try_add (Inr(cur.term, TSum(atom, cur.term_ty)))
        ) [atom_p; atom_q; atom_r]
      end;
      
      (* Case analysis - only for sum types *)
      (match cur.term_ty with
       | TSum(_,_) ->
           Queue.iter (fun left_case ->
             Queue.iter (fun right_case ->
               if cur.size + left_case.size + right_case.size + 3 <= max_size then begin
                 let xl = sprintf "xl%d" (S.cardinal !seen) in
                 let xr = sprintf "xr%d" (S.cardinal !seen) in
                 try_add (Case(cur.term, (xl,left_case.term), (xr,right_case.term)))
               end
             ) q
           ) q
       | _ -> ());
      
      (* Ex falso *)
      (match cur.term_ty with
       | TVoid when cur.size + 2 <= max_size ->
           List.iter (fun atom ->
             try_add (Abort(cur.term, atom));
           ) [atom_p; atom_q; atom_r; TUnit; TProd(atom_p,atom_q)]
       | _ -> ())
    done;
    List.rev !results

  let find_proofs_of_type ?(max_size=5) goal =
    generate_all_terms ~max_size ()
    |> List.filter_map (fun (term, ty_scheme) ->
         (* 1) instantiate any ∀A.τ to a fresh monotype *)
         let ty_inst = match ty_scheme with
           | TForall _ -> fresh_instance ty_scheme
           | _         -> ty_scheme
         in
         (* 2) try to unify that instantiation with the monomorphic goal *)
         try
           let _subst = unify_or_error ty_inst goal in
           Some term
         with Type_error _ ->
           None)
end

(*────────────────────── Check all lemmas (assuming topologically sorted) ────────────────────────────*)
type prover_definition = {
  name : string;
  params : (string * typ) list;
  return_type : typ;
  body : expr;
}
module LibraryChecker = struct
  let check_definitions (definitions : prover_definition list) : (env, string) result =
    try
      let env = ref Library.env in
      
      List.iter (fun def ->
        (* For a definition with parameters, we need to construct a function type *)
        let function_type = 
          List.fold_right 
            (fun (_, param_type) acc -> TArrow (param_type, acc))
            def.params
            def.return_type
        in
        
        (* Construct the function body by wrapping in lambdas for each parameter *)
        let function_body = 
          List.fold_right
            (fun (param_name, param_type) acc -> Lam (param_name, param_type, acc))
            def.params
            def.body
        in
        
        (* Type check the complete function *)
        let inferred_type = type_check !env function_body in
        let _ = unify_or_error inferred_type function_type in
        
        (* Add the function to the environment *)
        env := (def.name, function_type) :: !env
      ) definitions;
      
      Ok !env
      
    with Type_error msg -> Error msg
end