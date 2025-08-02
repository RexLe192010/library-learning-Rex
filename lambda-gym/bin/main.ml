(*--------------------------------------------------------------------*
   main.ml  - Demo driver for the HM prover
 *--------------------------------------------------------------------*)

open Printf
open Lambda_gym.Ast
open Lambda_gym.Parser
open Lambda_gym.Prover

(* 1 — Construct a tiny "program" AST in code *)
let swap : definition =
  {
    def_name = "swap";
    def_params = [("p", TAnd (TAtom "P", TAtom "Q"))];
    def_return = TAnd (TAtom "Q", TAtom "P");
    def_body =
      (* (snd p, fst p) *)
      EAndIntro (
        EAndElimRight (EVar "p"),  (* Q *)
        EAndElimLeft  (EVar "p")   (* P *)
      );
  }

let ast : program =
  {
    definitions = [swap];
  }

let () =
  (* Pretty‑print its s‑expression representation *)
  let sexp_str = ast_to_string ast in
  printf ">>> Generated example S‑exp:\n%s\n\n" sexp_str;

  (* 2 — Parse that same string back *)
  match parse_program sexp_str with
  | Error ex ->
      prerr_endline ("❌ Parse error: " ^ Printexc.to_string ex);
      exit 1
  | Ok prog ->
      printf "✅ Parsed back to AST: %s\n\n" (ast_to_string (ast_of_prover_defs prog));

      (* 3 — Exercise the STLC theorem prover *)
      print_endline "STLC Theorem Prover – Exhaustive Search";
      print_endline "========================================\n";

      (* Generate all well‑typed terms up to size 4 *)
      let all_terms = Generator.generate_all_terms ~max_size:4 () in
      printf "Found %d well‑typed terms up to size 4:\n\n"
        (List.length all_terms);

      (* Group terms by their type for nicer printing *)
      let module TypeMap = Map.Make (String) in
      let by_type =
        List.fold_left
          (fun acc (term, ty) ->
             let ty_str  = pp_typ ty in
             let current = try TypeMap.find ty_str acc with Not_found -> [] in
             TypeMap.add ty_str ((term, ty) :: current) acc)
          TypeMap.empty
          all_terms
      in
      TypeMap.iter
        (fun ty_str terms ->
           printf "Type: %s\n" ty_str;
           printf "─────────────────────────────\n";
           List.iter
             (fun (term, _) -> printf "  %s\n" (pp_expr term))
             (List.rev terms);
           printf "\n")
        by_type;

      (* 4 - Demonstrate proof search for two goals          *)
      (* 4.a) Monomorphic goal Prop → Prop (works as before) *)
      printf "Example 1: Proofs of (Prop → Prop)\n";
      printf "──────────────────────────────────\n";
      let goal1  = TArrow (TAtom "P", TAtom "P") in
      let proofs1 = Generator.find_proofs_of_type ~max_size:5 goal1 in
      List.iter (fun p -> printf "  %s\n" (pp_expr p)) proofs1;
      printf "\n";

      (* 4.b) Truly polymorphic goal ∀A.A → A              *)
      printf "Example 2: Proofs of (∀A.A → A)\n";
      printf "──────────────────────────────────\n";
      let alpha   = TVar "A" in
      let goal2   = TArrow (alpha, alpha) in
      let proofs2 = Generator.find_proofs_of_type ~max_size:5 goal2 in
      List.iter (fun p -> printf "  %s\n" (pp_expr p)) proofs2;

      (* Example that would fail without the variable capture fix *)
      let test_type = TForall("a", TArrow(TVar "a", TVar "b")) in
      let subst     = [("b", TVar "a")] in
      let result    = apply_subst test_type subst in
      (* use pp_typ to convert the typ into a string *)
      printf "%s\n" (pp_typ result);

      let test_type = TForall("a", TArrow(TVar "a", TVar "b")) in
      let proofs2 = Generator.find_proofs_of_type ~max_size:5 test_type in
      List.iter (fun p -> printf "  %s\n" (pp_expr p)) proofs2;
