open Sexplib
open Ast          (* Your AST module *)

let parse_program (s : string) : (program, exn) result =
  try Ok (s |> Sexp.of_string |> program_of_sexp)
  with exn -> Error exn
