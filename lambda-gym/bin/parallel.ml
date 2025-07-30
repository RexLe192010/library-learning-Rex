open Domainslib
open Prover

let pool : Task.pool option ref = ref None

let setup_pool n = 
  match !pool with
  | Some _ -> () (* Pool already set up *)
  | None -> pool := Some (Task.setup_pool ~num_domains:n ())

let teardown_pool () =
  match !pool with
  | Some p -> Task.teardown_pool p; pool := None
  | None -> () (* No pool to tear down *)

(* Hello function to simulate typechecker, which returns a message and a float reward *)
let hello (name : string) (is_male : bool) : string * float =
  let gender = if is_male then "Mr." else "Ms." in
  let message = "Hello, " ^ gender ^ " " ^ name in
  (* Printing message will also appear in the Python console *)
  (* Printf.printf "Hello, %s %s!\n%!" gender name; *)
  let reward = if is_male then 1.0 else 0.5 in
  (message, reward)

let parallel_hello () = 
  (* The old version leads to domain setup overhead when calling parallel_hello *)
  (* let pool = Domainslib.Task.setup_pool ~num_domains:4 () in
  let say_hello i = 
    let name = Printf.sprintf "Domain %d" i in
    let isMale = (i mod 2 = 0) in
    let result = hello name isMale in
    Printf.printf "Result from %s: %s\n%!" name result
  in
  Task.run pool (fun () ->
    Task.parallel_for pool ~start:0 ~finish:10 ~body:say_hello);
  Task.teardown_pool pool *)

  (* Use the global pool if it has been set up *)
  match !pool with
  | None -> failwith "Pool not initialized"
  | Some p ->
      let results = Array.make 11 "" in
      let say_hello i =
        let name = Printf.sprintf "Domain %d" i in
        let is_male = (i mod 2 = 0) in
        let message, reward = hello name is_male in
        results.(i) <- Printf.sprintf "(%s, %.1f)" message reward
      in
      Task.run p (fun () ->
        Task.parallel_for p ~start:0 ~finish:10 ~body:say_hello);
      String.concat ";" (Array.to_list results)

(* Type checker wrapper that takes a string and returns error message + reward *)
let type_check_string (expr_str : string) : string * float =
  try
    (* Parse the expresssion string to AST *)
    let expr_trimmed = String.trim expr_str in
    let expr = (
      match expr_trimmed with
      | "" -> failwith "Empty expression"
      | "unit" -> Unit
      | "id" -> Var "id"
      | s when String.for_all (function 'a'..'z' | 'A'..'Z' | '0'..'9' | '_' -> true | _ -> false) s ->
          Var s
      | _ -> failwith ("Cannot parse: " ^ expr_trimmed)
    ) in

    (* Type check the expression *)
    let result_type = type_check Library.env expr in
    let type_str = pp_typ result_type in
    ("SUCCESS: " ^ expr_str ^ " : " ^ type_str, 1.0)
  with
  | Type_error msg ->
      ("TYPE_ERROR: " ^ msg, 0.0)
  | Failure msg ->
      ("PARSE_ERROR: " ^ msg, 0.0)
  | _ ->
      ("UNKNOWN_ERROR", 0.0)


(* Parallel type checker that processes a batch of expression strings *)
let parallel_type_check (expr_list : string list) : string =
  match !pool with
  | None -> failwith "Pool not initialized"
  | Some p ->
      let expr_array = Array.of_list expr_list in
      let results = Array.make (Array.length expr_array) "" in
      
      let check_expr i =
        let expr_str = expr_array.(i) in
        let message, reward = type_check_string expr_str in
        results.(i) <- Printf.sprintf "{\"expr\": \"%s\", \"message\": \"%s\", \"reward\": %.1f, \"index\": %d}" 
                         expr_str message reward i
      in
      
      Task.run p (fun () ->
        Task.parallel_for p ~start:0 ~finish:(Array.length expr_array - 1) ~body:check_expr);
      
      (* Format as detailed JSON-like structure *)
      let formatted_results = String.concat ",\n  " (Array.to_list results) in
      Printf.sprintf "{\n  \"batch_size\": %d,\n  \"results\": [\n  %s\n  ]\n}" 
        (Array.length expr_array) formatted_results

(* Python interface for single type checker *)
let py_type_check (expr_str : string) : string =
  let message, reward = type_check_string expr_str in
  Printf.sprintf "(%s, %.1f)" message reward

(* Python interface for parallel type checker *)
let py_parallel_type_check (expr_strings : string) : string =
  (* Parse the input string as a simple comma-separated list *)
  let expr_list = String.split_on_char ',' expr_strings 
                  |> List.map String.trim 
                  |> List.filter (fun s -> s <> "") in
  parallel_type_check expr_list

(* Python interface for parallel_hello *)
let py_parallel_hello () =
  parallel_hello ()

(* Register the setup and teardown functions with Python *)
let () = Callback.register "py_setup_pool" setup_pool
let () = Callback.register "py_teardown_pool" teardown_pool
(* Register the function with Python *)
let () = Callback.register "py_parallel_hello" py_parallel_hello
(* Register the type checker functions *)
let () = Callback.register "py_type_check" py_type_check
let () = Callback.register "py_parallel_type_check" py_parallel_type_check