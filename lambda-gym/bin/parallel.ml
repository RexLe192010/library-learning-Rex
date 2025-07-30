open Domainslib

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

(* Python interface for parallel_hello *)
let py_parallel_hello () =
  parallel_hello ()

(* Register the setup and teardown functions with Python *)
let () = Callback.register "py_setup_pool" setup_pool
let () = Callback.register "py_teardown_pool" teardown_pool
(* Register the function with Python *)
let () = Callback.register "py_parallel_hello" py_parallel_hello