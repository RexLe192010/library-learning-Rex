# Lambda Gym
## Main.ml compilation
dune build

dune exec bin/main.exe

## Hello-World FFI (without parallel) compilation
dune clean

gcc -I$(ocamlc -where) -fPIC -c -o bin/hello_stubs.o bin/hello_stubs.c

ocamlopt -runtime-variant _pic -output-obj -o bin/hello_ml.o bin/hello.ml

gcc -shared -o bin/hello_ffi.so bin/hello_ml.o bin/hello_stubs.o $(ocamlc -where)/libasmrun_pic.a -lm -ldl

nm -D bin/hello_ffi.so | grep say_hello_c

python3 py/test_hello.py

## Hello-World FFI (parallel with input) compilation
dune clean

gcc -I$(ocamlc -where) -fPIC -c -o bin/parallel_stubs.o bin/parallel_stubs.c

ocamlfind ocamlopt -package domainslib -linkpkg -runtime-variant _pic -output-obj -o bin/parallel_ml.o bin/parallel.ml

gcc -shared -o bin/parallel_ffi.so \
  bin/parallel_ml.o bin/parallel_stubs.o \
  $(ocamlc -where)/libasmrun_pic.a \
  $(ocamlc -where)/libunix.a \
  $(ocamlc -where)/libthreads.a \
  -lm -ldl

python3 py/test_parallel.py


## Parallel type-checker FFI compilation
cd lambda-gym

dune clean

gcc -I$(ocamlc -where) -fPIC -c -o bin/parallel_stubs.o bin/parallel_stubs.c

cd lib
ocamlfind ocamlopt -package sexplib,sexplib0,ppx_sexp_conv -linkpkg -c ast.ml
ocamlfind ocamlopt -package sexplib,sexplib0,ppx_sexp_conv -linkpkg -c parser.ml
ocamlfind ocamlopt -package sexplib,sexplib0,ppx_sexp_conv -linkpkg -c prover.ml
cd ..

ocamlfind ocamlopt -package domainslib,sexplib,sexplib0,ppx_sexp_conv -I lib -linkpkg -runtime-variant _pic -output-obj \
  -o bin/parallel_ml.o \
  lib/ast.cmx lib/parser.cmx lib/prover.cmx bin/parallel.ml

gcc -shared -o bin/parallel_ffi.so \
  bin/parallel_ml.o bin/parallel_stubs.o \
  $(ocamlc -where)/libasmrun_pic.a \
  $(ocamlc -where)/libunix.a \
  $(ocamlc -where)/libthreads.a \
  -lm -ldl

python3 py/lambdaGym.py