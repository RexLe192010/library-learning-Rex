#include <caml/mlvalues.h>
#include <caml/callback.h>
#include <caml/alloc.h>
#include <string.h>

__attribute__((constructor))
static void init_ocaml_runtime(void) {
    static char *argv[] = { "parallel_ffi.so", NULL };
    caml_startup(argv);
}

// setup_pool_c function to initialize the thread pool
__attribute__((visibility("default")))
void py_setup_pool_c(int n) {
    static const value *func = NULL;
    if (func == NULL) {
        func = caml_named_value("py_setup_pool");
    }
    if (func == NULL) return;
    caml_callback(*func, Val_int(n));
}

// teardown_pool_c function to clean up the thread pool
__attribute__((visibility("default")))
void py_teardown_pool_c(void) {
    static const value *func = NULL;
    if (func == NULL) {
        func = caml_named_value("py_teardown_pool");
    }
    if (func == NULL) return;
    caml_callback(*func, Val_unit);
}

__attribute__((visibility("default")))
const char* py_parallel_hello_c(const char* dummy) {
    static const value *func = NULL;
    if (func == NULL) {
        func = caml_named_value("py_parallel_hello");
    }
    if (func == NULL) return "OCaml function not found";
    CAMLparam0();
    CAMLlocal1(arg1);
    arg1 = caml_copy_string(dummy); // dummy can be any string, here we use an empty one
    value result = caml_callback(*func, arg1);
    CAMLreturnT(const char*, String_val(result));
}

__attribute__((visibility("default")))
const char* py_type_check_c(const char* expr_str) {
    static const value *func = NULL;
    if (func == NULL) {
        func = caml_named_value("py_type_check");
    }
    if (func == NULL) return "OCaml function not found";
    CAMLparam0();
    CAMLlocal1(arg1);
    arg1 = caml_copy_string(expr_str);
    value result = caml_callback(*func, arg1);
    CAMLreturnT(const char*, String_val(result));
}

__attribute__((visibility("default")))
const char* py_parallel_type_check_c(const char* expr_strings) {
    static const value *func = NULL;
    if (func == NULL) {
        func = caml_named_value("py_parallel_type_check");
    }
    if (func == NULL) return "OCaml function not found";
    CAMLparam0();
    CAMLlocal1(arg1);
    arg1 = caml_copy_string(expr_strings);
    value result = caml_callback(*func, arg1);
    CAMLreturnT(const char*, String_val(result));
}