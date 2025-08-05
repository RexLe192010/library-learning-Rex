#include <caml/mlvalues.h>
#include <caml/callback.h>
#include <caml/alloc.h> // For caml_copy_string
#include <string.h>

__attribute__((constructor))
static void init_ocaml_runtime(void) {
    static char *argv[] = { "hello_ffi.so", NULL };
    caml_startup(argv);
}

__attribute__((visibility("default")))
const char* say_hello_c(const char* name, int isMale) {
    static const value *func = NULL;
    if (func == NULL) {
        func = caml_named_value("say_hello");
    }
    if (func == NULL) return "OCaml function not found";
    CAMLparam0();
    CAMLlocal2(arg1, arg2);
    arg1 = caml_copy_string(name);
    arg2 = Val_bool(isMale); // Convert isMale to OCaml boolean
    value result = caml_callback2(*func, arg1, arg2);
    // value result = caml_callback(*func, Val_unit);
    CAMLreturnT(const char*, String_val(result));
    // return String_val(result);
}