from ctypes import CDLL, c_char_p, c_int
import os

# The absolute path to the shared library
so_path = os.path.abspath("bin/hello_ffi.so")
lib = CDLL(so_path)

# Set argument and return types
lib.say_hello_c.argtypes = [c_char_p, c_int]
lib.say_hello_c.restype = c_char_p

# Call the function
try:
    result = lib.say_hello_c(b"Rex", 1)
    print(result.decode('utf-8'))
    print(type(result)) # Should be <class 'bytes'>
except Exception as e:
    print("Call failed:", e)