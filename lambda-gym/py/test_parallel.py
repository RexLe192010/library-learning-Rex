from ctypes import CDLL, c_char_p, c_int
import os

# The absolute path to the shared library
so_path = os.path.abspath("bin/parallel_ffi.so")
lib = CDLL(so_path)

# Set argument and return types
lib.py_setup_pool_c.argtypes = [c_int]
lib.py_setup_pool_c.restype = None
lib.py_teardown_pool_c.argtypes = []
lib.py_teardown_pool_c.restype = None
lib.py_parallel_hello_c.argtypes = [c_char_p]
lib.py_parallel_hello_c.restype = c_char_p


# A helper function to parse the ocaml response (message, reward)
def parse_ocaml_response(response):
    """
    Parses the OCaml response string into a tuple of (message, reward).
    The original response format is a string of tuples like:
    "(\"Hello, Rex!\", 1.0)" separated by semi-colons,
    e.g., "('Hello, Rex!', 1.0);('Hello, Ms. Rex!', 0.5)"
    where the first part is a message and the second part is a reward.
    We want to convert it to a dictionary format like:
    {"info": (message1, message2, ...), "reward": (reward1, reward2, ...)}
    """
    decoded_response = response.decode('utf-8')
    tuples = decoded_response.strip().split(";")
    info = []
    rewards = []
    for tup in tuples:
        stripped_tup = tup.strip().strip('()')
        try:
            reward = float(stripped_tup.split(",")[-1].strip())
            messages = stripped_tup.split(",")[:-1]
            whole_message = " ".join(msg.strip().strip('"') for msg in messages)
            info.append(whole_message)
            rewards.append(reward)
        except ValueError:
            continue
    return {"info": tuple(info), "reward": tuple(rewards)}


# Call the function
try:
    lib.py_setup_pool_c(4)  # Setup with 4 workers
    print("Parallel pool setup completed.")
    # Call the parallel hello function with a dummy string
    response = lib.py_parallel_hello_c(b"Rex") # Passing a dummy string
    print("Response from OCaml:", response.decode('utf-8'))
    print("Response type:", type(response))  # Should be <class 'bytes'>
    parsed_response = parse_ocaml_response(response)
    print("Parsed response:", parsed_response)
    print("Parsed response type:", type(parsed_response))  # Should be <class 'dict'>
    lib.py_teardown_pool_c()  # Teardown the pool
    print("Parallel pool teardown completed.")
except Exception as e:
    print("Call failed:", e)


