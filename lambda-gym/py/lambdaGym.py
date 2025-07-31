import gymnasium as gym
from gymnasium import spaces
from ctypes import CDLL, c_char_p, c_int
import os

# Load OCaml FFI shared library (parallel_ffi.so)
parallel_so_path = os.path.abspath("bin/parallel_ffi.so")
parallel_lib = CDLL(parallel_so_path)

# Set up function signatures for the OCaml FFI
parallel_lib.py_parallel_hello_c.argtypes = [c_char_p]
parallel_lib.py_parallel_hello_c.restype = c_char_p

# Set up the parallel pool management
parallel_lib.py_setup_pool_c.argtypes = [c_int]
parallel_lib.py_setup_pool_c.restype = None
parallel_lib.py_teardown_pool_c.argtypes = []
parallel_lib.py_teardown_pool_c.restype = None

# Set up type checker functions
parallel_lib.py_type_check_c.argtypes = [c_char_p]
parallel_lib.py_type_check_c.restype = c_char_p
parallel_lib.py_parallel_type_check_c.argtypes = [c_char_p]
parallel_lib.py_parallel_type_check_c.restype = c_char_p

class LambdaGym(gym.Env):
    """
    A custom Gym environment that allows for the execution of lambda functions.
    The environment is designed to handle a single action which is a lambda function.
    """

    def __init__(self, max_steps=100, num_workers=4):
        """
        Initialize the LambdaGym environment.
        Setup the number of parallel workers in OCaml domain.
        """
        # Define the action space and observation space
        self.action_space = spaces.Text(
            min_length=1, max_length=1000, dtype=str, 
            description="A lambda function as a string"
        )
        self.observation_space = spaces.Text(
            min_length=1, max_length=1000, dtype=str, 
            description="The result of the lambda function execution"
        )
        self.max_steps = max_steps
        self.current_step = 0
        # Setup the OCaml parallel pool with the specified number of workers
        parallel_lib.py_pool_setup_c(num_workers)

    def reset(self, seed=None, options=None):
        # Initialize the environment state
        self.current_step = 0
        initial_observation = "(implies (and A B) A)"
        info = {}
        return initial_observation, info

    def step(self, action, is_Batch=True):
        """
        Type-check the action in OCaml typechecker.
        The action is expected to be a lambda expression string or a list of strings.
        """
        if is_Batch:
            # If action is a batch, it should be a list of strings
            if isinstance(action, list):
                results = self.type_check_batch(action)
            else:
                raise ValueError("Batch action must be a list of strings.")
        else:
            # If action is a single string
            results = self.type_check_single(action)

        # Increment the step count
        self.current_step += 1

        # Check if the maximum number of steps has been reached
        done = self.current_step >= self.max_steps

        # Return the results as observation, info, and done status
        return results, {}, done

    def type_check_single(self, expr_str):
        """
        Type-check a single expression string.
        Returns: A dictionary with keys "info" and "reward".
        """
        try:
            result = parallel_lib.py_type_check_c(expr_str.encode('utf-8'))
            decoded_result = result.decode('utf-8')
            # Parse the result which is expected to be in format: "(message, reward)"
            parsed_result = self.parse_ocaml_response(decoded_result)
            return parsed_result
        except Exception as e:
            return f"Error: {str(e)}"

    def type_check_batch(self, expr_list):
        """
        Type-check a batch of expression strings in parallel.
        Returns: JSON-formatted detailed results
        """
        try:
            action_str = ",".join(expr_list)
            result = parallel_lib.py_parallel_type_check_c(action_str.encode('utf-8'))
            decoded_result = result.decode('utf-8')
            # Parse the result which is expected to be in format: "(message, reward)"
            parsed_result = self.parse_ocaml_response(decoded_result)
            return parsed_result
        except Exception as e:
            return f"Error: {str(e)}"

    
    # A helper function to parse the ocaml response (message, reward)
    def parse_ocaml_response(response):
        """
        Parses the OCaml response string into a tuple of (message, reward).
        The original response format is a string of tuples like:
        "(\"Hello, Rex!\", 1.0)" separated by semi-colons,
        e.g., "('Hello, Rex!', 1.0);('Hello, Mr. Rex!', 0.5)"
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