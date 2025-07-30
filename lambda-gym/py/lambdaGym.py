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
parallel_lib.py_pool_setup_c.argtypes = [c_int]
parallel_lib.py_pool_setup_c.restype = None
parallel_lib.py_pool_teardown_c.argtypes = []
parallel_lib.py_pool_teardown_c.restype = None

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

    def step(self, action, is_Batch=False):
        """
        Type-check the action in OCaml typechecker.
        The action is expected to be a lambda expression string or a list of strings.
        """
        try:
            if is_Batch and isinstance(action, list):
                # Use parallel type checker for batch processing
                action_str = ",".join(action)
                result = parallel_lib.py_parallel_type_check_c(action_str.encode('utf-8'))
                observation = result.decode('utf-8')
                print("Batch Observation type:", type(observation))
                
                # For batch processing, calculate average reward
                # Parse the JSON-like response to extract rewards
                import json
                try:
                    parsed = json.loads(observation.replace("'", '"'))
                    rewards = [res["reward"] for res in parsed["results"]]
                    avg_reward = sum(rewards) / len(rewards) if rewards else 0
                except:
                    avg_reward = 0.5  # Default reward if parsing fails
                
                reward = avg_reward
            else:
                # Use single type checker
                if isinstance(action, list):
                    action = action[0] if action else ""
                result = parallel_lib.py_type_check_c(action.encode('utf-8'))
                observation = result.decode('utf-8')
                print("Single Observation type:", type(observation))
                
                # Parse reward from single response format: (message, reward)
                try:
                    # Extract reward from format like "(message, 1.0)"
                    reward_str = observation.split(',')[-1].strip().rstrip(')')
                    reward = float(reward_str)
                except:
                    reward = 1 if "SUCCESS" in observation else 0
            
            terminated = False # Will be implemented later
            truncated = False # Will be implemented later
            info = {} # Additional information for logging or debugging
            return observation, reward, terminated, truncated, info
        except Exception as e:
            return str(e), -1, True, False, {}

    def type_check_single(self, expr_str):
        """
        Type-check a single expression string.
        Returns: (message, reward)
        """
        try:
            result = parallel_lib.py_type_check_c(expr_str.encode('utf-8'))
            return result.decode('utf-8')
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
            return result.decode('utf-8')
        except Exception as e:
            return f"Error: {str(e)}"

    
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