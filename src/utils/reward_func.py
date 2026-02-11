
import math
import numpy as np 

## Example Result Dictionary from the Eval Script 
# {'error_type': 'compilation_failed',
#   'compilation_failed': True,
#   'run_failed': False,
#   'io_correct': False,
#   'io_percentage': 0.0,
#   'asm_dist': 1.0,
#   'c_dist': 0.261363636363636},


def reward_func(result_dict: dict, 
                compilation_weight: float = .20,
                io_percentage_weight: float = .20,
                io_correct_weight: float = .20,
                asm_weight: float = .20,
                c_weight: float = .20, 
                logspace: bool = True) -> float:
    
    # check if the result_dict is valid
    if not isinstance(result_dict, dict):
        raise ValueError("result_dict must be a dictionary")
    
    if not all(key in result_dict for key in ["compilation_failed", "run_failed", "io_correct", "io_percentage", "asm_dist", "c_dist"]):
        raise ValueError(f"result_dict must contain the following keys: compilation_failed, run_failed, io_correct, io_percentage, asm_dist, c_dist, but got {result_dict.keys()}")
     
    # extra logic in case (e.g. non-exectuable stripped functions which cannot be linked and executed)
    asm_reward = 1 - result_dict["asm_dist"] if asm_weight > 0 else 0
    c_reward = 1 - result_dict["c_dist"] if c_weight > 0 else 0
    io_percentage_reward = result_dict["io_percentage"] / 100.0 if io_percentage_weight > 0 else 0
    io_correct_reward = 1 if result_dict["io_correct"] else 0 if io_correct_weight > 0 else 0
    compilation_reward = 1 - result_dict["compilation_failed"] if compilation_weight > 0 else 0
    
    if any(np.isnan(x) or x < 0 for x in [compilation_reward, io_percentage_reward, io_correct_reward, asm_reward, c_reward]):
        raise ValueError(f"Reward values cannot be negative or NaN, result_dict provided that led to the error: {result_dict}")
    
    un_normalized_reward = (
        compilation_weight * compilation_reward +
        io_percentage_weight * io_percentage_reward +
        io_correct_weight * io_correct_reward +
        asm_weight * asm_reward +
        c_weight * c_reward
    )
    
    un_normalized_reward = max(un_normalized_reward, 1e-10)
    
    reward = math.log(un_normalized_reward) if logspace else un_normalized_reward
    
    return reward


def assign_goal_condition_label(result_dict: dict, 
                              is_reference
                              ) -> str:
    """
    bins: 
    0: doesn't compile -> Does not compile 
    1: compiles, but does not run -> Compiles but does not run 
    1: compiles, runs, but is [0, 20) pct incorrect -> Compiled and Runs
    2: compiles, but is partially incorrect [20, 100) -> Partially Incorrect
    3: compiles, is fully correct, nonzero asm distance -> Semantically Correct
    4: compiles, bytewise/asm distance is 0 -> Exact Bytewise Match
    5: reference -> Exact Bytewise Match, Fully Idiomatic
    """
    
    
    asm_dist = result_dict["asm_dist"]
    io_percentage = result_dict["io_percentage"] / 100.0
    io_correct = result_dict["io_correct"] 
    compilation_successful = False if result_dict["compilation_failed"] else True 
    run_successful = True if not result_dict["run_failed"] else False
    

    match (is_reference, compilation_successful, run_successful, io_correct, io_percentage, asm_dist):
        case (False, False, _, _, _, _): 
            return "Does not compile"
        
        case (False, True, False, _, _, _): 
            return "Compiles but does not run"
        
        case (False, True, True, False, _io_pct, _):
            assert _io_pct != 1.0, "IO correct should imply io_percentage is not 1.0"
            return "Partially Incorrect" if _io_pct >= 0.2 else "Compiles and runs" 
        
        case (False, True, True, True, 1.0, _asm_dist):
            return "Exact Bytewise Match" if _asm_dist == 0 else "Semantically Correct" 
        
        case (True, _, _, _, _, _): 
            return "Exact Bytewise Match, Fully Idiomatic"
        
        case (False, True, True, True, _, _): 
            raise ValueError(f"IO correct should imply io_percentage is 1.0")
        
        case _: 
            raise ValueError(f"Invalid combination of inputs: {is_reference}, {compilation_successful}, {run_successful}, {io_correct}, {io_percentage}, {asm_dist}")