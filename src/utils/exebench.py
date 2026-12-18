import os
import math
import tempfile
import subprocess
import re
import contextlib
from contextlib import contextmanager
import logging
from pathlib import Path
from typing import Dict, List, Tuple, Union, Optional, Any
from ast import literal_eval
import shutil
import time
import logging
import traceback
from src.utils.c_code_dist import calculate_normalized_edit_distance_c
from src.utils.asm_dist import calculate_normalized_edit_distance_asm
from src.utils import byte_dist 
import json
import resource
import dotenv 
import shlex
import shutil
from joblib import Parallel, delayed
import editdistance
from hexdump2 import hexdump
from src.utils.prompt import build_header_source_target

dotenv.load_dotenv("/workspaces/decompile_search/.dotenv")

import os
if hasattr(os, 'posix_spawn'):
    subprocess._USE_POSIX_SPAWN = True


TMP_ROOT = os.environ.get("TMP_ROOT", "/tmp/")

if not os.path.exists(TMP_ROOT):
    os.makedirs(TMP_ROOT)
    

# Constants for include paths (mirroring notebook setup)
_ROOT_PATH_FOR_JSON_HPP = "/workspaces/decompile_search/data/exebench/exebench"
_SYNTH_LIBS_PATH = "/workspaces/decompile_search/data/exebench/exebench/"

# Default timeout values (in seconds)
DEFAULT_COMPILE_TIMEOUT = 30  # 30 seconds for compilation
DEFAULT_RUN_TIMEOUT = 30       # 30 seconds for test execution
DEFAULT_DECOMPILE_TIMEOUT = 300 # 5 minutes for decompilation (Ghidra can be slow)
DEFAULT_DISASSEMBLE_TIMEOUT = 30 # 30 seconds for disassembly
DEFAULT_CACHE_ROOT = "/workspaces/decompile_search/data/exebench_cache/"

# Configure logger
logger = logging.getLogger(__name__)


## if we're to link the decompiled function with the wrapper, we need to remove the static from the function definitions
## as static prevents the function from being linked with the wrapper
def remove_static_from_functions(code):
    # Remove static from function definitions
    # This handles common patterns like:
    # "static void func(" -> "void func("
    # "static int func(" -> "int func(" 
    # Updated pattern to handle indented functions and be more flexible
    pattern = r'(\s*)static\s+(?=\w+\s+\w+\s*\()'
    return re.sub(pattern, r'\1', code, flags=re.MULTILINE)

def no_inline(code):
    # make static inline -> static 
    if "static" in code:
        pattern = r'(\s*)static\s+inline\s+(?=\w+\s+\w+\s*\()'
        return re.sub(pattern, r'\1static ', code, flags=re.MULTILINE)
    elif "inline" in code:
        pattern = r'(\s*)inline\s+(?=\w+\s+\w+\s*\()'
        return re.sub(pattern, r'\1', code, flags=re.MULTILINE)
    return code


def ensure_used_attribute(code):
    """Add __attribute__((used)) to static functions so GCC -O2 doesn't
    eliminate them as dead code when compiled in isolation (no callers).

    Only targets ``static`` at column 0 (function definitions), never
    indented local ``static`` variables or occurrences inside comments."""
    if "static" not in code or "__attribute__((used))" in code:
        return code
    return re.sub(
        r'^(static\s)',
        r'__attribute__((used)) \1',
        code,
        count=1,
        flags=re.MULTILINE,
    )
    

BUILTIN_FUNCTIONS = {
    # Memory functions (from string.h)
    'memcpy', 'memmove', 'memset', 'memcmp', 'memchr', 'memccpy',
    
    # String functions (from string.h) 
    'strcpy', 'strncpy', 'strcat', 'strncat', 'strcmp', 'strncmp',
    'strchr', 'strrchr', 'strstr', 'strlen', 'strerror', 'strtok',
    'strcoll', 'strxfrm', 'strdup', 'strndup',
    
    # I/O functions (from stdio.h)
    'printf', 'fprintf', 'sprintf', 'snprintf', 'vprintf', 'vfprintf', 'vsprintf',
    'scanf', 'fscanf', 'sscanf', 'vscanf', 'vfscanf', 'vsscanf',
    'fopen', 'freopen', 'fclose', 'fflush', 'fread', 'fwrite', 
    'fgetc', 'fputc', 'fgets', 'fputs', 'puts', 'getchar', 'putchar',
    'perror', 'remove', 'rename', 'tmpfile', 'tmpnam',
    
    # Memory allocation (from stdlib.h)
    # ejs: These seem to be assumed to be builtin
    #'malloc', 'calloc', 'realloc', 'free', 'aligned_alloc',
    
    # Math functions (from math.h)
    'sin', 'cos', 'tan', 'asin', 'acos', 'atan', 'atan2',
    'sinh', 'cosh', 'tanh', 'asinh', 'acosh', 'atanh',
    'exp', 'exp2', 'expm1', 'log', 'log10', 'log2', 'log1p',
    'pow', 'sqrt', 'cbrt', 'hypot', 'ceil', 'floor', 'trunc', 'round',
    'fabs', 'fmod', 'remainder', 'fmax', 'fmin',
    
    # Utility functions (from stdlib.h)
    'rand', 'srand', 'abs', 'labs', 'llabs', 'div', 'ldiv', 'lldiv',
    'atoi', 'atol', 'atoll', 'atof', 'strtol', 'strtoll', 'strtoul', 'strtoull',
    'strtod', 'strtof', 'strtold', 'exit', 'abort', 'atexit', 'quick_exit',
    'getenv', 'system', 'qsort', 'bsearch',
    
    # Character functions (from ctype.h)
    'isalpha', 'isdigit', 'isalnum', 'isspace', 'ispunct', 'isupper', 'islower',
    'isprint', 'isgraph', 'iscntrl', 'isxdigit', 'isblank', 'toupper', 'tolower',
    
    # Time functions (from time.h)
    'time', 'clock', 'difftime', 'mktime', 'strftime', 'gmtime', 'localtime',
    'asctime', 'ctime', 'timespec_get'
}    

def avoid_builtin_conflicts_name(name):
    if name in BUILTIN_FUNCTIONS:
        return f'{name}__bench'
    else:
        return name

def avoid_builtin_conflicts_content(content):
    """
    Rename built-in function references in content to avoid conflicts.
    
    This is a helper function that applies builtin conflict avoidance to any code content.
    
    Args:
        content (str): The code content to process
        
    Returns:
        str: Modified content with renamed function references
    """
    if not content:
        return content
        
    modified_content = content
    
    for builtin in BUILTIN_FUNCTIONS:
        # Replace function references: builtin(...) -> builtin__bench(...)
        modified_content = re.sub(
            rf'\b{builtin}\s*\(',
            f'{avoid_builtin_conflicts_name(builtin)}(',
            modified_content
        )
    
    return modified_content

def extract_compilation_error(error_message):
    """
    Extract just the stderr part from a compilation error message.
    
    Args:
        error_message (str): The full error message that may contain "stderr: " followed by the actual error
        
    Returns:
        str: Just the stderr content, or the full message if "stderr: " not found
    """
    if not error_message:
        return error_message
    
    try:
        # Use regex to find "stderr: " and extract everything after it until we hit the next section
        # Look for "stderr: " followed by the error content, stopping at patterns like "******* "
        match = re.search(r'stderr:\s*(.*?)(?=\s*\*{7}|\s*\([^)]*\)\s*$|$)', error_message, re.DOTALL)
        
        if match:
            stderr_content = match.group(1).strip()
            return stderr_content
        else:
            # If no "stderr: " pattern found, return the original message
            return error_message
            
    except Exception:
        # If regex fails for any reason, return the original message
        return error_message



class GenericCache:
    """Cache for compiled executables and test cases. 
    
    The cache is a dictionary of keys to values. 
    The key is a string that is a hash of the input parameters.
    The value is the output of the function.
    
    This is not for storage... this is an in-memory cache. 
    
    """

    def __init__(self):
        self.cache = {}

    def make_key(self, is_reference, is_synthetic, flags, idx=None, func_def=None, deps=None, dummy_func=None):
        ## there may be duplicates for deps / dummy_func; so we can optimize by merging these 
        func_def = func_def if func_def else ""
        deps = deps if deps else ""
        dummy_func = dummy_func if dummy_func else ""
        hashed_func_deps_dummy = hash(f"{func_def}_{deps}_{dummy_func}")
        key = f"{is_reference}_{is_synthetic}_{flags}_{hashed_func_deps_dummy}"
        if idx:
            key += f"_{idx}"
        return key

    def _get_value(self, is_reference, is_synthetic, flags, idx, func_def=None, deps=None, dummy_func=None):
        return self.cache.get(
            self.make_key(is_reference, is_synthetic, flags, idx, func_def, deps, dummy_func)
        )

    def _set_value(self, is_reference, is_synthetic, flags, idx, value, func_def=None, deps=None, dummy_func=None):
        self.cache[self.make_key(is_reference, is_synthetic, flags, idx, func_def, deps, dummy_func)] = (
            value
        )
        
        
## TODO Tomorrow
# 1. make a binary cache
# 2. make a test case cache
# 3. share the binary and test case cache over all binaries, don't distinguish between reference / decompiled 


class TestCaseCache(GenericCache):
    """Cache for  test case outputs."""

    def __init__(self):
        super().__init__()

    def get(self, is_synthetic, flags, idx, func_def=None):
        return self._get_value(False, is_synthetic, flags, idx=idx, func_def=func_def, deps=None, dummy_func=None)

    def set(self, is_synthetic, flags, idx, value, func_def=None): 
        self._set_value(False, is_synthetic, flags, idx=idx, value=value, func_def=func_def, deps=None, dummy_func=None)


class BinaryCache(GenericCache):
    """Cache for executables.
    
    As an optimization, we don't use the test case index, because its possible there are duplicate dummy funcs, so we can re-use 
    the executable. The binary will be the same.... but the input via the test case input will be different.
    
    """

    def __init__(self):
        super().__init__()

    def get(self, is_synthetic, flags, func_def=None, deps=None, dummy_func=None):
        return self._get_value(True, is_synthetic, flags, idx=None, func_def=func_def, deps=deps, dummy_func=dummy_func)

    def set(self, is_synthetic, flags, value, func_def=None, deps=None, dummy_func=None):
        self._set_value(True, is_synthetic, flags, idx=None, value=value, func_def=func_def, deps=deps, dummy_func=dummy_func)
                
        
class StorageCache: 
    """Simplified storage-based cache for binary files.
    
    File existence IS the cache - no JSON metadata needed.
    Especially useful for storing object files for the harness + compiled reference executables. 
    
    """

    def __init__(self, cache_root, exebench_row_path): 
        self.cache_root = cache_root
        if not os.path.exists(self.cache_root):
            logger.warning(f"Cache root {self.cache_root} does not exist, creating it")
            os.makedirs(self.cache_root)
        self.exebench_row_path = exebench_row_path
        self.cache_dir = self.make_dir()
                
    def __len__(self): 
        """Return number of cached files by scanning directory"""
        return len(self._scan_cache_files())
    
    def _scan_cache_files(self):
        """Scan cache directory and return dict of cached files"""
        cache = {}
        try:
            if not os.path.exists(self.cache_dir):
                return cache
                
            for filename in os.listdir(self.cache_dir):
                filepath = os.path.join(self.cache_dir, filename)
                if (os.path.isfile(filepath) and 
                    not filename.startswith('.') and  # Skip hidden files
                    not filename.endswith('.tmp')):   # Skip temp files
                    cache[filename] = filepath
                    
            logger.debug(f"Found {len(cache)} cached files in {self.cache_dir}")
            return cache
            
        except Exception as e:
            logger.error(f"Failed to scan cache directory {self.cache_dir}: {e}")
            return {}
        
    def make_dir(self): 
        logger.debug(f"Making cache directory for {self.exebench_row_path}")
        split_path = self.exebench_row_path.split("/")
        first_two_dirs = "/".join(split_path[:2]) if len(split_path) > 2 else split_path[0]
        remainder = "/".join(split_path[2:]).replace("/", "__")
        row_dir = os.path.join(self.cache_root, first_two_dirs, remainder)
        if not os.path.exists(row_dir):
            logger.debug(f"Making cache directory for {self.exebench_row_path}")
            os.makedirs(row_dir)
        return row_dir
        
    def _make_key(self, is_synthetic, test_case_idx, flags = None, func_def = None, suffix = ".o"): 
        key = f"synth={is_synthetic}_test_case_idx={test_case_idx}"
        if flags:
            flags = flags.split(" ")
            flags = "__".join(flags)
            key += f"_{flags}"
        if func_def:
            key += f"_{hash(func_def)}"
        key += suffix
        return key
    
    def cache_file(self, file_path, is_synthetic, test_case_idx, flags = None, func_def = None, suffix = ".o"): 
        logger.debug(f"Caching file {file_path} for {self.exebench_row_path}")
        key = self._make_key(is_synthetic, test_case_idx, flags, func_def, suffix)
        file_dest = os.path.join(self.cache_dir, key)
        shutil.copy(file_path, file_dest)

#         self.cache[key] = file_dest
#         self.update_cache()
#         return file_dest

        logger.debug(f"Cached file to {file_dest}")
        return file_dest
        
    def get_file(self, is_synthetic, test_case_idx, flags = None, func_def = None, suffix = ".o"): 
        logger.debug(f"Getting file for {self.exebench_row_path}")
        key = self._make_key(is_synthetic, test_case_idx, flags, func_def, suffix)
        file_path = os.path.join(self.cache_dir, key)
        
        if os.path.exists(file_path) and os.path.isfile(file_path):
            logger.debug(f"Found cached file {file_path} for {self.exebench_row_path}")
            return file_path
        else: 
            logger.debug(f"No cached file found for {self.exebench_row_path}")
            return None
    

class CompileAndLinkAssembler:
    """Class to compile and link code."""

    def __call__(
        self,
        c_deps,
        dummy_func,
        func_c_signature,
        func_def,
        cpp_wrapper,
        compiler_flags=None,
    ) -> Path:
        """Compile and link code to create an executable.

        Args:
            c_deps: C dependencies (includes, typedefs, etc.)
            dummy_func: Dummy function implementations
            func_c_signature: Function signature
            func_def: Function definition
            cpp_wrapper: C++ wrapper code
            compiler_flags: Optional compiler flags

        Returns:
            Path to the compiled executable
        """

        # check if any are None, if so replace with empty string
        import warnings

        if c_deps is None:
            warnings.warn("c_deps is None, replacing with empty string")
            c_deps = ""
        if dummy_func is None:
            warnings.warn("dummy_func is None, replacing with empty string")
            dummy_func = ""
        if func_def is None:
            warnings.warn("func_def is None, replacing with empty string")
            func_def = ""
        if cpp_wrapper is None:
            warnings.warn("cpp_wrapper is None, replacing with empty string")
            cpp_wrapper = ""

        # Create a single C file with all definitions, declarations, and implementations
        combined_header = f"""
// Forward declarations and type definitions
{c_deps}

// Dummy function implementations
{dummy_func}

// Main function implementation
{func_def}
"""
        # Save this to a header file
        with self._get_tmp_path(content=combined_header, suffix=".h") as header_file:
            # Modify the wrapper to directly include our custom header file
            # Replace the include path in the wrapper with our header file path
            modified_cpp_wrapper = re.sub(
                r"#include\s+\"[^\"]+\.c\"",  # Match any #include "*.c" pattern
                f'#include "{header_file}"',
                cpp_wrapper,
            )

            logger.debug(f"combined_header: {combined_header}")
            logger.debug(f"modified_cpp_wrapper: {modified_cpp_wrapper}")

            # Write the modified wrapper to a file
            with self._get_tmp_path(
                content=modified_cpp_wrapper, suffix=".cpp"
            ) as cpp_file:
                # Create the final executable by compiling just the wrapper
                with self._get_tmp_path(
                    content=None, suffix=".x", delete=False
                ) as executable_path:
                    # Prepare compiler flags
                    flags = compiler_flags or "-O0"

                    # Compile directly to executable using fcommon flag
                    cmd = f"g++ -fpermissive -fcommon {flags} -I{_ROOT_PATH_FOR_JSON_HPP} -I{_SYNTH_LIBS_PATH} -o {executable_path} {cpp_file}"
                    stdout, stderr = self._run_command(cmd)

                    # Check for errors but exclude warnings about bool redefinition
                    if stderr and "error:" in stderr:
                        logger.error(f"Compilation failed: {stderr}")

                        raise RuntimeError(f"Command failed with errors: {stderr}")

                    # Ensure the file is executable
                    os.chmod(executable_path, 0o755)

        return Path(executable_path)

    @contextlib.contextmanager
    def _get_tmp_path(self, content=None, suffix=None, delete=True):
        """Create a temporary file with optional content."""
        fd, path_str = tempfile.mkstemp(suffix=suffix, dir=TMP_ROOT)
        os.close(fd)

        try:
            if content is not None:
                with open(path_str, "w") as f:
                    f.write(content)

            yield Path(path_str)  # Yield a Path object
        finally:
            if delete and os.path.exists(path_str):
                try:
                    os.remove(path_str)
                except OSError:
                    # Log or handle error if necessary, for now, pass
                    pass

    def _run_command(self, cmd, timeout=30):
        """Run a shell command and return stdout and stderr."""
        process = subprocess.Popen(
            cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE
        )

        try:
            stdout, stderr = process.communicate(timeout=timeout)
            stdout = stdout.decode("utf-8")
            stderr = stderr.decode("utf-8")
            return stdout, stderr
        except subprocess.TimeoutExpired:
            process.kill()
            raise TimeoutError(f"Command timed out: {cmd}")


def diff_io(observed_output, expected_output) -> bool:
    """Compare two outputs for equality.

    Args:
        observed_output: The output to check
        expected_output: The expected output

    Returns:
        True if outputs match, False otherwise
    """
    if type(observed_output) is not type(expected_output):
        return False

    if isinstance(observed_output, list):
        if len(observed_output) != len(expected_output):
            return False
        for e1, e2 in zip(observed_output, expected_output):
            ok = diff_io(e1, e2)
            if not ok:
                return False
    elif isinstance(observed_output, dict):
        for key in observed_output:
            if key not in expected_output:
                return False
            ok = diff_io(observed_output[key], expected_output[key])
            if not ok:
                return False
    elif isinstance(observed_output, float):
        ok = math.isclose(observed_output, expected_output)
        if not ok:
            return False
    else:
        ok = observed_output == expected_output
        if not ok:
            return False

    return True


def _fix_nested_dict(inp):  # hack
    if isinstance(inp, dict):
        for k in inp:
            inp[k] = _fix_nested_dict(inp[k])
    elif isinstance(inp, list):
        for idx, e in enumerate(inp):
            inp[idx] = _fix_nested_dict(e)
    else:
        # Attempt literal_eval, but fall back to returning the original string if it fails
        # This handles cases where a string is genuinely a string and not a literal to be evaluated
        try:
            return literal_eval(inp)
        except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
            return inp  # Return the original input if it cannot be evaluated
    return inp


def exebench_dict_to_dict(exebench_dict):
    # First, ensure the overall exebench_dict is a dictionary itself.
    # If it's a string representation of a dict (e.g., from JSON), parse it.
    if isinstance(exebench_dict, str):
        try:
            exebench_dict = json.loads(exebench_dict)
        except json.JSONDecodeError:
            # If JSON parsing fails, try literal_eval as a fallback for Python dict string literals
            try:
                exebench_dict = literal_eval(exebench_dict)
            except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
                # If all parsing fails, and it's not a dict, we can't proceed as expected.
                # This case might need specific error handling based on expected inputs.
                # For now, if it's not a dict after attempts, and doesn't fit the var/value structure, raise an error or return as is.
                if not isinstance(exebench_dict, dict):
                    # print(f"Warning: exebench_dict could not be parsed to a dict and is not a dict: {type(exebench_dict)}")
                    return exebench_dict  # Or raise an error

    # Proceed if exebench_dict is a dictionary and has 'var' and 'value' keys
    if (
        isinstance(exebench_dict, dict)
        and "var" in exebench_dict
        and "value" in exebench_dict
    ):
        keys = exebench_dict["var"]
        values = exebench_dict["value"]
        # Ensure keys and values are lists, as expected by zip
        if not (isinstance(keys, list) and isinstance(values, list)):
            # print(f"Warning: 'var' or 'value' in exebench_dict is not a list.")
            # Fallback or error handling if the structure is not as expected
            return exebench_dict

        # Apply _fix_nested_dict to each value before zipping
        fixed_values = [_fix_nested_dict(v) for v in values]
        return {k: v for k, v in zip(keys, fixed_values)}
    else:
        # If exebench_dict is already a simple dict (not the var/value structure),
        # or if parsing failed to produce the var/value structure, return it as is (or handle error)
        # This allows the function to also pass through already-correctly-formatted dicts.
        return exebench_dict


class ExebenchEvaluator:
    """Evaluator for ExeBench data that handles both synthetic and real data."""

    def __init__(self, exebench_row, cache_root = DEFAULT_CACHE_ROOT, save_cache = True, keep_static_used = False):
        """Initialize the evaluator with an ExeBench row.

        Args:
            exebench_row: A row from the ExeBench dataset
            keep_static_used: add __attribute__((used)) to static candidates before compiling (ensure_used_attribute).
                Added for the Juliet pipeline (May 2026); the paper's ExeBench runs, including the clang
                recompilation of Table VIII, ran without it, so it is off by default (artifact evaluation, ae/CHANGES.md).
        """
        self.keep_static_used = keep_static_used
        self.row = exebench_row
        self.func_def = exebench_row.get("func_def")
        self.func_head_types = exebench_row.get("func_head_types")
        self.func_name = exebench_row.get("fname")
        self.path = exebench_row.get("path")
        self.cache_root = cache_root
        self.exebench_row_path = exebench_row.get("path")
        self.save_cache = save_cache
            

        # Store data for both types
        # import pdb; pdb.set_trace()
        self.synthetic = {
            "deps": exebench_row.get("synth_deps"),
            "io_pairs": exebench_row.get("synth_io_pairs"),
            "exe_wrapper": exebench_row.get("synth_exe_wrapper"),
            "available": False,
        }

        self.real = {
            "deps": exebench_row.get("real_deps"),
            "io_pairs": exebench_row.get("real_io_pairs"),
            "exe_wrapper": exebench_row.get("real_exe_wrapper"),
            "available": False,
        }

        # Check availability
        self.synthetic["available"] = all(
            [
                self.synthetic["deps"],
                self.synthetic["io_pairs"],
                self.synthetic["exe_wrapper"],
            ]
        )

        self.real["available"] = all(
            [self.real["deps"], self.real["io_pairs"], self.real["exe_wrapper"]]
        )

        # Initialize compiler
        self.compiler = CompileAndLinkAssembler()

        # Cache for compiled executables
        self._exe_cache = BinaryCache()
        # self._exe_cache = StorageCache(self.cache_root, self.exebench_row_path)
        self.exe_cache_hits = 0
        # Cache for test case outputs+
        self._tc_cache = TestCaseCache()

        # List to track temporary directories that need cleanup
        self._temp_dirs = []
        
        # Initialize cache
        if self.cache_root: 
            assert self.exebench_row_path is not None, f"exebench_row_path must be provided to initialize cache, this is stored in row['path'], the row is {self.row}"
            self.storage_cache = StorageCache(self.cache_root, self.exebench_row_path)
        else: 
            self.storage_cache = None
        self.storage_cache_hits = 0
        
        
    def reset_cache_hits(self):
        self.exe_cache_hits = 0
        self.storage_cache_hits = 0

    def get_available_data_types(self) -> List[str]:
        """Get the available data types for this row.

        Returns:
            List of available data types ('synthetic', 'real')
        """
        available = []
        if self.synthetic["available"]:
            available.append("synthetic")
        if self.real["available"]:
            available.append("real")
        return available
    
    def _build_deps(self, data_dict, decompiled_deps=None, use_exebench_deps=True):
        # Note this may be breaking because in the past we did cache with None (incorrectly), generally I don't think this is a major worry 
        # additionally we didn't use avoid_builtin_conflicts_content(deps) for the cache, but these would've been better off if we did
        if use_exebench_deps:
            deps = data_dict["deps"]
            deps = deps if deps else "" ## sometimes deps is None
        else:
            deps = ""
        if decompiled_deps is not None and decompiled_deps != "":
            deps_lines = [l.strip() for l in decompiled_deps.split("\n")]
            decompiled_deps_lines = [l.strip() for l in decompiled_deps.split("\n")]
            lines_to_keep = [l for l in decompiled_deps_lines if decompiled_deps_lines not in deps_lines]
            deps = "\n".join(lines_to_keep)
        deps = avoid_builtin_conflicts_content(deps)
        return deps

    def _compile(
        self,
        data_type="both",
        compiler_flags=None,
        dummy_func_idx=0,
        is_reference=True,
        func_def=None,
        compile_timeout=DEFAULT_COMPILE_TIMEOUT,
        decompiled_deps=None, 
        use_exebench_deps=True, 
    ) -> Dict[str, Path]:
        """Compile implementation (either reference or decompiled).

        Args:
            data_type: 'synthetic', 'real', or 'both'
            compiler_flags: Optional compiler flags
            dummy_func_idx: Index of dummy function to use (default: 0)
            is_reference: Whether this is a reference compilation
            func_def: Function definition (None for reference, required for decompiled)
            compile_timeout: Timeout for compilation (default: DEFAULT_COMPILE_TIMEOUT)

        Returns:
            Dictionary mapping data type to executable path
        """
        # import pdb; pdb.set_trace()
        # For reference compilations, use the class's func_def
        if is_reference:
            func_def = self.func_def    
        else:
            # For decompiled, ensure func_def is provided
            if func_def is None:
                raise ValueError("func_def must be provided for compilation")
        
        cache = self._exe_cache

        results = {}
        
        # Process each data type if available
        data_types_to_process = []
        if data_type in ["synthetic", "both"] and self.synthetic["available"]:
            data_types_to_process.append(("synthetic", True))
        if data_type in ["real", "both"] and self.real["available"]:
            data_types_to_process.append(("real", False))

        for dt_name, is_synthetic in data_types_to_process:
            # Check if already in cache
            # deps = self.synthetic["deps"] if is_synthetic else self.real["deps"]
            data_dict = self.synthetic if is_synthetic else self.real
            deps = self._build_deps(data_dict, decompiled_deps, use_exebench_deps)
            dummy_func = self.synthetic["io_pairs"]["dummy_funcs"][dummy_func_idx] if is_synthetic else self.real["io_pairs"]["dummy_funcs"][dummy_func_idx]
            
            executable_path = cache.get(
                is_synthetic=True,
                flags=compiler_flags,
                deps=deps,
                dummy_func=dummy_func,
                func_def=func_def
            )
            

            if not executable_path:
                # executable_path = self._compile_implementation(
                #     self.synthetic["deps"],
                #     self.synthetic["io_pairs"]["dummy_funcs"][dummy_func_idx],
                #     self.func_head_types,
                #     func_def,
                #     self.synthetic["exe_wrapper"],
                #     compiler_flags,
                # )
                
                # executable_path = self._compile_separate_asm(
                
                storage_suffix = ".exe"
                if self.storage_cache is not None and (executable_path := self.storage_cache.get_file(is_synthetic=False, test_case_idx=0, flags=compiler_flags, func_def=func_def, suffix = storage_suffix)):
                    logger.debug(f"Found cached executable for {self.exebench_row_path}")
                else:
                    logger.debug(f"No cached executable found for {self.exebench_row_path}")
                    
                    executable_path = self._compile_separate_asm(
                        decompiled_func=func_def,
                        is_synthetic=is_synthetic,
                        dummy_func_idx=dummy_func_idx,
                        compiler_flags=compiler_flags,
                        compile_timeout=compile_timeout,
                        decompiled_deps=decompiled_deps,
                        use_exebench_deps=use_exebench_deps,
                    )
                    # Add to cache
                    cache.set(
                        is_synthetic=is_synthetic,
                        flags=compiler_flags,
                        deps=deps,
                        dummy_func=dummy_func,
                        value=executable_path,
                        func_def=func_def,
                    )
                    
                    if self.storage_cache is not None and self.save_cache:
                        self.storage_cache.cache_file(executable_path, is_synthetic=is_synthetic, test_case_idx=0, flags=compiler_flags, func_def=func_def, suffix = storage_suffix)
                    
            else: 
                self.exe_cache_hits += 1

            results[dt_name] = executable_path

        return results

    def compile_reference(
        self, data_type="both", compiler_flags=None, dummy_func_idx=0
    ) -> Dict[str, Path]:
        """Compile reference implementation.

        Args:
            data_type: 'synthetic', 'real', or 'both'
            compiler_flags: Optional compiler flags
            dummy_func_idx: Index of dummy function to use (default: 0)

        Returns:
            Dictionary mapping data type to executable path
        """
        return self._compile(
            data_type=data_type,
            compiler_flags=compiler_flags,
            dummy_func_idx=dummy_func_idx,
            is_reference=True,
        )

    def compile_decompiled(
        self, decompiled_func, data_type="both", compiler_flags=None, dummy_func_idx=0, compile_timeout=DEFAULT_COMPILE_TIMEOUT
    ) -> Dict[str, Path]:
        """Compile decompiled implementation.

        This implementation compiles the wrapper/test code with the correct function signature
        and the decompiled function implementation separately, then links them together.
        This addresses the issue where the function signature recovered by the decompiler
        may not match the one expected by the test harness.

        Args:
            decompiled_func: Decompiled function definition
            data_type: 'synthetic', 'real', or 'both'
            compiler_flags: Optional compiler flags
            dummy_func_idx: Index of dummy function to use (default: 0)
            compile_timeout: Timeout for compilation (default: DEFAULT_COMPILE_TIMEOUT)

        Returns:
            Dictionary mapping data type to executable path
            
        Raises:
            ValueError: If decompiled_func is None or no data types are available
            RuntimeError: If compilation or linking fails
        """
        if decompiled_func is None:
            raise ValueError("decompiled_func must be provided for decompiled compilation")

        logger.info(
            f"Starting decompiled function compilation for '{self.func_name}' "
            f"(data_type={data_type}, flags={compiler_flags}, dummy_idx={dummy_func_idx}, "
            f"func_def_length={len(decompiled_func) if decompiled_func else 0})"
        )

        cache = self._exe_cache
        results = {}

        # Process each data type if available
        data_types_to_process = []
        if data_type in ["synthetic", "both"] and self.synthetic["available"]:
            data_types_to_process.append(("synthetic", True))
        if data_type in ["real", "both"] and self.real["available"]:
            data_types_to_process.append(("real", False))

        for dt_name, is_synthetic in data_types_to_process:
            deps = self.synthetic["deps"] if is_synthetic else self.real["deps"]
            dummy_func = self.synthetic["io_pairs"]["dummy_funcs"][dummy_func_idx] if is_synthetic else self.real["io_pairs"]["dummy_funcs"][dummy_func_idx]
            
            # Check if already in cache
            executable_path = cache.get(
                is_synthetic=is_synthetic,
                flags=compiler_flags,
                func_def=decompiled_func,
                deps=deps,
                dummy_func=dummy_func,
            )

            if not executable_path:
                executable_path = self._compile_separate_asm(
                    decompiled_func=decompiled_func,
                    is_synthetic=is_synthetic,
                    dummy_func_idx=dummy_func_idx,
                    compiler_flags=compiler_flags,
                    compile_timeout=compile_timeout,
                )
                
                # Add to cache
                cache.set(
                    is_synthetic=is_synthetic,
                    flags=compiler_flags,
                    value=executable_path,
                    func_def=decompiled_func,
                    deps=deps,
                    dummy_func=dummy_func,
                )
            else: 
                self.exe_cache_hits += 1

            results[dt_name] = executable_path

        return results


    def _compile_separate_asm(
        self, decompiled_func, is_synthetic, dummy_func_idx, compiler_flags, compile_timeout=DEFAULT_COMPILE_TIMEOUT, 
        decompiled_deps=None, use_exebench_deps=True,
    ) -> Path:
        """Helper method to compile decompiled function using separate compilation and linking.
        
        Args:
            decompiled_func: Decompiled function definition
            is_synthetic: Whether to use synthetic or real data
            dummy_func_idx: Index of dummy function to use
            compiler_flags: Optional compiler flags
            
        Returns:
            Path to compiled executable
            
        Raises:
            RuntimeError: If compilation or linking fails
        """
        
        decompiled_func = no_inline(decompiled_func)
        if getattr(self, "keep_static_used", False):  # Juliet pipeline only (see __init__)
            decompiled_func = ensure_used_attribute(decompiled_func)
        decompiled_func = avoid_builtin_conflicts_content(decompiled_func)
        # Select data source
        data_dict = self.synthetic if is_synthetic else self.real
        
        # Create a temporary directory for compilation artifacts
        output_dir = tempfile.mkdtemp(prefix="decompile_")
        os.chmod(output_dir, 0o755)
        self._temp_dirs.append(output_dir)
        
        impl_str = "// No implementation assembly; potentially compilation failed before the assembly was generated"
        impl_asm_str = "// No implementation assembly; potentially compilation failed before the assembly was generated"
        c_deps_str = "// No c_deps; potentially compilation failed before the c_deps were generated"
        wrapper_str = "// No wrapper; potentially compilation failed before the wrapper was generated"
        
        try:
            # Extract components
            
            ## USE THESE FOR THE WRAPPER (USE REFERENCE SO THINGS COMPILE CORRECTLY)
            ## A MAJOR ISSUE IS COMPATIBILITY OF DEPS AND FUNC_SIGNATURE IN THE WRAPPER
            reference_deps = data_dict["deps"]
            reference_deps = reference_deps if reference_deps else "" ## sometimes reference_deps is None
            reference_deps = avoid_builtin_conflicts_content(reference_deps)
            
            
            dummy_func = data_dict["io_pairs"]["dummy_funcs"][dummy_func_idx]
            dummy_func = dummy_func if dummy_func else "" ## sometimes dummy_func is None
            dummy_func = avoid_builtin_conflicts_content(dummy_func)
            
            func_signature = self.func_head_types
            func_signature = avoid_builtin_conflicts_content(func_signature)
            
            wrapper = data_dict["exe_wrapper"]
            
            ## WE USE THESE FOR THE IMPLEMENTATION (SO THAT THE DECOMPILED FUNC COMPILES; MUST BE ABI COMPATIBLE WITH THE WRAPPER)
            ## C Types syntactically can differ dramatically, but low-level .s .o files must be compatible 
            impl_deps = self._build_deps(data_dict, decompiled_deps, use_exebench_deps)

            flags = compiler_flags or "-O0"
            include_paths = f"-I{_ROOT_PATH_FOR_JSON_HPP} -I{_SYNTH_LIBS_PATH}"
            
            if self.storage_cache is not None and (wrapper_object_file_path := self.storage_cache.get_file(is_synthetic=is_synthetic, test_case_idx=dummy_func_idx, flags=flags, func_def=decompiled_func, suffix = ".o")):
                logger.debug(f"Found cached object files for {self.exebench_row_path}")
                self.storage_cache_hits += 1
                c_deps_str = "C deps not available, cached object file used"
                wrapper_str = "Wrapper not available, cached object file used"
            else: 
                # Step 1: Create the c_deps.c file 
                c_deps_file_path = os.path.join(output_dir, "c_deps.c")
                # extern {func_signature};
                
                # if it doesn't start with extern, add it
                if not re.search(r"^\s*extern\s+", func_signature):
                    func_signature = f"extern {func_signature}"
                
                
                c_deps_str = f"""
    // Forward declarations and type definitions
    {reference_deps}

    // Dummy function implementations
    {dummy_func}

    // Function declaration (correct signature)
    {func_signature}; 
    """
                with open(c_deps_file_path, "w") as f:
                    f.write(c_deps_str)
                
                # Step 2: Create wrapper file with correct function signature
                wrapper_file_path = os.path.join(output_dir, "wrapper.cpp")
                wrapper_str = re.sub(
                        r'extern\s\"C\"\s\{\s.*\s\}', 'extern "C" \n{\n#include "' + c_deps_file_path + '"\n}\n',
                        wrapper) # replace tmp path            
                with open(wrapper_file_path, "w") as f:
                    f.write(wrapper_str)
                    
                # Step 3: Compile the wrapper file to an object file
                ## NOTE: currently we're overriding the flags with -O3, because the wrapper is not used for decompilation
                ## So as a result, we're compiling the wrapper once optimized and we can re-use the optimized version later 
                wrapper_object_file_path = os.path.join(output_dir, "wrapper.o")
                wrapper_cmd = f"g++ -c -fpermissive -fcommon {flags} -O3 {include_paths} -o {wrapper_object_file_path} {wrapper_file_path}"
                try:
                    subprocess.run(wrapper_cmd, shell=True, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=compile_timeout)
                    if self.storage_cache is not None and self.save_cache:
                        self.storage_cache.cache_file(wrapper_object_file_path, is_synthetic=is_synthetic, test_case_idx=dummy_func_idx, flags=flags, func_def=decompiled_func, suffix = ".o")
                        logger.debug(f"Cached object file for {self.exebench_row_path} to {self.storage_cache.get_file(is_synthetic=is_synthetic, test_case_idx=dummy_func_idx, flags=flags, func_def=decompiled_func, suffix = '.o')}")
                    
                except subprocess.TimeoutExpired:
                    raise TimeoutError(f"Compilation timed out after {compile_timeout} seconds for function '{self.func_name}' (wrapper.o)")
                
            # Step 4: Write the implementation file, compile, then obtain the assembly
            impl_file_path = os.path.join(output_dir, "impl.c")
            impl_asm_file_path = os.path.join(output_dir, "impl.s")
            
            impl_str = f"""
// Forward declarations and type definitions
{impl_deps}

// Function implementation
{decompiled_func}
"""
            logger.debug(f"Compiling decompiled implementation: {impl_str}")
            with open(impl_file_path, "w") as f:
                f.write(impl_str)
            
            
            # Step 5: Compile the implementation file to assembly
            impl_cmd = f"gcc -S -fcommon {flags} -o {impl_asm_file_path} {impl_file_path}"
            try:
                assert os.path.exists(impl_file_path), f"Implementation file {impl_file_path} does not exist"
                subprocess.run(impl_cmd, shell=True, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=compile_timeout)
            except subprocess.TimeoutExpired:
                raise TimeoutError(f"Assembly compilation timed out after {compile_timeout} seconds for function '{self.func_name}'")
            
            # Step 6: Modify the assembly to make the function globally visible
            with open(impl_asm_file_path, "r") as f:
                impl_asm_str = f.read()
            
            # Add .globl directive for the function if it's not already there
            func_name = self.func_name
            if f".globl\t{func_name}" not in impl_asm_str and f".globl {func_name}" not in impl_asm_str:
                # Find the function definition and add .globl before it
                pattern = rf"(\s*)\.type\s+{re.escape(func_name)},\s*@function"
                replacement = rf"\1.globl\t{func_name}\n\1.type\t{func_name}, @function"
                impl_asm_str = re.sub(pattern, replacement, impl_asm_str)
                
                # Write the modified assembly back
                with open(impl_asm_file_path, "w") as f:
                    f.write(impl_asm_str)
            
            # Step 8: Compile everything to an executable
            executable_path = os.path.join(output_dir, "executable")
            link_cmd = f"g++ -fpermissive -fcommon {flags} {include_paths} -o {executable_path} {wrapper_object_file_path} {impl_asm_file_path}"
            try:
                subprocess.run(link_cmd, shell=True, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=compile_timeout)
            except subprocess.TimeoutExpired:
                raise TimeoutError(f"Final linking timed out after {compile_timeout} seconds for function '{self.func_name}'")
            
            # Step 9: Make executable
            os.chmod(executable_path, 0o755)
                
            logger.debug(
                f"Successfully compiled function '{self.func_name}' using separate compilation "
                f"(synthetic={is_synthetic}, dummy_idx={dummy_func_idx}, "
                f"executable_path={executable_path})"
            )
            
            return Path(executable_path)
            
        except subprocess.CalledProcessError as e:
            logger.debug(
                f"Compilation failed for function '{self.func_name}': "
                f"Command '{e.cmd}' returned code {e.returncode}. "
                f"stderr: {e.stderr.decode('utf-8') if e.stderr else 'None'} "
                f"(synthetic={is_synthetic}, dummy_idx={dummy_func_idx}, "
                f"flags={compiler_flags}, output_dir={output_dir})," 
                f"******* IMPLEMENTATION CODE *******"
                f"{impl_str}"
                f"******* IMPLEMENTATION ASM *******"
                f"{impl_asm_str}"
                f"******* C DEPS *******"
                f"{c_deps_str}"
                f"******* WRAPPER CODE *******"
                f"{wrapper_str}"
            )
            # Clean up directory in case of errors
            if os.path.exists(output_dir):
                shutil.rmtree(output_dir)
            raise RuntimeError(
                f"Compilation failed for decompiled function '{self.func_name}': "
                f"Command '{e.cmd}' returned code {e.returncode}. "
                f"stderr: {e.stderr.decode('utf-8') if e.stderr else 'None'}" 
                f"******* IMPLEMENTATION CODE *******"
                f"{impl_str}"
                f"******* IMPLEMENTATION ASM *******"
                f"{impl_asm_str}"
                f"******* C DEPS *******"
                f"{c_deps_str}"
                f"******* WRAPPER CODE *******"
                f"{wrapper_str}"
            ) from e
        except (OSError, IOError) as e:
            logger.debug(
                f"File system error during compilation for '{self.func_name}': {e} "
                f"(synthetic={is_synthetic}, dummy_idx={dummy_func_idx}, "
                f"error_code={getattr(e, 'errno', None)}, output_dir={output_dir})"
            )
            # Clean up directory in case of errors
            if os.path.exists(output_dir):
                shutil.rmtree(output_dir)
            raise RuntimeError(f"File system error during compilation: {e}") from e
        except Exception as e:
            logger.debug(
                f"Unexpected error during decompiled function compilation for '{self.func_name}': "
                f"{e} ({type(e).__name__}) "
                f"(synthetic={is_synthetic}, dummy_idx={dummy_func_idx}, "
                f"flags={compiler_flags}, output_dir={output_dir})"
            )
            # Clean up directory in case of errors
            if os.path.exists(output_dir):
                shutil.rmtree(output_dir)
            raise RuntimeError(f"Failed to compile decompiled function: {e}") from e


    def compile_for_decompilation(
        self,
        data_type=None,
        compiler_flags=None,
        optimize_level="-O2",
        compile_timeout=DEFAULT_COMPILE_TIMEOUT,
        strip=False,
    ) -> Path:
        """Compile an executable specifically for decompilation with a blank main.

        This method creates a simpler executable that contains only the target function
        and a blank main function, without the test harness. This can improve the quality
        of decompilation by reducing noise from irrelevant code.

        Args:
            data_type: 'synthetic', 'real', or None (uses first available)
            compiler_flags: Optional compiler flags
            optimize_level: Optimization level (default: -O2)
            compile_timeout: Timeout for compilation (default: DEFAULT_COMPILE_TIMEOUT)

        Returns:
            Path to the compiled executable
            
        Raises:
            ValueError: If no data types are available
            RuntimeError: If compilation fails
        """
        # Determine data type if not specified
        if data_type is None:
            available_types = self.get_available_data_types()
            if "real" in available_types:
                data_type = "real"
            elif "synthetic" in available_types:
                data_type = "synthetic"
            else:
                raise ValueError("No data types available")

        # Get function definition and other components
        func_def = self.func_def
        
        # Apply preprocessing to function definition
        func_def = remove_static_from_functions(func_def)
        func_def = no_inline(func_def)
        func_def = avoid_builtin_conflicts_content(func_def)

        deps = self.synthetic["deps"] if data_type == "synthetic" else self.real["deps"]
        dummy_funcs = (
            self.synthetic["io_pairs"]["dummy_funcs"][0]
            if data_type == "synthetic"
            else self.real["io_pairs"]["dummy_funcs"][0]
        )
        dummy_funcs = "" if dummy_funcs is None else dummy_funcs
        deps = "" if deps is None else deps
        
        # Apply builtin conflict avoidance to dependencies and dummy functions
        deps = avoid_builtin_conflicts_content(deps)
        dummy_funcs = avoid_builtin_conflicts_content(dummy_funcs)

        # Merge compiler flags with optimization level
        if compiler_flags:
            if isinstance(compiler_flags, str):
                merged_flags = f"{optimize_level} {compiler_flags}"
            elif isinstance(compiler_flags, list):
                merged_flags = " ".join([optimize_level] + compiler_flags)
            else:
                merged_flags = optimize_level
        else:
            merged_flags = optimize_level
            
        storage_suffix = f".for_decompilation.{optimize_level}"
        if strip:
            storage_suffix += ".stripped"
        storage_suffix += ".exe"
            
            
        if self.storage_cache is not None and (exe_path := self.storage_cache.get_file(is_synthetic=False, test_case_idx=0, flags=merged_flags, func_def=func_def, suffix = storage_suffix)):
            logger.debug(f"Found cached executable for {self.exebench_row_path}")
        else:

            # Instead of creating a completely new file with just the function, we'll use the
            # _compile_implementation method which properly handles all dependencies
            # This ensures that all required functions and symbols are linked correctly
            # Prepare a minimal wrapper that skips the test harness but provides necessary dependencies
            minimal_wrapper = f"""
    // Include all the dependencies and declarations
    {deps}

    // Include dummy functions (needed for references like SCC_InitChannel)
    {dummy_funcs}

    // Main function implementation
    {func_def}

    // Simple main function without test harness
    int main() {{
        // Blank main for decompilation purposes
        return 0;
    }}
            """
            # Create a temporary directory for compilation
            output_dir = tempfile.mkdtemp(prefix="decompile_")
            temp_file_path = None  # Initialize to handle potential errors

            try:
                # Compile using standard compilation approach to handle all dependencies
                with tempfile.NamedTemporaryFile(
                    mode="w", suffix=".c", delete=False
                ) as temp_file:
                    temp_file_path = temp_file.name
                    temp_file.write(minimal_wrapper)

                # Compile the file
                exe_path = os.path.join(output_dir, "decompile_target")
                include_paths = f"-I{_ROOT_PATH_FOR_JSON_HPP} -I{_SYNTH_LIBS_PATH}"
                cmd = f"gcc {merged_flags} -fcommon {include_paths} -o {exe_path} {temp_file_path}"



                try:
                    process = subprocess.run(
                        cmd,
                        shell=True,
                        check=True,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                        timeout=compile_timeout,
                    )
                except subprocess.TimeoutExpired:
                    raise TimeoutError(f"Compilation for decompilation timed out after {compile_timeout} seconds for function '{self.func_name}'")
                    
                if strip:
                    subprocess.run(f"strip {exe_path}", shell=True, check=True)


                # Strip debug symbols but keep the primary function symbol
                # Disabled because we don't want to strip the stub functions either...
                #strip_cmd = f"strip --keep-symbol={self.func_name} {exe_path}"
                #subprocess.run(strip_cmd, shell=True, check=True)

                # Make the executable file readable by the user
                os.chmod(exe_path, 0o755)

                # Clean up the temporary file
                os.remove(temp_file_path)

            except subprocess.CalledProcessError as e:

                logger.debug(

                    f"Compilation failed for decompilation target '{self.func_name}': "
                    f"Command '{e.cmd}' returned code {e.returncode}. "
                    f"stderr: {e.stderr.decode('utf-8') if e.stderr else 'None'} "
                    f"(data_type={data_type}, flags={compiler_flags}, "
                    f"optimize_level={optimize_level}, output_dir={output_dir})"
                    f"********* minimal_wrapper *********"
                    f"{minimal_wrapper}"
                )
                # Clean up directory and temporary file in case of errors
                if temp_file_path and os.path.exists(temp_file_path):
                    try:
                        os.remove(temp_file_path)
                    except OSError:
                        pass
                if os.path.exists(output_dir):
                    shutil.rmtree(output_dir)
                raise RuntimeError(
                    f"Compilation failed for decompilation target '{self.func_name}': "
                    f"Command '{e.cmd}' returned code {e.returncode}. "
                    f"stderr: {e.stderr.decode('utf-8') if e.stderr else 'None'}"
                    f"********* minimal_wrapper *********"
                    f"{minimal_wrapper}"
                ) from e
            except (OSError, IOError) as e:

                logger.debug(

                    f"File system error during decompilation target compilation for '{self.func_name}': {e} "
                    f"(data_type={data_type}, error_code={getattr(e, 'errno', None)}, "
                    f"output_dir={output_dir}, temp_file={temp_file_path})"
                )
                # Clean up directory and temporary file in case of errors
                if temp_file_path and os.path.exists(temp_file_path):
                    try:
                        os.remove(temp_file_path)
                    except OSError:
                        pass
                if os.path.exists(output_dir):
                    shutil.rmtree(output_dir)
                raise RuntimeError(f"File system error during compilation: {e}") from e
            except Exception as e:

                logger.debug(

                    f"Unexpected error during decompilation target compilation for '{self.func_name}': "
                    f"{e} ({type(e).__name__}) "
                    f"(data_type={data_type}, flags={compiler_flags}, "
                    f"optimize_level={optimize_level}, output_dir={output_dir})"
                )
                # Clean up directory and temporary file in case of errors
                if temp_file_path and os.path.exists(temp_file_path):
                    try:
                        os.remove(temp_file_path)
                    except OSError:
                        pass
                if os.path.exists(output_dir):
                    shutil.rmtree(output_dir)
                raise RuntimeError(f"Failed to compile for decompilation: {e}") from e

            # Track this directory for later cleanup
            self._temp_dirs.append(output_dir)
            

            if self.storage_cache is not None:
                new_exe_path = self.storage_cache.cache_file(
                    file_path=exe_path,
                    is_synthetic=False,
                    test_case_idx=0, 
                    flags=merged_flags,
                    func_def=func_def,
                    suffix = storage_suffix,

                )
                os.remove(exe_path)
                # Remove output_dir if it is empty
                if not os.listdir(output_dir):
                    os.rmdir(output_dir)
                exe_path = new_exe_path

        assert os.path.exists(exe_path)
        return Path(exe_path)

    def decompile_exebench_function(self, binary_path, function_address, decompile_timeout=DEFAULT_DECOMPILE_TIMEOUT) -> Dict[str, Dict[str, Any]]:
        """Decompile an executable and extract the source code.

        This method uses the GhidraFunctionCPPExporter to decompile a binary executable into C code.
        It targets specifically the function at the provided address instead of decompiling
        all functions. This improves both performance and decompilation quality.

        Args:
            binary_path: Path to the binary executable to decompile
            function_address: Address of the function to decompile (integer). Will be adjusted 
                            by adding 0x100000 to make it compatible with Ghidra's address space.

        Returns:
            Dictionary containing:
                - 'header': The C header file content
                - 'source': The decompiled source code
        """

        # Add 0x100000 to make addresses compatible with Ghidra
        ghidra_address = function_address + 0x100000

        logger.debug(
            f"Starting binary decompilation for '{self.func_name}' at address '{function_address}' "
            f"(adjusted to {ghidra_address} for Ghidra compatibility, binary_path={binary_path})"
        )
        
        # Create a temporary directory for decompilation outputs
        with tempfile.TemporaryDirectory() as output_dir:
            # Get the basename of the binary file
            binary_basename = os.path.basename(binary_path)
            
            # Prepare the output file names that will be created by the export script
            output_c_file = os.path.join(output_dir, f"{binary_basename}.c")
            output_h_file = os.path.join(output_dir, f"{binary_basename}.h")
            
            # Path to the export script
            export_script = "/workspaces/decompile_search/src/GhidraFunctionCPPExporter/export.bash"
                        
            # Build the command to run the export.bash script
            # Use address_set_str to target just the specific function address
            cmd = f"{export_script} {binary_path} output_dir {output_dir} address_set_str \"{hex(ghidra_address)}\" create_header_file true"
            
            # Only display the command if debug logging is enabled
            if logger.isEnabledFor(logging.DEBUG):
                logger.debug(f"Running GhidraFunctionCPPExporter with command:  {cmd}")
            # Run the exporter with the environment variables
            try:
                if logger.isEnabledFor(logging.DEBUG):
                    result = subprocess.run(cmd, shell=True, check=True, capture_output=True, text=True, timeout=decompile_timeout)
                else:
                    result = subprocess.run(cmd, shell=True, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, text=True, timeout=decompile_timeout)
                
                # Only display the output if debug logging is enabled
                if logger.isEnabledFor(logging.DEBUG):
                    if result.stdout:
                        logger.debug(f"GhidraFunctionCPPExporter stdout:\n{result.stdout}")
                    if result.stderr:
                        logger.debug(f"GhidraFunctionCPPExporter stderr:\n{result.stderr}")
                        
            except subprocess.TimeoutExpired:
                raise TimeoutError(f"Decompilation timed out after {decompile_timeout} seconds for function '{self.func_name}' at address '{function_address}' (adjusted to {ghidra_address} for Ghidra, binary: {binary_path})")
            except subprocess.CalledProcessError as e:
                logger.debug(
                    f"GhidraFunctionCPPExporter failed to decompile binary '{binary_path}' for function '{self.func_name}' at address '{function_address}' (adjusted to {ghidra_address} for Ghidra): "
                    f"Command '{e.cmd}' returned code {e.returncode}. "
                    f"stderr: {e.stderr if e.stderr else 'None'} "
                    f"(output_dir={output_dir}, expected_files={output_c_file}, {output_h_file})"
                )
                raise RuntimeError(
                    f"Failed to decompile binary {binary_path} with GhidraFunctionCPPExporter for function at address {function_address} (adjusted to {ghidra_address} for Ghidra). "
                    f"Command '{e.cmd}' returned code {e.returncode}. "
                    f"stderr: {e.stderr if e.stderr else 'None'}"
                ) from e

            result = {}  # Main result dictionary
            header_content = None
            if os.path.exists(output_h_file):
                with open(output_h_file, "r") as f:
                    header_content = f.read()
            
            # If the header file wasn't created, raise an error
            if not header_content:
                raise RuntimeError(
                    f"No header file found for binary {binary_path}. Decompilation requires a header file."
                )

            # Store the header content
            result["header"] = header_content

            # Check if the C file was created
            if os.path.exists(output_c_file):
                with open(output_c_file, "r") as f:
                    content = f.readlines()
                    assert "#include" in content[0], "Expected include in first line"
                    content = "\n".join(content[1:])

                # Store the source content directly without regex extraction
                result["source"] = content
                
                logger.debug(
                    f"Successfully completed binary decompilation for '{self.func_name}' at address '{function_address}' "
                    f"(adjusted to {ghidra_address} for Ghidra, binary_path={binary_path}, header_length={len(result['header'])}, "
                    f"source_length={len(result['source'])})"
                )
                
                return result
            else:
                logger.debug(
                    f"No C file found after decompilation for '{self.func_name}' at address '{function_address}' (adjusted to {ghidra_address} for Ghidra) from binary '{binary_path}'. "
                    f"Expected file: {output_c_file}. "
                    f"Files in output dir: {os.listdir(output_dir) if os.path.exists(output_dir) else []}"
                )
                raise RuntimeError(f"No C file found for binary {binary_path} at address {function_address} (adjusted to {ghidra_address} for Ghidra). Decompilation failed.")

    def _compile_implementation(
        self, deps, dummy_func, func_signature, func_def, wrapper, compiler_flags
    ) -> Path:
        """Compile an implementation.

        Args:
            deps: C dependencies
            dummy_func: Dummy function implementations
            func_signature: Function signature
            func_def: Function definition
            wrapper: C++ wrapper code
            compiler_flags: Optional compiler flags

        Returns:
            Path to the compiled executable
        """
        return self.compiler(
            deps, dummy_func, func_signature, func_def, wrapper, compiler_flags
        )

    def _compile_and_run_single_test_case(
        self, is_reference, data_type, test_case_idx, func_def=None, compiler_flags=None, 
        compile_timeout=DEFAULT_COMPILE_TIMEOUT, run_timeout=DEFAULT_RUN_TIMEOUT, check=False, reexecute=False,
        decompiled_deps=None, use_exebench_deps=True
    ) -> Dict[str, Any]:
        """Compile with the right dummy function and run a single test case.

        Args:
            is_reference: Whether this is a reference compilation
            data_type: 'synthetic', 'real', or 'both'
            test_case_idx: Index of test case to run (also used as dummy_func_idx)
            func_def: Function definition (None for reference, required for decompiled)
            compiler_flags: Optional compiler flags
            compile_timeout: Timeout for compilation (default: DEFAULT_COMPILE_TIMEOUT)
            run_timeout: Timeout for test execution (default: DEFAULT_RUN_TIMEOUT)
            check: if True, raise an error if the compilation or execution fails

        Returns:
            Dictionary mapping data type to output for this test case
        """

        if is_reference:
            func_def = self.func_def
        else:
            # For decompiled, ensure func_def is provided
            if func_def is None:
                raise ValueError("func_def must be provided for decompiled compilation")

        tc_cache = self._tc_cache

        results = {
        }
        compilation_time = 0
        run_time = 0
        
        compilation_failed = False
        run_failed = False
        compilation_errors = None
        runtime_errors = None
        reexecute_failed = None
        
        # Process each data type
        for dt in data_type if data_type != "both" else ["synthetic", "real"]:
            if dt not in self.get_available_data_types():
                continue

            is_synthetic = dt == "synthetic"

            # Check if output is already in cache
            cached_output = tc_cache.get(
                is_synthetic=is_synthetic,
                flags=compiler_flags,
                idx=test_case_idx,
                func_def=func_def
            )

            if cached_output:
                results[dt] = cached_output
                continue

            # Compile the executable using the existing _compile method
            # We're compiling just one data type at a time
            start_compile_time = time.perf_counter()
            try: 
                executables = self._compile(
                    data_type=dt,
                    compiler_flags=compiler_flags,
                    dummy_func_idx=test_case_idx,  # Use test_case_idx as dummy_func_idx
                    is_reference=is_reference,
                    func_def=func_def,
                    compile_timeout=compile_timeout,
                    decompiled_deps=decompiled_deps,
                    use_exebench_deps=use_exebench_deps,
                )
            except Exception as e:
                if check:
                    raise e
                else:
                    results[dt] = f"compilation_failed:\n{traceback.format_exc()}"
                    compilation_errors = f"compilation_failed with errors:\n{traceback.format_exc()}"
                    compilation_failed = True
                    continue

            end_compile_time = time.perf_counter()
            _compilation_time = end_compile_time - start_compile_time
            compilation_time += _compilation_time

            if dt not in executables:
                continue

            # Get the data for this type
            data_dict = self.synthetic if is_synthetic else self.real

            # Run the test case
            test_case = data_dict["io_pairs"]["input"][test_case_idx]
            start_run_time = time.perf_counter()
            try:
                output = self._run_test_case(executables[dt], test_case, run_timeout)
                if reexecute and reexecute_failed in (False, None): 
                    output_2 = self._run_test_case(executables[dt], test_case, run_timeout)
                    is_same = diff_io(output, output_2) 
                    reexecute_failed = reexecute_failed or not is_same
            except Exception as e:
                if check:
                    raise e
                else:
                    results[dt] = f"run_failed:\n{traceback.format_exc()}"
                    runtime_errors = f"run_failed with errors:\n{traceback.format_exc()}"
                    run_failed = True
                    continue
                
                
            end_run_time = time.perf_counter()
            _run_time = end_run_time - start_run_time
            run_time += _run_time

            # Add to output cache
            tc_cache.set(
                is_synthetic=is_synthetic,
                flags=compiler_flags,
                idx=test_case_idx,
                value=output,
                func_def=func_def,
            )

            results[dt] = output

        return {
            "results": results,
            "compilation_time": compilation_time,
            "run_time": run_time,
            "compilation_failed": compilation_failed,
            "run_failed": run_failed,
            "compilation_errors": compilation_errors,
            "runtime_errors": runtime_errors,
            "reexecute_failed": reexecute_failed,
        }

    def _run_single_test_case_worker(self, args_tuple):
        """Worker function for parallel test case execution.
        
        Args:
            args_tuple: Tuple containing (is_reference, dt, idx, func_def, compiler_flags, 
                       compile_timeout, run_timeout, check, reexecute, decompiled_deps, use_exebench_deps)
        
        Returns:
            Tuple of (dt, idx, output_data) where output_data is the result from 
            _compile_and_run_single_test_case
        """
        is_reference, dt, idx, func_def, compiler_flags, compile_timeout, run_timeout, check, reexecute, decompiled_deps, use_exebench_deps = args_tuple
        
        try:
            output_data = self._compile_and_run_single_test_case(
                is_reference=is_reference,
                data_type=[dt],
                test_case_idx=idx,
                func_def=func_def,
                compiler_flags=compiler_flags,
                compile_timeout=compile_timeout,
                run_timeout=run_timeout,
                check=check,
                reexecute=reexecute,
                decompiled_deps=decompiled_deps,
                use_exebench_deps=use_exebench_deps,
            )
            return (dt, idx, output_data)
        except Exception as e:
            # Return error information
            error_data = {
                "results": {dt: f"worker_error:\n{traceback.format_exc()}"},
                "compilation_time": 0,
                "run_time": 0,
                "compilation_failed": True,
                "run_failed": False,
                "compilation_errors": f"worker_error:\n{traceback.format_exc()}",
                "runtime_errors": None,
                "reexecute_failed": True
            }
            return (dt, idx, error_data)
        
        
    def _get_outputs(
        self, is_reference, data_type, test_case_idx, func_def=None, compiler_flags=None, compile_timeout=DEFAULT_COMPILE_TIMEOUT, run_timeout=DEFAULT_RUN_TIMEOUT, check=False, max_workers=None, verbose=0, reexecute=False,
        decompiled_deps=None, use_exebench_deps=True
    ) -> Dict[str, List[Any]]:
        """Get outputs for test cases with optional parallel execution.

        Args:
            is_reference: Whether this is a reference compilation
            data_type: 'synthetic', 'real', or 'both'
            test_case_idx: Index, list of indices, or None (for all) of test cases to run
            func_def: Function definition (None for reference, required for decompiled)
            compiler_flags: Optional compiler flags
            compile_timeout: Timeout for compilation (default: DEFAULT_COMPILE_TIMEOUT)
            run_timeout: Timeout for test execution (default: DEFAULT_RUN_TIMEOUT)
            check: if True, raise an error if the compilation or execution fails
            max_workers: Maximum number of parallel threads (None for sequential, -1 for all cores)
            verbose: Verbosity level for joblib (0=silent, 1=progress bar, 2=detailed)

        Returns:
            Dictionary mapping data type to list of outputs
        """
        if max_workers is None or max_workers == 1 or max_workers == 0: 
            # Use sequential implementation
            return self._get_outputs_sequential(
                is_reference=is_reference,
                data_type=data_type,
                test_case_idx=test_case_idx,
                func_def=func_def,
                compiler_flags=compiler_flags,
                compile_timeout=compile_timeout,
                run_timeout=run_timeout,
                check=check,
                reexecute=reexecute,
                decompiled_deps=decompiled_deps,
                use_exebench_deps=use_exebench_deps,
            )
        else:
            # Use parallel implementation
            return self._get_outputs_parallel(
                is_reference=is_reference,
                data_type=data_type,
                test_case_idx=test_case_idx,
                func_def=func_def,
                compiler_flags=compiler_flags,
                compile_timeout=compile_timeout,
                run_timeout=run_timeout,
                check=check,
                max_workers=max_workers,
                verbose=verbose,
                reexecute=reexecute,
                decompiled_deps=decompiled_deps,
                use_exebench_deps=use_exebench_deps,
            )

    def _get_outputs_sequential(
        self, is_reference, data_type, test_case_idx, func_def=None, compiler_flags=None, compile_timeout=DEFAULT_COMPILE_TIMEOUT, run_timeout=DEFAULT_RUN_TIMEOUT, check=False, reexecute=False,
        decompiled_deps=None, use_exebench_deps=True
    ) -> Dict[str, List[Any]]:
        """Get outputs for test cases.

        Args:
            is_reference: Whether this is a reference compilation
            data_type: 'synthetic', 'real', or 'both'
            test_case_idx: Index, list of indices, or None (for all) of test cases to run
            func_def: Function definition (None for reference, required for decompiled)
            compiler_flags: Optional compiler flags
            compile_timeout: Timeout for compilation (default: DEFAULT_COMPILE_TIMEOUT)
            run_timeout: Timeout for test execution (default: DEFAULT_RUN_TIMEOUT)

        Returns:
            Dictionary mapping data type to list of outputs
        """
        results = {
            "compilation_time": 0,
            "run_time": 0,
            "compilation_failed": False,
            "run_failed": False,
            "total_test_cases": 0,
            "total_exe_cache_hits": 0,
            "total_storage_cache_hits": 0,
            "pct_exe_cache_hits": 0,
            "pct_storage_cache_hits": 0,
            "compilation_errors": None,
            "runtime_errors": None,
            "reexecute_failed": None,
        }

        # Determine which test cases to run for each data type
        data_types = [data_type] if data_type != "both" else ["synthetic", "real"]

        for dt in data_types:
            if dt not in self.get_available_data_types():
                continue

            # Determine test case indices
            if test_case_idx is None:
                # Run all test cases
                data_dict = self.synthetic if dt == "synthetic" else self.real
                indices = range(len(data_dict["io_pairs"]["input"]))
            elif isinstance(test_case_idx, (list, tuple)):
                # Run specific test cases
                indices = test_case_idx
            else:
                # Run a single test case
                indices = [test_case_idx]

            # Run each test case
            dt_results = {}
            for idx in indices:
                output_data = self._compile_and_run_single_test_case(
                    is_reference=is_reference,
                    data_type=[dt],
                    test_case_idx=idx,
                    func_def=func_def,
                    compiler_flags=compiler_flags,
                    compile_timeout=compile_timeout,
                    run_timeout=run_timeout,
                    check=check,
                    reexecute=reexecute,
                    decompiled_deps=decompiled_deps,
                    use_exebench_deps=use_exebench_deps,
                )
                output = output_data["results"]
                compilation_time = output_data["compilation_time"]
                run_time = output_data["run_time"]
                compilation_failed = output_data["compilation_failed"]
                run_failed = output_data["run_failed"]
                
                results["compilation_time"] += compilation_time
                results["run_time"] += run_time
                ## if any of the test cases failed, set the overall compilation and run failed to True
                results["compilation_failed"] = results["compilation_failed"] or compilation_failed
                results["run_failed"] = results["run_failed"] or run_failed
                results["compilation_errors"] = results["compilation_errors"] or output_data["compilation_errors"]
                results["runtime_errors"] = results["runtime_errors"] or output_data["runtime_errors"]
                results["reexecute_failed"] = results["reexecute_failed"] or output_data["reexecute_failed"]
                if dt in output:
                    dt_results[str(idx)] = output[dt]            
                    
            results["total_test_cases"] += len(indices)
            results["total_exe_cache_hits"] += self.exe_cache_hits
            results["total_storage_cache_hits"] += self.storage_cache_hits
                    
            self.reset_cache_hits()

            if dt_results != {}:
                results[dt] = dt_results
                
        results["pct_exe_cache_hits"] = results["total_exe_cache_hits"] / results["total_test_cases"] * 100.0
        results["pct_storage_cache_hits"] = results["total_storage_cache_hits"] / results["total_test_cases"] * 100.0


        return results


    def _get_outputs_parallel(
        self, is_reference, data_type, test_case_idx, func_def=None, compiler_flags=None, compile_timeout=DEFAULT_COMPILE_TIMEOUT, run_timeout=DEFAULT_RUN_TIMEOUT, check=False, max_workers=None, verbose=0, reexecute=False,
        decompiled_deps=None, use_exebench_deps=True
    ) -> Dict[str, List[Any]]:
        """Get outputs for test cases using parallel execution.

        Args:
            is_reference: Whether this is a reference compilation
            data_type: 'synthetic', 'real', or 'both'
            test_case_idx: Index, list of indices, or None (for all) of test cases to run
            func_def: Function definition (None for reference, required for decompiled)
            compiler_flags: Optional compiler flags
            compile_timeout: Timeout for compilation (default: DEFAULT_COMPILE_TIMEOUT)
            run_timeout: Timeout for test execution (default: DEFAULT_RUN_TIMEOUT)
            check: if True, raise an error if the compilation or execution fails
            max_workers: Maximum number of parallel threads (None for sequential, -1 for all cores)
            verbose: Verbosity level for joblib (0=silent, 1=progress bar, 2=detailed)

        Returns:
            Dictionary mapping data type to list of outputs
        """
        results = {
            "compilation_time": 0,
            "run_time": 0,
            "compilation_failed": False,
            "run_failed": False,
            "total_test_cases": 0,
            "total_exe_cache_hits": 0,
            "total_storage_cache_hits": 0,
            "pct_exe_cache_hits": 0,
            "pct_storage_cache_hits": 0,
            "compilation_errors": None,
            "runtime_errors": None,
            "reexecute_failed": None,
        }

        # Determine which test cases to run for each data type
        data_types = [data_type] if data_type != "both" else ["synthetic", "real"]

        # Collect all tasks for parallel execution
        tasks = []
        for dt in data_types:
            if dt not in self.get_available_data_types():
                continue

            # Determine test case indices
            if test_case_idx is None:
                # Run all test cases
                data_dict = self.synthetic if dt == "synthetic" else self.real
                indices = range(len(data_dict["io_pairs"]["input"]))
            elif isinstance(test_case_idx, (list, tuple)):
                # Run specific test cases
                indices = test_case_idx
            else:
                # Run a single test case
                indices = [test_case_idx]

            # Create tasks for this data type
            for idx in indices:
                task_args = (is_reference, dt, idx, func_def, compiler_flags, 
                           compile_timeout, run_timeout, check, reexecute, decompiled_deps, use_exebench_deps)
                tasks.append(task_args)
                
            results["total_test_cases"] += len(indices)

        # Execute tasks using joblib
        if max_workers is None or max_workers == 1 or len(tasks) == 1:
            # Sequential execution
            task_results = [self._run_single_test_case_worker(task_args) for task_args in tasks]
        else:
            # Parallel execution using joblib
            task_results = Parallel(
                n_jobs=max_workers,
                backend='threading',
                verbose=verbose
            )(
                delayed(self._run_single_test_case_worker)(task_args) 
                for task_args in tasks
            )

        # Aggregate results from all tasks
        dt_results_dict = {}
        for dt, idx, output_data in task_results:
            if dt not in dt_results_dict:
                dt_results_dict[dt] = {}
                
            output = output_data["results"]
            compilation_time = output_data["compilation_time"]
            run_time = output_data["run_time"]
            compilation_failed = output_data["compilation_failed"]
            run_failed = output_data["run_failed"]
            
            # Aggregate timing and error data (sequential after all threads complete)
            results["compilation_time"] += compilation_time
            results["run_time"] += run_time
            results["compilation_failed"] = results["compilation_failed"] or compilation_failed
            results["run_failed"] = results["run_failed"] or run_failed
            results["compilation_errors"] = results["compilation_errors"] or output_data["compilation_errors"]
            results["runtime_errors"] = results["runtime_errors"] or output_data["runtime_errors"]
            results["reexecute_failed"] = results["reexecute_failed"] or output_data["reexecute_failed"]
            
            if dt in output:
                dt_results_dict[dt][str(idx)] = output[dt]

        # Add non-empty results to final results
        for dt, dt_results in dt_results_dict.items():
            if dt_results:
                results[dt] = dt_results
                
        # Aggregate cache hits (these are collected from the instance after all tasks complete)
        results["total_exe_cache_hits"] += self.exe_cache_hits
        results["total_storage_cache_hits"] += self.storage_cache_hits
        self.reset_cache_hits()
                
        results["pct_exe_cache_hits"] = results["total_exe_cache_hits"] / results["total_test_cases"] * 100.0
        results["pct_storage_cache_hits"] = results["total_storage_cache_hits"] / results["total_test_cases"] * 100.0


        return results

    def get_reference_outputs(
        self, data_type="both", test_case_idx=None, compiler_flags=None, compile_timeout=DEFAULT_COMPILE_TIMEOUT, run_timeout=DEFAULT_RUN_TIMEOUT, check=False, max_workers=None, verbose=0, reexecute=False
    ) -> Dict[str, Any]:
        """Get outputs from reference implementation.

        Args:
            data_type: 'synthetic', 'real', or 'both'
            test_case_idx: Optional index of test case to run (None for all)
            compiler_flags: Optional compiler flags
            compile_timeout: Timeout for compilation (default: DEFAULT_COMPILE_TIMEOUT)
            run_timeout: Timeout for test execution (default: DEFAULT_RUN_TIMEOUT)
            check: if True, raise an error if the compilation or execution fails
            max_workers: Maximum number of parallel threads (None for sequential, -1 for all cores)
            verbose: Verbosity level for joblib (0=silent, 1=progress bar, 2=detailed)

        Returns:
            Dictionary mapping data type to outputs
        """
        return self._get_outputs(
            is_reference=True,
            data_type=data_type,
            test_case_idx=test_case_idx,
            compiler_flags=compiler_flags,
            compile_timeout=compile_timeout,
            run_timeout=run_timeout,
            check=check,
            max_workers=max_workers,
            verbose=verbose,
            reexecute=reexecute,
        )

    def get_decompiled_outputs(
        self, decompiled_func, data_type="both", test_case_idx=None, compiler_flags=None, compile_timeout=DEFAULT_COMPILE_TIMEOUT, run_timeout=DEFAULT_RUN_TIMEOUT, check=False, max_workers=None, verbose=0, 
        reexecute=False, decompiled_deps=None, use_exebench_deps=True
    ) -> Dict[str, Any]:
        """Get outputs from decompiled implementation.

        Args:
            decompiled_func: Decompiled function definition
            data_type: 'synthetic', 'real', or 'both'
            test_case_idx: Optional index of test case to run (None for all)
            compiler_flags: Optional compiler flags
            compile_timeout: Timeout for compilation (default: DEFAULT_COMPILE_TIMEOUT)
            run_timeout: Timeout for test execution (default: DEFAULT_RUN_TIMEOUT)
            check: if True, raise an error if the compilation or execution fails
            max_workers: Maximum number of parallel threads (None for sequential, -1 for all cores)
            verbose: Verbosity level for joblib (0=silent, 1=progress bar, 2=detailed)
            decompiled_deps: Optional decompiled dependencies to use
            use_exebench_deps: Whether to use exebench dependencies (default: True)

        Returns:
            Dictionary mapping data type to outputs
        """
        return self._get_outputs(
            is_reference=False,
            data_type=data_type,
            test_case_idx=test_case_idx,
            func_def=decompiled_func,
            compiler_flags=compiler_flags,
            compile_timeout=compile_timeout,
            run_timeout=run_timeout,
            check=check,
            max_workers=max_workers,
            verbose=verbose,    
            reexecute=reexecute,
            decompiled_deps=decompiled_deps,
            use_exebench_deps=use_exebench_deps,
        )

    def _run_test_case(self, executable, test_case, run_timeout=DEFAULT_RUN_TIMEOUT) -> Any:
        """Run a single test case.

        Args:
            executable: Path to the executable
            test_case: Test case to run

        Returns:
            Output from the test case
        """
        # Convert test case to dictionary if needed

        # import pdb; pdb.set_trace()
        input_dict = exebench_dict_to_dict(test_case)

        # Create temporary input file
        with tempfile.NamedTemporaryFile(mode="w+", suffix=".json", delete=False) as f:
            input_path = f.name
            json.dump(input_dict, f)

        # Create output file path
        output_path = input_path.replace(".json", "-out.json")

        # Resource limits from environment variables (with sensible defaults)
        max_mem_mb = int(os.environ.get("EXEBENCH_MAX_MEM_MB", 50))  # 50 MB default
        max_mem_bytes = max_mem_mb * 1024 * 1024
        max_cpu_seconds = int(os.environ.get("EXEBENCH_MAX_CPU_SEC", 20))  # 20 seconds CPU time
        max_nproc = int(os.environ.get("EXEBENCH_MAX_NPROC", 5))  # 5 processes

        import signal

        def set_limits():
            # Set memory limit
            resource.setrlimit(resource.RLIMIT_AS, (max_mem_bytes, max_mem_bytes))
            # Set CPU time limit
            resource.setrlimit(resource.RLIMIT_CPU, (max_cpu_seconds, max_cpu_seconds))
            # Set number of processes limit
            resource.setrlimit(resource.RLIMIT_NPROC, (max_nproc, max_nproc))
            # Start new process group
            os.setsid()

        try:
            # Run the executable
            cmd = [str(executable), str(input_path), str(output_path)]
            process = None
            try:
                process = subprocess.Popen(
                    cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    preexec_fn=set_limits,
                )
                try:
                    stdout, stderr = process.communicate(timeout=run_timeout)
                except subprocess.TimeoutExpired:
                    # Kill the whole process group
                    if process and process.pid:
                        try:
                            os.killpg(os.getpgid(process.pid), signal.SIGKILL)
                        except Exception as kill_exc:
                            logger.error(f"Failed to kill process group: {kill_exc}")
                    raise TimeoutError(f"Test case execution timed out after {run_timeout} seconds for function '{self.func_name}'")
                if process.returncode != 0:
                    raise RuntimeError(f"Test case process failed with return code {process.returncode}.\nstdout: {stdout.decode('utf-8')}\nstderr: {stderr.decode('utf-8')}")
            except Exception as e:
                raise  # Will be caught below

            # Read the output
            with open(output_path, "r") as f:
                output = json.load(f)

            return output
        except Exception as e:
            # Get test case content for logging
            test_case_str = json.dumps(test_case, indent=2)

            logger.debug(
                f"Error running test case for '{self.func_name}': "
                f"Command '{cmd}' returned {type(e).__name__}: {e}. "
                f"stderr: {getattr(e, 'stderr', b'').decode('utf-8') if hasattr(e, 'stderr') else 'None'} "
                f"stdout: {getattr(e, 'stdout', b'').decode('utf-8') if hasattr(e, 'stdout') else 'None'} "
                f"(executable={executable}, input_path={input_path}, output_path={output_path})\n"
            )
            raise RuntimeError(
                f"reference_output_error:\n"
                f"Command '{cmd}' returned {type(e).__name__}: {e}\n"
                f"stderr: {getattr(e, 'stderr', b'').decode('utf-8') if hasattr(e, 'stderr') else 'None'}\n"
            ) from e
        finally:
            # Clean up temporary files
            if os.path.exists(input_path):
                os.remove(input_path)
            if os.path.exists(output_path):
                os.remove(output_path)
                
                
    def _compare_single_output(self, reference_output, decompiled_output):
        """Compare a single output between reference and decompiled implementations."""
        return diff_io(reference_output, decompiled_output)

    def _compare_outputs_io(
        self, reference_output_dict, decompiled_output_dict, subset_keys=None
    ) -> Tuple[bool, float, Dict]:
        """Compare outputs between reference and decompiled implementations.

        Args:
            reference_outputs: Outputs from reference implementation
            decompiled_outputs: Outputs from decompiled implementation

        Returns:
            Tuple of (success, percentage, comparison_data)
        """
        if subset_keys is not None:
            if not (all(k in reference_output_dict for k in subset_keys) 
                    and all(k in decompiled_output_dict for k in subset_keys)):
                raise ValueError(f"Subset keys {subset_keys} not found in reference or decompiled outputs")
            reference_output_dict = {k: v for k, v in reference_output_dict.items() if k in subset_keys}
            decompiled_output_dict = {k: v for k, v in decompiled_output_dict.items() if k in subset_keys}
            if len(reference_output_dict) != len(decompiled_output_dict):
                raise ValueError(f"Subset keys {subset_keys} not found in reference or decompiled outputs")
            
        if len(reference_output_dict) != len(decompiled_output_dict):
            return (
                False,
                0.0,
                {
                    "error": "Mismatched number of outputs",
                    "comparisons": [],
                    "correct": 0,
                    "incorrect": len(reference_output_dict),
                    "total": len(reference_output_dict),
                },
            )
            
        # Compare each output
        correct = 0
        incorrect = 0
        comparison_data = []
        
        # import pdb; pdb.set_trace()

        for k, ref_output in reference_output_dict.items():
            dec_output = decompiled_output_dict[k]
            is_equal = self._compare_single_output(ref_output, dec_output)
            comparison_data.append(
                {
                    "key": k,
                    "match": is_equal,
                    "reference": ref_output,
                    "decompiled": dec_output,
                }
            )
            if is_equal:
                correct += 1
            else:
                incorrect += 1

        # Calculate percentage
        if len(reference_output_dict) == 0:
            percentage = 100.0
        else:
            percentage = correct / len(reference_output_dict) * 100.0

        # Overall success
        all_correct = (incorrect == 0)

        return (
            all_correct,
            percentage,
            {
                "error": "NA", 
                "comparisons": comparison_data,
                "correct": correct,
                "incorrect": incorrect,
                "total": len(reference_output_dict),
            },
        )
        
        
    def compare_outputs(self, reference_output, decompiled_output, data_type="both", subset_keys=None):
        """Compare outputs between reference and decompiled implementations.
        
        Args:
            reference_output: Reference output, dict of "real": {"0": output, "1": output, ...}, "synthetic": {"0": output, "1": output, ...}
            decompiled_output: Decompiled output, dict of "real": {"0": output, "1": output, ...}, "synthetic": {"0": output, "1": output, ...}
            data_type: 'synthetic', 'real', or 'both'
            subset_keys: Optional list of keys to compare

        """
        if data_type == "both":
            data_types = ["synthetic", "real"]
        else:
            data_types = [data_type]
            

        n_correct = 0
        n_incorrect = 0
        n_total = 0
        comparison_data = {}
        for data_type in data_types:
            if data_type not in reference_output or data_type not in decompiled_output:
                continue
            # import pdb; pdb.set_trace()
            ok, percentage, comparison_data = self._compare_outputs_io(reference_output[data_type], decompiled_output[data_type], subset_keys)
            incorrect = comparison_data["incorrect"]
            total = comparison_data["total"]
            n_correct += comparison_data["correct"]
            n_incorrect += incorrect
            n_total += total
            comparison_data[data_type] = comparison_data["comparisons"]
            
        # print(f"n_correct: {n_correct}, n_incorrect: {n_incorrect}, n_total: {n_total}")
            
        assert n_correct + n_incorrect == n_total, f"n_correct + n_incorrect != n_total: {n_correct} + {n_incorrect} != {n_total}"
        compilation_failed = decompiled_output["compilation_failed"]
        run_failed = decompiled_output["run_failed"]
        
        percentage = n_correct / n_total * 100.0
        
        if compilation_failed or run_failed:
            assert percentage < 100.0, f"percentage >= 100.0 when compilation_failed or run_failed: {percentage}, decompiled_output: {decompiled_output}"
            assert n_correct != n_total, f"n_correct == n_total when compilation_failed or run_failed: {n_correct} == {n_total}, decompiled_output: {decompiled_output}"
        
        return (n_correct == n_total, percentage, {
            "compilation_failed": decompiled_output["compilation_failed"],
            "run_failed": decompiled_output["run_failed"],
            "correct": n_correct,
            "incorrect": n_incorrect,
            "total": n_total,
            "percentage": percentage,
            "comparison_data": comparison_data,
        })
        
        
    def _evaluate(self, decompiled_func, decompiled_func_asm, reference_func, reference_func_asm, reference_output, decompiled_output, evaluated_bytes_dict, data_type="both", subset_keys=None, skip_execution=False): 
        """Evaluate decompiled function against reference implementation.
        
        Args:
            decompiled_func: Decompiled function definition
            reference_output: Reference output
            decompiled_output: Decompiled output    
            data_type: 'synthetic', 'real', or 'both'
            subset_keys: Optional list of keys to compare
        
        """
        if skip_execution:
            io_comparison_data = compile_and_link_failed = compile_and_link_errors = runtime_errors = reexecute_failed = None
            io_percentage = 0.0
            io_correct = False
            run_failed = True 
        else:
            io_correct, io_percentage, io_comparison_data = self.compare_outputs(reference_output, decompiled_output, data_type, subset_keys)
            compile_and_link_failed = decompiled_output["compilation_failed"]
            run_failed = decompiled_output["run_failed"]
            compile_and_link_errors = decompiled_output["compilation_errors"]
            runtime_errors = decompiled_output["runtime_errors"]
            reexecute_failed = decompiled_output["reexecute_failed"]
            
        c_dist = calculate_normalized_edit_distance_c(decompiled_func, reference_func)
        asm_dist = calculate_normalized_edit_distance_asm(decompiled_func_asm, reference_func_asm)
        
        return {
            "io_correct": io_correct,
            "io_percentage": io_percentage,
            "io_comparison_data": io_comparison_data,
            "compile_and_link_failed": compile_and_link_failed,
            "compile_and_link_errors": compile_and_link_errors,
            "run_failed": run_failed,
            "runtime_errors": runtime_errors,
            "reexecute_failed": reexecute_failed,
            "c_dist": c_dist,
            "asm_dist": asm_dist,
            "reference_func_asm": reference_func_asm,
            "decompiled_func_asm": decompiled_func_asm,
            "reference_func": reference_func,
            "decompiled_func": decompiled_func,
            "decompiled_output": decompiled_output,
            **evaluated_bytes_dict,
            ## Let's not include the output to save space, but we could always modify if desired for feedback 
            # "reference_output": reference_output,
            # "decompiled_output": decompiled_output,
        }
        
    def evaluate(self, decompiled_func, reference_output = None, reference_asm = None, 
                 optimize_level="-O0", compiler_flags="", data_type="both", subset_keys=None, 
                 max_workers=None, verbose=0, skip_execution=False, reexecute=False, 
                 eval_stripped_bytes=True, override_func_name=None, 
                 function_name_strategy="reference", decompiled_func_name=None, exec_use_ref_func_name=False,
                 decompiled_deps=None, use_exebench_deps=True): 
        """Evaluate decompiled function against reference implementation.
        
        Args:
            decompiled_func: Decompiled function definition
            reference_output: Optional pre-computed reference output
            reference_asm: Optional pre-computed reference assembly
            optimize_level: Optimization level to use for compilation
            compiler_flags: Additional compiler flags
            data_type: 'synthetic', 'real', or 'both'
            subset_keys: Optional list of keys to compare
            max_workers: Maximum number of parallel threads (None for sequential, -1 for all cores)
            verbose: Verbosity level for joblib (0=silent, 1=progress bar, 2=detailed)
            decompiled_deps: Optional decompiled dependencies to use
            use_exebench_deps: Whether to use exebench dependencies (default: True)
        """
        
        assert function_name_strategy in ["reference", "tree_sitter_extract", "predict"]
        if function_name_strategy == "predict": 
            assert decompiled_func_name is not None, "decompiled_func_name is required for predict function name strategy"
        

        if skip_execution:
            reference_output = None
            decompiled_output = None
        else:
            if reference_output is None:
                reference_output = self.get_reference_outputs(data_type=data_type, max_workers=max_workers, verbose=verbose, reexecute=reexecute)
                
            if exec_use_ref_func_name:
                # exec_decompiled_func, _ = self._replace_stripped_func_name_deps(decompiled_func, decompiled_deps=decompiled_deps, use_exebench_deps=use_exebench_deps, verbose=verbose)
                renamed_decompiled_func, _ = byte_dist.replace_function_name(decompiled_func.encode('utf-8'), self.func_name)
            else: 
                renamed_decompiled_func = decompiled_func ## use the decompiled function name
            decompiled_output = self.get_decompiled_outputs(renamed_decompiled_func, 
                                                            data_type=data_type, 
                                                            compiler_flags=f"{optimize_level} {compiler_flags}", 
                                                            max_workers=max_workers, verbose=verbose, reexecute=reexecute, 
                                                            decompiled_deps=decompiled_deps, use_exebench_deps=use_exebench_deps) 
            
        if reference_asm is None: 
            reference_asm = self.get_disassembly(data_type=data_type, compiler_flags=f"{optimize_level} {compiler_flags}")
        
        if decompiled_output is not None and decompiled_output["compilation_failed"] == False:
            try: 
                decompiled_asm = self.get_disassembly(data_type=data_type, is_reference=False, func_def=decompiled_func, 
                                                      compiler_flags=f"{optimize_level} {compiler_flags}", 
                                                      decompiled_deps=decompiled_deps, use_exebench_deps=use_exebench_deps)
            except Exception as e:
                logger.warning(f"Failed to get disassembly for decompiled function: {e}")
                decompiled_asm = ""
        else:
            decompiled_asm = ""
            
        # object_bytes_dict = self.obtain_object_bytes(decompiled_func, compiler_flags, DEFAULT_COMPILE_TIMEOUT, eval_stripped_bytes=eval_stripped_bytes, override_func_name=override_func_name)
        evaluated_bytes_dict = self.evaluate_byte_dist(data_type, decompiled_func, eval_stripped_bytes=eval_stripped_bytes, compiler_flags=f"{optimize_level} {compiler_flags}", 
                                                        # override_deps=override_deps, 
                                                        use_exebench_deps=use_exebench_deps, 
                                                        override_func_name=override_func_name, 
                                                        function_name_strategy=function_name_strategy, decompiled_func_name=decompiled_func_name, 
                                                        decompiled_deps=decompiled_deps,
                                                        return_disassembly=True)
        
        return self._evaluate(decompiled_func, decompiled_asm, self.func_def, reference_asm, reference_output, decompiled_output, evaluated_bytes_dict, data_type, subset_keys, skip_execution)

    def _get_executable(
        self,
        data_type=None,
        test_case_idx=0,
        is_reference=True,
        func_def=None,
        compiler_flags=None,
        decompiled_deps=None,
        use_exebench_deps=True,
    ):
        """Get executable path, compiling if necessary.

        Args:
            data_type: 'synthetic', 'real', or None (uses first available)
            test_case_idx: Index of test case to use
            is_reference: Whether to use reference implementation
            func_def: Function definition (required if is_reference=False)
            compiler_flags: Optional compiler flags
            decompiled_deps: Optional decompiled dependencies to use
            use_exebench_deps: Whether to use exebench dependencies (default: True)

        Returns:
            Path to executable
        """
        # Determine data type if not specified
        if data_type is None:
            available_types = self.get_available_data_types()
            if "real" in available_types:
                data_type = "real"
            elif "synthetic" in available_types:
                data_type = "synthetic"
            else:
                raise ValueError("No data types available")

        # Compile the executable (will use cache if available)
        executables = self._compile(
            data_type=data_type,
            compiler_flags=compiler_flags,
            dummy_func_idx=test_case_idx,
            is_reference=is_reference,
            func_def=func_def,
            decompiled_deps=decompiled_deps,
            use_exebench_deps=use_exebench_deps,
        )

        if data_type not in executables:
            raise ValueError(f"Failed to compile executable for data type {data_type}")

        return executables[data_type]

    def get_range(
        self,
        data_type=None,
        test_case_idx=0,
        is_reference=True,
        func_def=None,
        compiler_flags=None,
        binary_path=None,
        decompiled_deps=None,
        use_exebench_deps=True,
    ) -> Dict[str, int]:
        """Get the start and end addresses of the function.

        Args:
            data_type: 'synthetic', 'real', or None (uses first available)
            test_case_idx: Index of test case to use (default: 0)
            is_reference: Whether to use reference implementation
            func_def: Function definition (required if is_reference=False)
            compiler_flags: Optional compiler flags
            binary_path: Optional path to executable (overrides other parameters)
            decompiled_deps: Optional decompiled dependencies to use
            use_exebench_deps: Whether to use exebench dependencies (default: True)

        Returns:
            Dictionary with 'start' and 'end' addresses (as integers)
        """
        if binary_path is None:
            binary_path = self._get_executable(
                data_type=data_type,
                test_case_idx=test_case_idx,
                is_reference=is_reference,
                func_def=func_def,
                compiler_flags=compiler_flags,
                decompiled_deps=decompiled_deps,
                use_exebench_deps=use_exebench_deps,
            )

        # adjust to avoid builtins
        func_name = avoid_builtin_conflicts_name(self.func_name)

        return self._get_function_range(binary_path, func_name)

    def _get_function_range(self, executable, func_name) -> Dict[str, int]:
        """Get the start and end addresses of a specific function.

        Args:
            executable: Path to executable
            func_name: Name of function to get range for

        Returns:
            Dictionary with 'start' and 'end' addresses (as integers)
        """
        # Try nm -S first (shows sizes directly)
        try:
            cmd = f"nm -S {executable}"
            result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
            
            if result.returncode == 0:
                stdout = result.stdout.strip()
                for line in result.stdout.strip().split('\n'):
                    parts = line.split()
                    if len(parts) >= 4 and parts[2] in ['T', 't'] and parts[3] == func_name:
                            addr = int(parts[0], 16)
                            size = int(parts[1], 16)
                            ghidra_start = addr
                            ghidra_end = addr + size
                            return {'start': ghidra_start, 'end': ghidra_end}
            else: 
                stdout = result.stderr.strip()
        except Exception as e:
            stdout = traceback.format_exc()
            logger.warning(f"nm -S failed for {executable}: {e}")
        
        raise RuntimeError(f"Failed to get function range for {func_name} using nm -S; output: {stdout}")
    
    
    def _get_func_ranges(self, executable) -> List[Dict[str, int]]:
        func_ranges = []
        try: 
            cmd = f"nm -S {executable}"
            result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
            if result.returncode == 0:
                stdout = result.stdout.strip()
                for line in result.stdout.strip().split('\n'):
                    parts = line.split()
                    if len(parts) >= 4 and parts[2] in ['T', 't']: 
                        addr = int(parts[0], 16)
                        size = int(parts[1], 16)
                        func_name = parts[3]
                        start = addr
                        end = addr + size
                        func_ranges.append({'start': start, 'end': end, 'func_name': func_name})
            else: 
                stderr = result.stderr.strip()
                raise RuntimeError(f"Failed to get function ranges for {executable}: {stderr}")
        except Exception as e:
            stderr = traceback.format_exc()
            raise RuntimeError(f"Failed to get function ranges for {executable}: {stderr}")
        
        if len(func_ranges) == 0:
            raise RuntimeError(f"No function ranges found for {executable}")
        
        return func_ranges
    
    def parse_symtab(self, executable) -> Dict[str, Dict]:
        """Parse all symbols from the executable's symbol table using nm.
        
        Returns a dict keyed by symbol name, with each value containing:
            - addr: int address (or None for undefined symbols)
            - size: int size (or None if not reported)
            - sym_type: single-char nm type code (T, B, D, R, etc.)
        """
        symbols = {}
        cmd = f"nm -S {executable}"
        try:
            result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
            if result.returncode != 0:
                raise RuntimeError(f"nm failed for {executable}: {result.stderr.strip()}")
            for line in result.stdout.strip().split('\n'):
                if not line.strip():
                    continue
                parts = line.split()
                if len(parts) == 4:
                    # addr size type name
                    hex_addr = str(parts[0])
                    addr = int(parts[0], 16)
                    size = int(parts[1], 16)
                    sym_type = parts[2]
                    name = parts[3]
                    symbols[name] = {'addr': addr, 'size': size, 'sym_type': sym_type, 'hex_addr': hex_addr}
                # elif len(parts) == 3:
                #     # addr type name  (no size reported)
                #     try:
                #         addr = int(parts[0], 16)
                #         hex_addr = parts[0]
                #     except ValueError:
                #         addr = None
                #     size = None
                #     sym_type = parts[1]
                #     name = parts[2]
                # elif len(parts) == 2:
                #     # undefined symbols: "U name" or "w name"
                #     addr = None
                #     size = None
                #     sym_type = parts[0]
                #     name = parts[1]
                else:
                    continue
        except RuntimeError:
            raise
        except Exception as e:
            raise RuntimeError(f"Failed to parse symtab for {executable}: {traceback.format_exc()}")
        
        if len(symbols) == 0:
            raise RuntimeError(f"No symbols found for {executable}")
        
        return symbols
    
    # def _replace_stripped_func_name(self, decompiled_func, verbose=False): 
        
    #     # if override_deps is not None:
    #     #     decompiled_func = build_header_source_target(override_deps, decompiled_func, "deps_first")
        
    #     # is_synthetic = False if self.real["available"] else True ## if real is available, then we are compiling for the synthetic data type
    #     # data_dict = self.synthetic if is_synthetic else self.real
    #     # deps = data_dict["deps"]    
    #     # deps = deps if deps else "" ## sometimes deps is None
    #     # deps = avoid_builtin_conflicts_content(deps)
    
    #     # # now clean any deps from the decompiled_func line by line 
    #     # decompiled_func_lines = decompiled_func.split("\n")
    #     # new_decompiled_func_lines = []
    #     # deps_lines = [l.strip() for l in deps.split("\n")]
    #     # for line in decompiled_func_lines:
    #     #     if line.strip() in deps_lines:
    #     #         continue ## skip this line
    #     #     else:
    #     #         new_decompiled_func_lines.append(line)
    #     # new_decompiled_func = "\n".join(new_decompiled_func_lines)
        
    #     ## now we should replace the function name with the reference self.func_name
    #     replaced_decompiled_func, old_name = byte_dist.replace_function_name(new_decompiled_func.encode('utf-8'), self.func_name)
    #     if old_name is None and verbose:
    #         logging.warning(f"Failed to replace function name with {self.func_name} in decompiled function: {new_decompiled_func}")

    #     return replaced_decompiled_func, old_name
        
            

    def get_disassembly_by_range(
        self,
        executable,
        func_range,
        disassemble_timeout=DEFAULT_DISASSEMBLE_TIMEOUT,
    ) -> str:
        """Get disassembly for a function using its address range.

        Args:
            executable: Path to executable
            func_range: Dictionary with 'start' and 'end' addresses (as returned by get_range)
            disassemble_timeout: Timeout for disassembly operation

        Returns:
            Disassembly string for the specified address range
        """
        start_addr = func_range['start']
        end_addr = func_range['end']
        
        # Convert addresses to hex format for objdump
        start_hex = f"0x{start_addr:x}"
        end_hex = f"0x{end_addr:x}"
        
        cmd = f"objdump -d --start-address={start_hex} --stop-address={end_hex} {executable}"
        try:
            process = subprocess.Popen(
                cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE
            )
            stdout, stderr = process.communicate(timeout=disassemble_timeout)
        except subprocess.TimeoutExpired:
            process.kill()
            raise TimeoutError(f"Disassembly timed out after {disassemble_timeout} seconds for range {start_hex}-{end_hex}")

        if process.returncode != 0:
            raise RuntimeError(
                f"Failed to disassemble range {start_hex}-{end_hex}: {stderr.decode('utf-8')}"
            )

        return stdout.decode("utf-8")

    def get_disassembly(self, *args, **kwargs):
        executable = self._get_executable(*args, **kwargs)
        return self.get_disassembly_by_range(executable, func_range=self.get_range(*args, **kwargs))

    def get_bytes(self, *args, **kwargs):
        executable = self._get_executable(*args, **kwargs)
        return self.get_bytes_by_range(executable, func_range=self.get_range(*args, **kwargs))
    
    
    def _compile_to_object_file(self, decompiled_func, is_synthetic, 
                                compiler_flags, compiler_type="gcc", decompiled_deps=None, use_exebench_deps=True, compile_timeout=DEFAULT_COMPILE_TIMEOUT): 
         
        decompiled_func = no_inline(decompiled_func)
        if getattr(self, "keep_static_used", False):  # Juliet pipeline only (see __init__)
            decompiled_func = ensure_used_attribute(decompiled_func)
        decompiled_func = avoid_builtin_conflicts_content(decompiled_func)
        # Select data source
        data_dict = self.synthetic if is_synthetic else self.real
        
        # Create a temporary directory for compilation artifacts
        output_dir = tempfile.mkdtemp(prefix="decompile_")
        os.chmod(output_dir, 0o755)
        self._temp_dirs.append(output_dir)
        
        impl_str = "// No implementation assembly; potentially compilation failed before the assembly was generated"
        
        return_dict = {
            "impl_str": None, 
            "object_file_path": None,
            "stripped_object_file_path": None,
            "compilation_failed": None, 
            "compilation_errors": None,
        }
        
    
        # Extract components
        # deps = override_deps if override_deps != None else data_dict["deps"]
        # deps = deps if deps else "" ## sometimes deps is None
        # deps = avoid_builtin_conflicts_content(deps)
        deps = self._build_deps(data_dict, decompiled_deps, use_exebench_deps)
        func_signature = self.func_head_types
        func_signature = avoid_builtin_conflicts_content(func_signature)
                            
        flags = compiler_flags or "-O0"
                    
            # Step 1: Write the implementation file, compile
        impl_file_path = os.path.join(output_dir, "impl.c")
        impl_obj_file_path = os.path.join(output_dir, "impl.o")
        
        
        impl_str = f"""
// Forward declarations and type definitions
{deps}

// Function implementation
{decompiled_func}
"""

        
        logger.debug(f"Compiling decompiled implementation: {impl_str}")
        
        return_dict["impl_str"] = impl_str
        return_dict["object_file_path"] = Path(impl_obj_file_path)
        
        try: 
        
            with open(impl_file_path, "w") as f:
                f.write(impl_str)
                
        except Exception as e:
            return_dict["compilation_failed"] = True
            return_dict["compilation_errors"] = f"Unexpected error during writing implementation file: {e}"
            return return_dict
            
        # Step 2: Compile the implementation file to object file
        impl_cmd = f"{compiler_type} -c -fcommon {flags} -o {impl_obj_file_path} {impl_file_path}"
        try:
            assert os.path.exists(impl_file_path), f"Implementation file {impl_file_path} does not exist"
            subprocess.run(impl_cmd, shell=True, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=compile_timeout)
            return_dict["compilation_failed"] = False
            return_dict["object_file_path"] = Path(impl_obj_file_path)
            return return_dict
        except subprocess.TimeoutExpired:
            return_dict["compilation_failed"] = True
            return_dict["compilation_errors"] = f"Compilation timed out after {compile_timeout} seconds for function"
            return return_dict
        except subprocess.CalledProcessError as e:
            return_dict["compilation_failed"] = True
            return_dict["compilation_errors"] = f"Compilation failed for function: {e.stderr.decode('utf-8')}"
            return return_dict
        except Exception as e:
            return_dict["compilation_failed"] = True
            return_dict["compilation_errors"] = f"Unexpected error during compilation: {e}"
            return return_dict
        
        raise NotImplementedError("Should not reach here")
            

    def obtain_object_bytes(self, decompiled_func, compiler_flags, compiler_type="gcc", compile_timeout=DEFAULT_COMPILE_TIMEOUT, 
                            eval_stripped_bytes=True, decompiled_deps=None, use_exebench_deps=True, 
                            override_func_name=None, return_disassembly=False): 
        
        assert compiler_type in ["gcc", "clang"]
        
        if override_func_name is None:
            logging.critical(f"Override func name is None, using self.func_name: {self.func_name}... this should not happen")
            override_func_name = self.func_name
            
        result = {
            "compilation_failed": None,
            "compilation_errors": None,
            "object_file_path": None,
            "stripped_object_file_path": None,
            "function_range": None,
            "bytes": b"",
            "stripped_bytes": b"",
            "hexdump_bytes": None,
            "hexdump_stripped_bytes": None,
            "reloc_dict": {}, 
            "disassembly": None,
            "stripped_disassembly": None,
            
        }
    

        is_synthetic = False if self.real["available"] else True ## if real is available, then we are compiling for the synthetic data type
        
        object_compile_dict = self._compile_to_object_file(decompiled_func, is_synthetic, compiler_flags, compiler_type=compiler_type, decompiled_deps=decompiled_deps, use_exebench_deps=use_exebench_deps, compile_timeout=compile_timeout)
        object_file_path = object_compile_dict["object_file_path"]
        result.update(object_compile_dict)
        if result["compilation_failed"]:
            return result
        
        func_name = override_func_name if override_func_name else self.func_name
        
        try: 
            ## We probably don't need this 
            # function_range = self._get_function_range(object_file_path, func_name)
            func_ranges = self._get_func_ranges(object_file_path)
            func_range = func_ranges[0]
            object_bytes = self.get_bytes_by_range(object_file_path, func_range)
            ## up to here 
            ## maybe we can use a helper to parse nm -S to have t; or until the end 
            reloc_dict = byte_dist._get_relocs(object_file_path)
            result["function_range"] = func_range
            result["bytes"] = object_bytes 
            result["hexdump_bytes"] = hexdump(object_bytes, result="return")
            result["reloc_dict"] = reloc_dict
            if return_disassembly:
                result["disassembly"] = self.get_disassembly_by_range(object_file_path, func_range)
            else:
                result["disassembly"] = None
        except Exception as e:
            traceback.print_exc()
            result["compilation_failed"] = True
            result["compilation_errors"] = f"Failed to get function range using nm -S with function name {func_name}: {e}"
            return result
        
        if eval_stripped_bytes:
            try: 
                stripped_object_file_path = f"{object_file_path}_stripped"
                shutil.copy(object_file_path, stripped_object_file_path)
                subprocess.run(f"strip {stripped_object_file_path}", shell=True, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=compile_timeout) 
                stripped_bytes = self.get_bytes_by_range(stripped_object_file_path, func_range)
                result["stripped_object_file_path"] = Path(stripped_object_file_path)
                result["stripped_bytes"] = stripped_bytes
                result["hexdump_stripped_bytes"] = hexdump(stripped_bytes, result="return")
                if return_disassembly:
                    result["stripped_disassembly"] = self.get_disassembly_by_range(stripped_object_file_path, func_range)
            except Exception as e:
                traceback.print_exc()
                # result["compilation_failed"] = False
                result["compilation_errors"] = f"Failed to strip object file {stripped_object_file_path}: {e}"
                return result
        return result
        
    def evaluate_byte_dist(self, data_type, decompiled_func, eval_stripped_bytes=True, 
                           compiler_flags=None, compile_timeout=DEFAULT_COMPILE_TIMEOUT,
                           decompiled_deps=None, use_exebench_deps=True, override_func_name=None, 
                           function_name_strategy="reference", decompiled_func_name=None, 
                           return_disassembly=True, object_compiler_type="gcc"):
        
        assert function_name_strategy in ["reference", "tree_sitter_extract", "predict"]
        if function_name_strategy == "predict":
            assert decompiled_func_name is not None, "decompiled_func_name is required for predict function name strategy"
            override_func_name = decompiled_func_name
        elif function_name_strategy == "tree_sitter_extract":
            override_func_name = byte_dist.get_full_function_name(decompiled_func.encode('utf-8'))
            if override_func_name is None:
                logging.critical(f"Tree sitter extract failed to get function name for decompiled function: {decompiled_func}")
                override_func_name = ""
        elif function_name_strategy == "reference":
            override_func_name = self.func_name
        else: 
            raise ValueError(f"Invalid function name strategy: {function_name_strategy}")
            
        # is_synthetic = data_type == 'synthetic'
        
        # 1. Get reference bytes from executable
        ref_executable = self._get_executable(data_type=data_type,
                                              is_reference=True, 
                                              compiler_flags=compiler_flags)
        ref_bytes_range = self.get_range(data_type=data_type, is_reference=True, 
                                         compiler_flags=compiler_flags, binary_path=ref_executable)
        ref_bytes = self.get_bytes_by_range(ref_executable, ref_bytes_range)
        try: 
            ref_hexdump_bytes = hexdump(ref_bytes, result="return")
        except Exception as e:
            ref_hexdump_bytes = None 
            logger.warning(f"Failed to hexdump reference bytes: {e}")
        
        # 2. Get object bytes for reference and decompiled
        ref_object_dict = self.obtain_object_bytes(self.func_def, 
                                                   compiler_flags,
                                                   compiler_type="gcc",  # reference always uses gcc
                                                   compile_timeout=compile_timeout, 
                                                   eval_stripped_bytes=eval_stripped_bytes, 
                                                   override_func_name=self.func_name)
        
        
        decompiled_object_dict = self.obtain_object_bytes(decompiled_func,
                                                            compiler_flags,
                                                            compiler_type=object_compiler_type,
                                                            compile_timeout=compile_timeout, 
                                                            decompiled_deps=decompiled_deps,
                                                            use_exebench_deps=use_exebench_deps,
                                                            eval_stripped_bytes=eval_stripped_bytes, 
                                                            override_func_name=override_func_name,
                                                            return_disassembly=True)
        
        decompiled_object_bytes = decompiled_object_dict["bytes"]
        decompiled_object_disassembly = decompiled_object_dict["disassembly"]
        # 3. Compute edit distance with relocation wildcards
        reloc_edit_distance, _ = byte_dist.print_match_summary(
            ref_bytes,
            decompiled_object_bytes,
            wildcard_offsets_seq2=byte_dist._compute_relocs_byte_range(decompiled_object_dict["reloc_dict"])
        )
        ref_bytes_len = len(ref_bytes)
        reloc_norm_dist = reloc_edit_distance / ref_bytes_len
        
        raw_edit_distance = editdistance.eval(ref_bytes, decompiled_object_bytes)
        raw_norm_dist = raw_edit_distance / ref_bytes_len
        raw_exact_match = raw_edit_distance == 0
            
        # 4. Compute raw object edit distance
        ref_object_bytes = ref_object_dict["bytes"]
        
        object_edit_distance = editdistance.eval(ref_object_bytes, decompiled_object_bytes)
        # 5. Normalize distances
        ref_bytes_len = len(ref_bytes)
        reloc_norm_dist = reloc_edit_distance / ref_bytes_len
        object_norm_dist = object_edit_distance / ref_bytes_len

        reloc_exact_match = reloc_edit_distance == 0
        object_exact_match = object_edit_distance == 0

        # 6. Optionally compute edit distance on stripped bytes
        if eval_stripped_bytes:
            stripped_ref_file_path = f"{ref_executable}_stripped"
            shutil.copy(ref_executable, stripped_ref_file_path)
            subprocess.run(f"strip {stripped_ref_file_path}", shell=True, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=compile_timeout) 
            stripped_ref_bytes = self.get_bytes_by_range(stripped_ref_file_path, ref_bytes_range)
            stripped_ref_hexdump_bytes = hexdump(stripped_ref_bytes, result="return")
            if return_disassembly:
                stripped_ref_disassembly = self.get_disassembly_by_range(stripped_ref_file_path, ref_bytes_range)
            else:
                stripped_ref_disassembly = None
            
            stripped_ref_object_bytes = ref_object_dict["stripped_bytes"]
            stripped_decompiled_object_bytes = decompiled_object_dict["stripped_bytes"]
            stripped_object_edit_distance = editdistance.eval(stripped_ref_object_bytes, stripped_decompiled_object_bytes) 
            stripped_norm_dist = stripped_object_edit_distance / ref_bytes_len
            stripped_raw_edit_distance = editdistance.eval(stripped_ref_bytes, stripped_decompiled_object_bytes)
            stripped_raw_norm_dist = stripped_raw_edit_distance / ref_bytes_len
            stripped_raw_exact_match = stripped_raw_edit_distance == 0
            stripped_reloc_edit_distance, _ = byte_dist.print_match_summary(
            stripped_ref_bytes,
            decompiled_object_dict["stripped_bytes"],
            wildcard_offsets_seq2=byte_dist._compute_relocs_byte_range(decompiled_object_dict["reloc_dict"])
        )
            stripped_reloc_norm_dist = stripped_reloc_edit_distance / ref_bytes_len
            
            stripped_reloc_exact_match = stripped_reloc_edit_distance == 0
            stripped_object_exact_match = stripped_object_edit_distance == 0
            
            if return_disassembly:
                stripped_decompiled_object_disassembly = decompiled_object_dict["stripped_disassembly"]
            else:
                stripped_decompiled_object_disassembly = None
            
        else: 
            stripped_ref_object_bytes = None
            stripped_decompiled_object_bytes = None
            stripped_object_edit_distance = float('inf')
            stripped_norm_dist = float('inf')
            stripped_reloc_edit_distance = float('inf')
            stripped_reloc_norm_dist = float('inf')
            stripped_reloc_exact_match = False
            stripped_object_exact_match = False
            stripped_raw_edit_distance = float('inf')
            stripped_raw_norm_dist = float('inf')
            stripped_raw_exact_match = False
            stripped_ref_bytes = None
            stripped_ref_hexdump_bytes = None
            stripped_ref_disassembly = None
            stripped_decompiled_object_disassembly = None
        
        # 7. Return all results
        return {
            "compilation_failed": decompiled_object_dict["compilation_failed"],
            "compilation_errors": decompiled_object_dict["compilation_errors"],
            "reloc_edit_distance": reloc_edit_distance,
            "object_edit_distance": object_edit_distance,
            "reloc_norm_dist": reloc_norm_dist,
            "object_norm_dist": object_norm_dist,
            "reloc_exact_match": reloc_exact_match,
            "object_exact_match": object_exact_match,
            "raw_edit_distance": raw_edit_distance,
            "raw_norm_dist": raw_norm_dist,
            "raw_exact_match": raw_exact_match,
            "ref_bytes": ref_bytes,
            "ref_object_bytes": ref_object_bytes,
            "decompiled_object_bytes": decompiled_object_bytes,
            "decompiled_object_disassembly": decompiled_object_disassembly,
            "ref_object_reloc_dict": ref_object_dict["reloc_dict"],
            "decompiled_object_reloc_dict": decompiled_object_dict["reloc_dict"],
            "hexdump_ref_bytes": ref_hexdump_bytes,
            "hexdump_ref_object_bytes": ref_object_dict["hexdump_bytes"],
            "hexdump_decompiled_object_bytes": decompiled_object_dict["hexdump_bytes"],
            "hexdump_stripped_ref_object_bytes": ref_object_dict["hexdump_stripped_bytes"],
            "hexdump_stripped_decompiled_object_bytes": decompiled_object_dict["hexdump_stripped_bytes"],
            "stripped_object_edit_distance": stripped_object_edit_distance,
            "stripped_norm_dist": stripped_norm_dist,
            "stripped_raw_edit_distance": stripped_raw_edit_distance,
            "stripped_raw_norm_dist": stripped_raw_norm_dist,
            "stripped_raw_exact_match": stripped_raw_exact_match,
            "stripped_reloc_edit_distance": stripped_reloc_edit_distance,
            "stripped_reloc_norm_dist": stripped_reloc_norm_dist,
            "stripped_reloc_exact_match": stripped_reloc_exact_match,
            "stripped_object_exact_match": stripped_object_exact_match,
            "stripped_ref_bytes": stripped_ref_bytes,
            "stripped_ref_hexdump_bytes": stripped_ref_hexdump_bytes,
            "stripped_ref_disassembly": stripped_ref_disassembly,
            "stripped_decompiled_object_disassembly": stripped_decompiled_object_disassembly,
        }
        

    def get_bytes_by_range(
        self,
        executable,
        func_range,
        disassemble_timeout=DEFAULT_DISASSEMBLE_TIMEOUT,
    ) -> bytes:
        """Get raw executable code bytes for a function using its address range.

        Args:
            executable: Path to executable
            func_range: Dictionary with 'start' and 'end' addresses (as returned by get_range)
            disassemble_timeout: Timeout for byte extraction operation

        Returns:
            Raw bytes of the function code
        """
        start_addr = func_range['start']
        end_addr = func_range['end']
        
        # Convert addresses to hex format
        start_hex = f"0x{start_addr:x}"
        end_hex = f"0x{end_addr:x}"
        
        # Create a temporary file to store the extracted bytes
        import tempfile
        with tempfile.NamedTemporaryFile(delete=False) as temp_file:
            dump_path = temp_file.name
        
        try:
            # Use gdb to dump the memory range directly
            # Note: end_addr because gdb's dump memory uses exclusive end address
            # But we calculate end_addr as start + size, which gives us the correct range. 
            cmd = f"gdb -ex 'dump memory {dump_path} {start_hex} {hex(end_addr)}' -ex quit {executable}"
            
            try:
                process = subprocess.Popen(
                    cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE
                )
                stdout, stderr = process.communicate(timeout=disassemble_timeout)
            except subprocess.TimeoutExpired:
                process.kill()
                raise TimeoutError(f"gdb memory dump timed out after {disassemble_timeout} seconds for range {start_hex}-{end_hex}")

            if process.returncode != 0:
                raise RuntimeError(f"Failed to dump memory range {start_hex}-{end_hex}: {stderr.decode('utf-8')}")
            
            # Check if the dump file was created and has content
            if not os.path.exists(dump_path):
                raise RuntimeError(f"gdb failed to create dump file for range {start_hex}-{end_hex}")
            
            # Read the dumped bytes
            with open(dump_path, 'rb') as f:
                extracted_bytes = f.read()
            
            if len(extracted_bytes) == 0:
                raise RuntimeError(f"No bytes extracted for range {start_hex}-{end_hex}")
                
            return extracted_bytes
                
        finally:
            # Clean up the temporary file
            try:
                os.remove(dump_path)
            except OSError:
                pass
            

    def get_full_disassembly(
        self,
        data_type=None,
        test_case_idx=0,
        is_reference=True,
        func_def=None,
        compiler_flags=None,
        executable=None,
        disassemble_timeout=DEFAULT_DISASSEMBLE_TIMEOUT,
    ) -> str:
        """Get complete disassembly.

        Args:
            data_type: 'synthetic', 'real', or None (uses first available)
            test_case_idx: Index of test case to use (default: 0)
            is_reference: Whether to use reference implementation
            func_def: Function definition (required if is_reference=False)
            compiler_flags: Optional compiler flags
            executable: Optional path to executable (overrides other parameters)
            disassemble_timeout: Timeout for disassembly operation

        Returns:
            Disassembly string
        """
        if executable is None:
            # Determine data type if not specified
            if data_type is None:
                available_types = self.get_available_data_types()
                if "real" in available_types:
                    data_type = "real"
                elif "synthetic" in available_types:
                    data_type = "synthetic"
                else:
                    raise ValueError("No data types available")

            # Compile the executable (will use cache if available)
            executable = self._get_executable(
                data_type=data_type,
                test_case_idx=test_case_idx,
                is_reference=is_reference,
                func_def=func_def,
                compiler_flags=compiler_flags,
            )

        cmd = f"objdump -d {executable}"
        try:
            process = subprocess.Popen(
                cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE
            )
            stdout, stderr = process.communicate(timeout=disassemble_timeout)
        except subprocess.TimeoutExpired:
            process.kill()
            raise TimeoutError(f"Full disassembly timed out after {disassemble_timeout} seconds for executable '{executable}'")

        if process.returncode != 0:
            raise RuntimeError(
                f"Failed to disassemble executable: {stderr.decode('utf-8')}"
            )

        return stdout.decode("utf-8")

    def clear_cache(self):
        """Clear the cache of compiled executables and clean up temporary directories."""
        # Clear the specialized caches
        for cache_obj in [
            # self._exe_cache,
            self._tc_cache,
        ]:
            for item_value in cache_obj.cache.values():
                # Only attempt to remove if it's a Path object and exists
                if isinstance(item_value, Path) and item_value.exists():
                    try:
                        os.remove(item_value)
                    except (OSError, IOError) as e:
                        logger.warning(
                            f"Failed to remove cached file {item_value}: {e}"
                        )
            # Clear the cache dictionary
            cache_obj.cache.clear()

        # Clean up any temporary directories
        for temp_dir in self._temp_dirs[:]:
            if os.path.exists(temp_dir):
                try:
                    shutil.rmtree(temp_dir)
                    self._temp_dirs.remove(temp_dir)
                except (OSError, IOError) as e:
                    logger.warning(
                        f"Failed to clean up temporary directory {temp_dir}: {e}"
                    )

        # Empty the list after cleanup
        self._temp_dirs = []
