import os
import json
import math
import tempfile
import subprocess
import re
import contextlib
import logging
from pathlib import Path
from typing import Dict, List, Tuple, Union, Optional, Any
from ast import literal_eval
import glob
import shutil
from tqdm import tqdm

# Constants for include paths (mirroring notebook setup)
_ROOT_PATH_FOR_JSON_HPP = "/workspaces/decompile_search/data/exebench/exebench/"
_SYNTH_LIBS_PATH = "/workspaces/decompile_search/data/exebench/exebench/"


## if we're to link the decompiled function with the wrapper, we need to remove the static from the function definitions
## as static prevents the function from being linked with the wrapper
def remove_static_from_functions(code):
    # Remove static from function definitions
    # This handles common patterns like:
    # "static void func(" -> "void func("
    # "static int func(" -> "int func(" 
    pattern = r'^(\s*)static\s+(?=\w+\s+\w+\s*\()'
    return re.sub(pattern, r'\1', code, flags=re.MULTILINE)

# Configure logger
logger = logging.getLogger(__name__)


class GenericCache:
    """Cache for compiled executables."""

    def __init__(self):
        self.cache = {}

    def make_key(self, is_reference, is_synthetic, flags, idx, func_def=None):
        hashed_func_def = hash(func_def) if func_def else None
        return f"{is_reference}_{is_synthetic}_{flags}_{idx}_{hashed_func_def}"

    def _get_value(self, is_reference, is_synthetic, flags, idx, func_def=None):
        return self.cache.get(
            self.make_key(is_reference, is_synthetic, flags, idx, func_def)
        )

    def _set_value(self, is_reference, is_synthetic, flags, idx, value, func_def=None):
        self.cache[self.make_key(is_reference, is_synthetic, flags, idx, func_def)] = (
            value
        )


class ReferenceCache(GenericCache):
    """Cache for reference executables or test case outputs."""

    def __init__(self):
        super().__init__()

    def get(self, is_synthetic, flags, idx, func_def=None):
        # because it is reference, we shouldn't need to explicitly set the func_def
        return self._get_value(False, is_synthetic, flags, idx, func_def=None)

    def set(self, is_synthetic, flags, idx, value, func_def=None):
        # because it is reference, we shouldn't need to explicitly set the func_def
        self._set_value(False, is_synthetic, flags, idx, value, func_def=None)


class DecompiledCache(GenericCache):
    """Cache for decompiled executables or test case outputs."""

    def __init__(self):
        super().__init__()

    def get(self, is_synthetic, flags, idx, func_def):
        return self._get_value(True, is_synthetic, flags, idx, func_def)

    def set(self, is_synthetic, flags, idx, value, func_def):
        self._set_value(True, is_synthetic, flags, idx, value, func_def)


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
        fd, path_str = tempfile.mkstemp(suffix=suffix)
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

    def __init__(self, exebench_row):
        """Initialize the evaluator with an ExeBench row.

        Args:
            exebench_row: A row from the ExeBench dataset
        """
        self.row = exebench_row
        self.func_def = exebench_row.get("func_def")
        self.func_head_types = exebench_row.get("func_head_types")
        self.func_name = exebench_row.get("fname")

        # Store data for both types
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
        self._reference_exe_cache = ReferenceCache()
        self._decompiled_exe_cache = DecompiledCache()
        # Cache for test case outputs
        self._reference_tc_cache = ReferenceCache()
        self._decompiled_tc_cache = DecompiledCache()

        # List to track temporary directories that need cleanup
        self._temp_dirs = []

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

    def _compile(
        self,
        data_type="both",
        compiler_flags=None,
        dummy_func_idx=0,
        is_reference=True,
        func_def=None,
    ) -> Dict[str, Path]:
        """Compile implementation (either reference or decompiled).

        Args:
            data_type: 'synthetic', 'real', or 'both'
            compiler_flags: Optional compiler flags
            dummy_func_idx: Index of dummy function to use (default: 0)
            is_reference: Whether this is a reference compilation
            func_def: Function definition (None for reference, required for decompiled)

        Returns:
            Dictionary mapping data type to executable path
        """
        # import pdb; pdb.set_trace()
        # For reference compilations, use the class's func_def
        if is_reference:
            func_def = self.func_def
            cache = self._reference_exe_cache
        else:
            # For decompiled, ensure func_def is provided
            if func_def is None:
                raise ValueError("func_def must be provided for decompiled compilation")
            cache = self._decompiled_exe_cache

        results = {}
        
                # Process each data type if available
        data_types_to_process = []
        if data_type in ["synthetic", "both"] and self.synthetic["available"]:
            data_types_to_process.append(("synthetic", True))
        if data_type in ["real", "both"] and self.real["available"]:
            data_types_to_process.append(("real", False))

        for dt_name, is_synthetic in data_types_to_process:
            # Check if already in cache
            executable_path = cache.get(
                is_synthetic=True,
                flags=compiler_flags,
                idx=dummy_func_idx,
                func_def=func_def if not is_reference else None,
            )

            if not executable_path:
                executable_path = self._compile_implementation(
                    self.synthetic["deps"],
                    self.synthetic["io_pairs"]["dummy_funcs"][dummy_func_idx],
                    self.func_head_types,
                    func_def,
                    self.synthetic["exe_wrapper"],
                    compiler_flags,
                )
                # executable_path = self._compile_decompiled_separate(
                #     decompiled_func=func_def,
                #     is_synthetic=is_synthetic,
                #     dummy_func_idx=dummy_func_idx,
                #     compiler_flags=compiler_flags,
                # )
                # Add to cache
                if is_reference:
                    cache.set(
                        is_synthetic=is_synthetic,
                        flags=compiler_flags,
                        idx=dummy_func_idx,
                        value=executable_path,
                    )
                else:
                    cache.set(
                        is_synthetic=is_synthetic,
                        flags=compiler_flags,
                        idx=dummy_func_idx,
                        value=executable_path,
                        func_def=func_def,
                    )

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
        self, decompiled_func, data_type="both", compiler_flags=None, dummy_func_idx=0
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

        cache = self._decompiled_exe_cache
        results = {}

        # Process each data type if available
        data_types_to_process = []
        if data_type in ["synthetic", "both"] and self.synthetic["available"]:
            data_types_to_process.append(("synthetic", True))
        if data_type in ["real", "both"] and self.real["available"]:
            data_types_to_process.append(("real", False))

        for dt_name, is_synthetic in data_types_to_process:
            # Check if already in cache
            executable_path = cache.get(
                is_synthetic=is_synthetic,
                flags=compiler_flags,
                idx=dummy_func_idx,
                func_def=decompiled_func,
            )

            if not executable_path:
                executable_path = self._compile_decompiled_separate(
                    decompiled_func=decompiled_func,
                    is_synthetic=is_synthetic,
                    dummy_func_idx=dummy_func_idx,
                    compiler_flags=compiler_flags,
                )
                
                # Add to cache
                cache.set(
                    is_synthetic=is_synthetic,
                    flags=compiler_flags,
                    idx=dummy_func_idx,
                    value=executable_path,
                    func_def=decompiled_func,
                )

            results[dt_name] = executable_path

        return results

    def _compile_decompiled_separate(
        self, decompiled_func, is_synthetic, dummy_func_idx, compiler_flags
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
        # Select data source
        data_dict = self.synthetic if is_synthetic else self.real
        
        # Create a temporary directory for compilation artifacts
        output_dir = tempfile.mkdtemp(prefix="decompile_")
        self._temp_dirs.append(output_dir)
        
        try:
            # Extract components
            deps = data_dict["deps"]
            dummy_func = data_dict["io_pairs"]["dummy_funcs"][dummy_func_idx]
            func_signature = self.func_head_types
            wrapper = data_dict["exe_wrapper"]
            
            # Step 1: Create wrapper file with correct function signature
            wrapper_file_path = os.path.join(output_dir, "wrapper.cpp")
            wrapper_header = f"""
// Forward declarations and type definitions
{deps}

// Dummy function implementations
{dummy_func}

// Function declaration (correct signature)
{func_signature};
"""
            
            with open(wrapper_file_path, "w") as f:
                # Replace any #include of the function implementation with our header
                modified_wrapper = re.sub(
                    r"#include\s+\"[^\"]+\.c\"",  # Match any #include "*.c" pattern
                    wrapper_header,
                    wrapper,
                )
                f.write(modified_wrapper)
            
            # Step 2: Create implementation file with decompiled function
            impl_file_path = os.path.join(output_dir, "impl.c")
            impl_str = f"""
// Decompiled function implementation
{decompiled_func}
"""
            logger.debug(f"Compiling decompiled implementation: {impl_str}")
            with open(impl_file_path, "w") as f:
                f.write(impl_str)
            
            # Step 3: Compile both files to object files
            flags = compiler_flags or "-O0"
            include_paths = f"-I{_ROOT_PATH_FOR_JSON_HPP} -I{_SYNTH_LIBS_PATH}"
            
            logger.debug(
                f"Starting separate compilation process for '{self.func_name}' "
                f"(synthetic={is_synthetic}, dummy_idx={dummy_func_idx}, "
                f"flags={flags}, output_dir={output_dir})"
            )
            
            # Compile implementation to object file
            impl_obj_path = os.path.join(output_dir, "impl.o")
            impl_cmd = f"gcc -c -fcommon {flags} {include_paths} -o {impl_obj_path} {impl_file_path}"
            subprocess.run(impl_cmd, shell=True, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            
            # Compile wrapper to object file
            wrapper_obj_path = os.path.join(output_dir, "wrapper.o")
            wrapper_cmd = f"g++ -c -fpermissive -fcommon {flags} {include_paths} -o {wrapper_obj_path} {wrapper_file_path}"
            subprocess.run(wrapper_cmd, shell=True, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            
            # Step 4: Link object files
            executable_path = os.path.join(output_dir, "executable")
            link_cmd = f"g++ -fpermissive -fcommon {flags} -o {executable_path} {wrapper_obj_path} {impl_obj_path}"
            subprocess.run(link_cmd, shell=True, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            
            # Make executable
            os.chmod(executable_path, 0o755)
            
            logger.info(
                f"Successfully compiled decompiled function '{self.func_name}' using separate compilation "
                f"(synthetic={is_synthetic}, dummy_idx={dummy_func_idx}, "
                f"executable_path={executable_path})"
            )
            
            return Path(executable_path)
            
        except subprocess.CalledProcessError as e:
            logger.error(
                f"Compilation failed for decompiled function '{self.func_name}': "
                f"Command '{e.cmd}' returned code {e.returncode}. "
                f"stderr: {e.stderr.decode('utf-8') if e.stderr else 'None'} "
                f"(synthetic={is_synthetic}, dummy_idx={dummy_func_idx}, "
                f"flags={compiler_flags}, output_dir={output_dir})"
            )
            # Clean up directory in case of errors
            if os.path.exists(output_dir):
                shutil.rmtree(output_dir)
            raise RuntimeError(
                f"Compilation failed for decompiled function '{self.func_name}': "
                f"Command '{e.cmd}' returned code {e.returncode}. "
                f"stderr: {e.stderr.decode('utf-8') if e.stderr else 'None'}"
            ) from e
        except (OSError, IOError) as e:
            logger.error(
                f"File system error during compilation for '{self.func_name}': {e} "
                f"(synthetic={is_synthetic}, dummy_idx={dummy_func_idx}, "
                f"error_code={getattr(e, 'errno', None)}, output_dir={output_dir})"
            )
            # Clean up directory in case of errors
            if os.path.exists(output_dir):
                shutil.rmtree(output_dir)
            raise RuntimeError(f"File system error during compilation: {e}") from e
        except Exception as e:
            logger.error(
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
    ) -> Path:
        """Compile an executable specifically for decompilation with a blank main.

        This method creates a simpler executable that contains only the target function
        and a blank main function, without the test harness. This can improve the quality
        of decompilation by reducing noise from irrelevant code.

        Args:
            data_type: 'synthetic', 'real', or None (uses first available)
            compiler_flags: Optional compiler flags
            optimize_level: Optimization level (default: -O2)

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
        deps = self.synthetic["deps"] if data_type == "synthetic" else self.real["deps"]
        dummy_funcs = (
            self.synthetic["io_pairs"]["dummy_funcs"][0]
            if data_type == "synthetic"
            else self.real["io_pairs"]["dummy_funcs"][0]
        )

        # Merge compiler flags with optimization level
        if compiler_flags:
            if isinstance(compiler_flags, str):
                merged_flags = f"{optimize_level} {compiler_flags}"
            elif isinstance(compiler_flags, list):
                merged_flags = [optimize_level] + compiler_flags
            else:
                merged_flags = optimize_level
        else:
            merged_flags = optimize_level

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
            cmd = f"gcc {merged_flags} -fpermissive -fcommon {include_paths} -o {exe_path} {temp_file_path}"

            process = subprocess.run(
                cmd,
                shell=True,
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )

            # Strip debug symbols but keep the primary function symbol
            # Disabled because we don't want to strip the stub functions either...
            #strip_cmd = f"strip --keep-symbol={self.func_name} {exe_path}"
            #subprocess.run(strip_cmd, shell=True, check=True)

            # Make the executable file readable by the user
            os.chmod(exe_path, 0o755)

            # Clean up the temporary file
            os.remove(temp_file_path)

        except subprocess.CalledProcessError as e:
            logger.error(
                f"Compilation failed for decompilation target '{self.func_name}': "
                f"Command '{e.cmd}' returned code {e.returncode}. "
                f"stderr: {e.stderr.decode('utf-8') if e.stderr else 'None'} "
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
            raise RuntimeError(
                f"Compilation failed for decompilation target '{self.func_name}': "
                f"Command '{e.cmd}' returned code {e.returncode}. "
                f"stderr: {e.stderr.decode('utf-8') if e.stderr else 'None'}"
            ) from e
        except (OSError, IOError) as e:
            logger.error(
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
            logger.error(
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

        return Path(exe_path)

    def decompile_exebench_function(self, binary_path) -> Dict[str, Dict[str, Any]]:
        """Decompile an executable and extract the source code.

        This method uses the GhidraFunctionCPPExporter to decompile a binary executable into C code.
        It targets specifically the function that matches self.func_name instead of decompiling
        all functions. This improves both performance and decompilation quality.

        Args:
            binary_path: Path to the binary executable to decompile

        Returns:
            Dictionary containing:
                - 'header': The C header file content
                - 'source': The decompiled source code
        """
        logger.info(
            f"Starting binary decompilation for '{self.func_name}' "
            f"(binary_path={binary_path}, "
            f"binary_size={os.path.getsize(binary_path) if os.path.exists(binary_path) else None})"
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
            # Use include_functions_only to target just the specific function
            cmd = f"{export_script} {binary_path} output_dir {output_dir} include_functions_only \"{self.func_name}\" create_header_file true"
            
            # Only display the command if debug logging is enabled
            if logger.isEnabledFor(logging.DEBUG):
                logger.debug(f"Running GhidraFunctionCPPExporter with command: {cmd}")
            # Run the exporter with the environment variables
            try:
                if logger.isEnabledFor(logging.DEBUG):
                    result = subprocess.run(cmd, shell=True, check=True, capture_output=True, text=True)
                else:
                    result = subprocess.run(cmd, shell=True, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, text=True)
                
                # Only display the output if debug logging is enabled
                if logger.isEnabledFor(logging.DEBUG):
                    if result.stdout:
                        logger.debug(f"GhidraFunctionCPPExporter stdout:\n{result.stdout}")
                    if result.stderr:
                        logger.debug(f"GhidraFunctionCPPExporter stderr:\n{result.stderr}")
                        
            except subprocess.CalledProcessError as e:
                logger.error(
                    f"GhidraFunctionCPPExporter failed to decompile binary '{binary_path}' for function '{self.func_name}': "
                    f"Command '{e.cmd}' returned code {e.returncode}. "
                    f"stderr: {e.stderr.decode('utf-8') if e.stderr else 'None'} "
                    f"(output_dir={output_dir}, expected_files={output_c_file}, {output_h_file})"
                )
                raise RuntimeError(
                    f"Failed to decompile binary {binary_path} with GhidraFunctionCPPExporter. "
                    f"Command '{e.cmd}' returned code {e.returncode}. "
                    f"stderr: {e.stderr.decode('utf-8') if e.stderr else 'None'}"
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
                
                logger.info(
                    f"Successfully completed binary decompilation for '{self.func_name}' "
                    f"(binary_path={binary_path}, header_length={len(result['header'])}, "
                    f"source_length={len(result['source'])})"
                )
                
                return result
            else:
                logger.error(
                    f"No C file found after decompilation for '{self.func_name}' from binary '{binary_path}'. "
                    f"Expected file: {output_c_file}. "
                    f"Files in output dir: {os.listdir(output_dir) if os.path.exists(output_dir) else []}"
                )
                raise RuntimeError(f"No C file found for binary {binary_path}. Decompilation failed.")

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
        self, is_reference, data_type, test_case_idx, func_def=None, compiler_flags=None
    ) -> Dict[str, Any]:
        """Compile with the right dummy function and run a single test case.

        Args:
            is_reference: Whether this is a reference compilation
            data_type: 'synthetic', 'real', or 'both'
            test_case_idx: Index of test case to run (also used as dummy_func_idx)
            func_def: Function definition (None for reference, required for decompiled)
            compiler_flags: Optional compiler flags

        Returns:
            Dictionary mapping data type to output for this test case
        """

        # import pdb; pdb.set_trace()
        # Select the appropriate cache for test case outputs
        if is_reference:
            tc_cache = self._reference_tc_cache
        else:
            # For decompiled, ensure func_def is provided
            if func_def is None:
                raise ValueError("func_def must be provided for decompiled compilation")
            tc_cache = self._decompiled_tc_cache

        results = {}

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
                func_def=func_def if not is_reference else None,
            )

            if cached_output:
                results[dt] = cached_output
                continue

            # Compile the executable using the existing _compile method
            # We're compiling just one data type at a time
            executables = self._compile(
                data_type=dt,
                compiler_flags=compiler_flags,
                dummy_func_idx=test_case_idx,  # Use test_case_idx as dummy_func_idx
                is_reference=is_reference,
                func_def=func_def,
            )

            if dt not in executables:
                continue

            # Get the data for this type
            data_dict = self.synthetic if is_synthetic else self.real

            # Run the test case
            test_case = data_dict["io_pairs"]["input"][test_case_idx]
            output = self._run_test_case(executables[dt], test_case)

            # Add to output cache
            if is_reference:
                tc_cache.set(
                    is_synthetic=is_synthetic,
                    flags=compiler_flags,
                    idx=test_case_idx,
                    value=output,
                    func_def=None,  # Pass None for reference implementation
                )
            else:
                tc_cache.set(
                    is_synthetic=is_synthetic,
                    flags=compiler_flags,
                    idx=test_case_idx,
                    value=output,
                    func_def=func_def,
                )

            results[dt] = output

        return results

    def _get_outputs(
        self, is_reference, data_type, test_case_idx, func_def=None, compiler_flags=None, do_tqdm=True
    ) -> Dict[str, List[Any]]:
        """Get outputs for test cases.

        Args:
            is_reference: Whether this is a reference compilation
            data_type: 'synthetic', 'real', or 'both'
            test_case_idx: Index, list of indices, or None (for all) of test cases to run
            func_def: Function definition (None for reference, required for decompiled)
            compiler_flags: Optional compiler flags

        Returns:
            Dictionary mapping data type to list of outputs
        """
        results = {}

        # import pdb; pdb.set_trace()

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
            if do_tqdm:
                pbar = tqdm(total=len(indices))
            else:
                pbar = None
            dt_results = []
            for idx in indices:
                output = self._compile_and_run_single_test_case(
                    is_reference=is_reference,
                    data_type=[dt],
                    test_case_idx=idx,
                    func_def=func_def,
                    compiler_flags=compiler_flags,
                )
                if pbar:
                    pbar.update(1)
                if dt in output:
                    dt_results.append(output[dt])

            if dt_results:
                results[dt] = dt_results

            if pbar:
                pbar.close()

        return results

    def get_reference_outputs(
        self, data_type="both", test_case_idx=None, compiler_flags=None, do_tqdm=True
    ) -> Dict[str, Any]:
        """Get outputs from reference implementation.

        Args:
            data_type: 'synthetic', 'real', or 'both'
            test_case_idx: Optional index of test case to run (None for all)
            compiler_flags: Optional compiler flags

        Returns:
            Dictionary mapping data type to outputs
        """
        return self._get_outputs(
            is_reference=True,
            data_type=data_type,
            test_case_idx=test_case_idx,
            compiler_flags=compiler_flags,
            do_tqdm=do_tqdm,
        )

    def get_decompiled_outputs(
        self, decompiled_func, data_type="both", test_case_idx=None, compiler_flags=None, do_tqdm=True
    ) -> Dict[str, Any]:
        """Get outputs from decompiled implementation.

        Args:
            decompiled_func: Decompiled function definition
            data_type: 'synthetic', 'real', or 'both'
            test_case_idx: Optional index of test case to run (None for all)
            compiler_flags: Optional compiler flags

        Returns:
            Dictionary mapping data type to outputs
        """
        return self._get_outputs(
            is_reference=False,
            data_type=data_type,
            test_case_idx=test_case_idx,
            func_def=decompiled_func,
            compiler_flags=compiler_flags,
            do_tqdm=do_tqdm,
        )

    def _run_test_case(self, executable, test_case) -> Any:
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

        try:
            # Run the executable
            cmd = f"{executable} {input_path} {output_path}"
            subprocess.run(
                cmd,
                shell=True,
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )

            # Read the output
            with open(output_path, "r") as f:
                output = json.load(f)

            return output
        finally:
            # Clean up temporary files
            if os.path.exists(input_path):
                os.remove(input_path)
            if os.path.exists(output_path):
                os.remove(output_path)

    def compare_outputs(
        self, reference_outputs, decompiled_outputs
    ) -> Tuple[bool, float, Dict]:
        """Compare outputs between reference and decompiled implementations.

        Args:
            reference_outputs: Outputs from reference implementation
            decompiled_outputs: Outputs from decompiled implementation

        Returns:
            Tuple of (success, percentage, comparison_data)
        """
        if len(reference_outputs) != len(decompiled_outputs):
            return (
                False,
                0.0,
                {
                    "error": "Mismatched number of outputs",
                    "reference_count": len(reference_outputs),
                    "decompiled_count": len(decompiled_outputs),
                },
            )

        # Compare each output
        correct = 0
        comparison_data = []

        for i, (ref, dec) in enumerate(zip(reference_outputs, decompiled_outputs)):
            is_equal = diff_io(ref, dec)
            comparison_data.append(
                {
                    "test_case_idx": i,
                    "match": is_equal,
                    "reference": ref,
                    "decompiled": dec,
                }
            )

            if is_equal:
                correct += 1

        # Calculate percentage
        percentage = correct / len(reference_outputs) * 100.0

        # Overall success
        success = correct == len(reference_outputs)

        return (
            success,
            percentage,
            {
                "comparisons": comparison_data,
                "correct": correct,
                "total": len(reference_outputs),
            },
        )

    def evaluate_functional_correctness(
        self, decompiled_func, data_type="both", compiler_flags=None
    ) -> Dict[str, Any]:
        """Evaluate functional correctness of decompiled function against reference implementation.

        This method provides a comprehensive assessment of the decompiled function's correctness
        by running it against all available test cases and comparing outputs with the reference
        implementation. It also calculates success rates and provides detailed comparison data.

        Args:
            decompiled_func: Decompiled function definition (C code)
            data_type: 'synthetic', 'real', or 'both' to evaluate different types of test cases
            compiler_flags: Optional compiler flags to use during compilation

        Returns:
            Dictionary with evaluation results where each key is a data type and values contain:
                - 'success': Boolean indicating if all test cases passed
                - 'percentage': Percentage of test cases that passed
                - 'comparison_data': Detailed comparison with test case results

            If both synthetic and real test cases are evaluated, a 'combined' key is included
            with the overall success rate and percentage.
        """
        results = {}

        # Use evaluate_all_test_cases to run all tests
        test_results = self.evaluate_all_test_cases(
            decompiled_func, data_type, compiler_flags
        )

        # Process results for each data type
        for data_type_key, type_results in test_results.items():
            # Calculate success metrics
            total_tests = len(type_results)
            correct_tests = sum(1 for _, is_equal in type_results if is_equal)

            # Calculate percentage
            percentage = (
                (correct_tests / total_tests * 100.0) if total_tests > 0 else 0.0
            )

            # Overall success
            success = correct_tests == total_tests

            # Create detailed comparison data
            comparison_data = {
                "comparisons": [
                    {"test_case_idx": idx, "match": is_equal}
                    for idx, is_equal in type_results
                ],
                "correct": correct_tests,
                "total": total_tests,
            }

            results[data_type_key] = {
                "success": success,
                "percentage": percentage,
                "comparison_data": comparison_data,
            }

        # Combined result if both are available
        if "synthetic" in results and "real" in results:
            synthetic_percentage = results["synthetic"]["percentage"]
            real_percentage = results["real"]["percentage"]

            # Simple average for now, could be weighted
            combined_percentage = (synthetic_percentage + real_percentage) / 2.0

            results["combined"] = {
                "success": results["synthetic"]["success"]
                and results["real"]["success"],
                "percentage": combined_percentage,
            }

        return results

    def evaluate_specific_test_cases(
        self, decompiled_func, test_case_indices, data_type="both", compiler_flags=None
    ) -> Dict[str, List[Tuple[int, bool]]]:
        """Run specific test cases and return results for each.

        Args:
            decompiled_func: Decompiled function definition
            test_case_indices: List of test case indices to run
            data_type: 'synthetic', 'real', or 'both'
            compiler_flags: Optional compiler flags

        Returns:
            Dictionary mapping data type to list of (index, result) tuples
        """
        results = {}

        for data_type_key in (
            data_type if data_type != "both" else ["synthetic", "real"]
        ):
            if data_type_key not in self.get_available_data_types():
                continue

            test_results = []

            for idx in test_case_indices:
                # Get reference output for this test case
                ref_outputs = self.get_reference_outputs(
                    data_type=data_type_key,
                    test_case_idx=idx,
                    compiler_flags=compiler_flags,
                )

                # Get decompiled output for this test case
                dec_outputs = self.get_decompiled_outputs(
                    decompiled_func,
                    data_type=data_type_key,
                    test_case_idx=idx,
                    compiler_flags=compiler_flags,
                )

                # Compare outputs
                is_equal = diff_io(
                    ref_outputs[data_type_key][
                        0
                    ],  # First (only) output for this test case
                    dec_outputs[data_type_key][
                        0
                    ],  # First (only) output for this test case
                )

                test_results.append((idx, is_equal))

            results[data_type_key] = test_results

        return results

    def evaluate_all_test_cases(
        self, decompiled_func, data_type="both", compiler_flags=None
    ) -> Dict[str, List[Tuple[int, bool]]]:
        """Run all test cases and return results for each.

        Args:
            decompiled_func: Decompiled function definition
            data_type: 'synthetic', 'real', or 'both'
            compiler_flags: Optional compiler flags

        Returns:
            Dictionary mapping data type to list of (index, result) tuples
        """
        results = {}

        for data_type_key in (
            data_type if data_type != "both" else ["synthetic", "real"]
        ):
            if data_type_key not in self.get_available_data_types():
                continue

            # Get all test cases for this data type
            if data_type_key == "synthetic":
                test_cases = self.synthetic["io_pairs"]["input"]
            else:  # real
                test_cases = self.real["io_pairs"]["input"]

            # Create a list of all test case indices
            test_case_indices = list(range(len(test_cases)))

            # Use evaluate_specific_test_cases to run all test cases
            test_results = self.evaluate_specific_test_cases(
                decompiled_func,
                test_case_indices,
                data_type=data_type_key,
                compiler_flags=compiler_flags,
            )

            results[data_type_key] = test_results[data_type_key]

        return results

    def _get_executable(
        self,
        data_type=None,
        test_case_idx=0,
        is_reference=True,
        func_def=None,
        compiler_flags=None,
    ):
        """Get executable path, compiling if necessary.

        Args:
            data_type: 'synthetic', 'real', or None (uses first available)
            test_case_idx: Index of test case to use
            is_reference: Whether to use reference implementation
            func_def: Function definition (required if is_reference=False)
            compiler_flags: Optional compiler flags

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
        )

        if data_type not in executables:
            raise ValueError(f"Failed to compile executable for data type {data_type}")

        return executables[data_type]

    def get_disassembly(
        self,
        data_type=None,
        test_case_idx=0,
        is_reference=True,
        func_def=None,
        compiler_flags=None,
        executable=None,
    ) -> str:
        """Get disassembly for the main function.

        Args:
            data_type: 'synthetic', 'real', or None (uses first available)
            test_case_idx: Index of test case to use (default: 0)
            is_reference: Whether to use reference implementation
            func_def: Function definition (required if is_reference=False)
            compiler_flags: Optional compiler flags
            executable: Optional path to executable (overrides other parameters)

        Returns:
            Disassembly string
        """
        if executable is None:
            executable = self._get_executable(
                data_type=data_type,
                test_case_idx=test_case_idx,
                is_reference=is_reference,
                func_def=func_def,
                compiler_flags=compiler_flags,
            )

        return self._get_disassembly_funcname(executable, self.func_name)

    def _get_disassembly_funcname(self, executable, func_name) -> str:
        """Get disassembly for a specific function.

        Args:
            executable: Path to executable
            func_name: Name of function to disassemble

        Returns:
            Disassembly string
        """
        cmd = f"objdump --disassemble={func_name} {executable}"
        process = subprocess.Popen(
            cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE
        )
        stdout, stderr = process.communicate()

        if process.returncode != 0:
            raise RuntimeError(
                f"Failed to disassemble {func_name}: {stderr.decode('utf-8')}"
            )

        return stdout.decode("utf-8")

    def get_full_disassembly(
        self,
        data_type=None,
        test_case_idx=0,
        is_reference=True,
        func_def=None,
        compiler_flags=None,
        executable=None,
    ) -> str:
        """Get complete disassembly.

        Args:
            data_type: 'synthetic', 'real', or None (uses first available)
            test_case_idx: Index of test case to use (default: 0)
            is_reference: Whether to use reference implementation
            func_def: Function definition (required if is_reference=False)
            compiler_flags: Optional compiler flags
            executable: Optional path to executable (overrides other parameters)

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
        process = subprocess.Popen(
            cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE
        )
        stdout, stderr = process.communicate()

        if process.returncode != 0:
            raise RuntimeError(
                f"Failed to disassemble executable: {stderr.decode('utf-8')}"
            )

        return stdout.decode("utf-8")

    def clear_cache(self):
        """Clear the cache of compiled executables and clean up temporary directories."""
        # Clear the specialized caches
        for cache_obj in [
            self._reference_exe_cache,
            self._decompiled_exe_cache,
            self._reference_tc_cache,
            self._decompiled_tc_cache,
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
