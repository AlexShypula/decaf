from idioms.prepare import (
    Scope, 
    FileTypeMapping,
    PreprocessedFunction,
    get_all_user_defined_types,
    has_error, 
    get_child,
    TypeNotDefinedError, 
    TypeNotFoundError, 
    UnsupportedFeatureError
)

from idioms.evaluator import get_function_name
import tree_sitter_c
from tree_sitter import Node, Parser, Language
from src.utils.prompt import build_header_source_target

import sys 
# sys.path.insert(0, "/workspaces/decompile_search/src/idioms/")




C_LANGUAGE = Language(tree_sitter_c.language())
parser = Parser(C_LANGUAGE)


# # We need to parse the predicted solution for two reasons:
#     # 1. The test provided in exebench has the original name of the function hardcoded. 
#     #    The prediction may be functionally correct, but have a different name. Therefore,
#     #    we have to identify what that name is so we can edit the test and use it instead.
#     # 2. Problems with data structures: If a data structure prediction was cut off due to the 
#     #    token limit, that prediction will be syntatically invalid and cause g++ to crash. 
#     #    Additionally, sometimes there may be problems with a predicted data structure that
#     #    is unused by the function itself. In this case, the solution can still be salvaged.
#     #    We include only the types that are parsable and relevant, and hope it works. If not
#     #    then it'll be counted as incorrect anyway.
#     root = parser.parse(bytes(prediction, "utf8")).root_node
#     predicted_fn: Node | None = None
#     other_nodes: list[Node] = []
#     types = FileTypeMapping()
#     for node in root.children:
#         # tree-sitter can sometimes get confused and identify things that are definitely not function definitions
#         # (e.g. struct definitions) as function definitions. However, when it does so, it flags them as functions with errors.
#         # We do need to find the predicted function so we can use its name in the test harness below, but otherwise we'll let
#         # g++ determine whether or not something is syntatically/semantically incorrect. (The actual compiler is the gold
#         # standard for syntatic/semantic correctness for our purposes; conformity with the C standard would be another but
#         # that's harder to do automatically). Thus, we'll just ignore this erroneous node here and see if it causes problems
#         # down the line.
#         if predicted_fn is None and node.type == "function_definition" and not node.has_error:
#             predicted_fn = node
#         else:
#             other_nodes.append(node)
#             try:
#                 types.parse_type(node)
#             except:
#                 # Do nothing. If this type was necessary, then PreprocessedFunction will fail, and
#                 # we'll just feed the raw output in other_nodes to g++, which is the final arbiter of 
#                 # whether or not the code will compile.
#                 pass
    
#     if predicted_fn is None:
#         return "no_functions" # There was no recognizable function found.
#     try:
#         predicted_name = get_function_name(predicted_fn)
#     except AssertionError:
#         return "function_name"

#     if len(other_nodes) > 0 and other_nodes[-1].has_error and not other_nodes[-1].is_missing:
#         other_nodes = other_nodes[:-1]

#     # Get only the relevant/used UDTs in the function. If there's a problem, just use all possible
#     # udt nodes and let g++ sort it out, if possible.
#     try:
#         used_udts: list[str] = [
#             udt.declaration("") + ";" for udt in 
#             get_all_user_defined_types(PreprocessedFunction(predicted_fn, types))
#         ]
#     except (AssertionError, TypeNotFoundError, TypeNotDefinedError, UnsupportedFeatureError):
#         used_udts: list[str] = [node.text.decode() for node in other_nodes if node.text is not None]
    
#     prediction_wrapper = edit_exe_wrapper(predicted_name)

#     ### Write the tests out to files and run the test in docker
#     prediction = "\n\n".join(used_udts)
#     prediction += predicted_fn.text.decode() # type: ignore



def parse_idioms_prediction(prediction: str) -> dict:
    
    root = parser.parse(bytes(prediction, "utf8")).root_node
    predicted_fn: Node | None = None
    other_nodes: list[Node] = []
    types = FileTypeMapping()
    for node in root.children:
        if predicted_fn is None and node.type == "function_definition" and not node.has_error:
            predicted_fn = node
        else:
            other_nodes.append(node)
    
    if predicted_fn is None:
        return {"header": "", "source": prediction, "error": "no_functions"}
    try:
        predicted_name = get_function_name(predicted_fn)
    except AssertionError:
        return {"header": "", "source": prediction, "error": "function_name"}
    
    if len(other_nodes) > 0 and other_nodes[-1].has_error and not other_nodes[-1].is_missing:
        other_nodes = other_nodes[:-1]
    
    try: 
        used_udts: list[str] = [
            udt.declaration("") + ";" for udt in 
            get_all_user_defined_types(PreprocessedFunction(predicted_fn, types))
        ]
    except (AssertionError, TypeNotFoundError, TypeNotDefinedError, UnsupportedFeatureError):
        used_udts: list[str] = [node.text.decode() for node in other_nodes if node.text is not None]
    
    # prediction = "\n\n".join(used_udts)
    deps = "\n\n".join(used_udts)
    source = predicted_fn.text.decode() # type: ignore
    # return prediction
    return {"header": deps, "source": source}