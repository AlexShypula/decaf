import bm25s
import os
import json


class BM25Retriever:
    def __init__(self, retriever_root_path: str):
        self.retriever_root_path = retriever_root_path
        self.retriever_path = os.path.join(self.retriever_root_path, "retriever_with_corpus")
        self.index_to_value_path = os.path.join(self.retriever_root_path, "index_to_value.json")
        self.retriever = bm25s.BM25.load(self.retriever_path, load_corpus=True)
        with open(self.index_to_value_path, "r") as f:
            self.index_to_value = json.load(f)

    def retrieve(self, query, k=10):
        query_tokens = bm25s.tokenize(query)
        results, scores = self.retriever.retrieve(query_tokens, k=k)
        print("debug 1")
        final_results = []
        for i in range(results.shape[1]):
            index_corpus_dict, score = results[0, i], scores[0, i]
            id = index_corpus_dict["id"]
            key = index_corpus_dict["text"]
            doc = self.index_to_value[str(id)]
            final_results.append({
                "id": id,
                "key": key,
                "full_context": doc,
                "score": score
            })
        return final_results
    

def extract_ref_asm_and_diff(s):
    if "# This is the reference assembly" in s: 
        start_idx = s.find("# This is the reference assembly")
        if start_idx != -1:
            ref_asm_and_diff = s[start_idx:]
            return ref_asm_and_diff
    return None

class AsmEditRetriever(BM25Retriever): 
    def __init__(self, retriever_root_path: str):
        super().__init__(retriever_root_path)
    
    def _extract_asm_and_diff_from_prompt(prompt: str): 
        ref_asm_and_diff = extract_ref_asm_and_diff(prompt)
        if ref_asm_and_diff is not None:
            return ref_asm_and_diff
        return None
    
    def retrieve_from_prompt(prompt: str, k=10): 
        ref_asm_and_diff = self._extract_asm_and_diff_from_prompt(prompt)
        if ref_asm_and_diff is not None:
            return self.retrieve(ref_asm_and_diff, k=k)
        return []
        
