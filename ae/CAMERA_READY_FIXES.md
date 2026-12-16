# Camera-ready fixes

Differences between the NDSS submission and the stored results, found while recomputing the tables (`scripts/make_tables.py`, `ae/paper_cells.csv`). Table numbers are NDSS submission numbers.

## Rounding differences

The first eight cells are `within_rounding` in `make_tables.py`: the stored value was rounded to two decimals and then to one. Rounding the stored value once gives the value in the last column. The last row (54.5) is reported as `differs`.

| Table | Row | Column | Paper | Stored | Reason | Rounded once |
|---|---|---|---|---|---|---|
| III | Unstripped, LLM4Decompile (N=1) | Real-O0 Edit | 44.5 | 44.551 | Two-step rounding (44.55 -> 44.5) | 44.6 |
| IV | Unstripped, LLM4Decompile | Real-O0 Edit | 44.5 | 44.551 | Same value as above | 44.6 |
| VI | Unstripped, LLM4Decompile (N=1) | Real-O0 Edit | 44.5 | 44.551 | Same value as above | 44.6 |
| VII | Unstripped, LLM4Decompile | Real-O0 Edit | 44.5 | 44.551 | Same value as above | 44.6 |
| VI | Stripped, LLM4Decompile + Byte Dist | Synth-O2 Edit | 76.3 | 76.355 | Two-step rounding (76.35 -> 76.3) | 76.4 |
| VII | Stripped, Decaf-1.3B | Synth-O2 Edit | 68.4 | 68.349 | Two-step rounding (68.35 -> 68.4) | 68.3 |
| VII | Unstripped, Decaf-22B + Decaf ReRanker | Synth-O2 Edit | 36.9 | 36.954 | Two-step rounding (36.95 -> 36.9) | 37.0 |
| VIII | Unstripped, Decaf ReRanker | Real-Os (Clang) Edit | 49.6 | 49.549 | Two-step rounding (49.55 -> 49.6) | 49.5 |
| VII | Unstripped, Decaf-22B + Decaf ReRanker | Synth-O2 Acc | 54.5 | 54.6 | Every stored run of this reranker gives 54.6; the source of 54.5 is not known | 54.6 |

## Other corrections for camera-ready

1. **Juliet caption.** The caption says 296 functions. The evaluated manifest has 238 functions, and all 16 Juliet values are computed over those 238. Change 296 to 238.
2. **Clang -Os byte distance (Table VIII).** In the clang -Os runs the byte-distance reference was built with gcc at -Os, not taken from the original gcc -O2 build that the other compiler-shift rows use. The stored values reproduce, but the method text does not describe them. Fix the method text; the -Os Byte Dist numbers are pending a recompute with the gcc -O2 reference. The -O2 rows, the learned reranker and log-prob are not affected.
3. **Decaf-1.3B, unstripped Synth-O0 (Table VII), under investigation.** The stored evaluation file was regenerated on 2026-05-12, after the submission.

   | Metric | Paper | Stored |
   |---|---|---|
   | Acc | 33.6 | 44.1 |
   | BM | 19.5 | 20.8 |
   | Edit | 46.9 | 41.6 |
   | Comp | 70.3 | 76.6 |

   The first candidate of each row in the older `reranking/byte_dist` file (built on the earlier evaluation) gives the paper's Acc, BM and Comp, but Edit 36.4. No file on disk gives Edit 46.9.
4. **Juliet build flags.** The paper says the Juliet binaries were built with `-O2 -fno-inline`. The Juliet `CMakeLists.txt` has `add_compile_options(-O0)` active and the `-O2 -fno-inline` line commented out, and the binaries have -O0 code shape (frame pointer set up in every function, locals stored and reloaded, no inlining). Fix the text to -O0, or rebuild at -O2 and rerun.
