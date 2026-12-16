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
2. **Clang -Os byte distance (Table VIII).** In the clang -Os runs the byte-distance reference was built with gcc at -Os, not taken from the original gcc -O2 build that the other compiler-shift rows use. The stored values reproduce, but the method text does not describe them. The -O2 rows, the learned reranker and log-prob are not affected. Both alternatives are recomputed (`scratch/ae/r1_followup/B_clang_Os_byte_dist.md`); which one the table uses is still to be decided:

   | Byte Dist cell (Acc / Edit / Comp) | Stored (gcc -Os ref) | Original gcc -O2 binary | Matched clang -Os ref |
   |---|---|---|---|
   | Stripped Real-Os | 63.7 / 57.3 / 99.6 | 65.3 / 57.4 / 99.8 | 78.5 / 54.6 / 99.7 |
   | Stripped Synth-Os (Edit / Comp) | 61.8 / 96.6 | 62.1 / 96.7 | 60.2 / 96.8 |
   | Unstripped Real-Os | 64.2 / 47.4 / 99.4 | 61.8 / 47.8 / 99.5 | 79.8 / 43.8 / 99.3 |
   | Unstripped Synth-Os | 45.5 / 38.3 / 94.5 | 45.1 / 38.7 / 94.5 | 50.3 / 36.8 / 94.5 |

   With the original binary every ranking and bold/underline in the -Os columns is unchanged. With the matched clang -Os reference, Byte Dist beats the learned reranker on Real-Os (78.5 vs 70.2 stripped, 79.8 vs 60.4 unstripped).
3. **Decaf-1.3B, unstripped Synth-O0 (Table VII): use the complete evaluation.** The paper row came from an evaluation that silently dropped candidates: `scripts/evaluator.py` discards a candidate whose evaluation raises, and that run hit storage pressure, keeping 21,606 of 32,000 candidates (105 rows with none). Scoring those empty rows with Edit 1.0 reproduces all four paper values exactly. The 2026-05-12 evaluation of the same generations (same checkpoint and config) is complete; use it:

   | Metric | Paper | Complete evaluation |
   |---|---|---|
   | Acc | 33.6 | 44.1 |
   | BM | 19.5 | 20.8 |
   | Edit | 46.9 | 41.6 |
   | Comp | 70.3 | 76.6 |

   Details: `scratch/ae/r1_followup/A_decaf13b_unstripped_synthO0.md`. Four more evaluations behind paper cells also lost candidates (no empty rows): 6.7B stripped Real-O2 (19,040 of 32,000 kept), 1.3B stripped Real-O2 (29,431), 1.3B stripped Real-O0 (31,266), 6.7B stripped Real-O0 (30,858). Their paper values match the stored files, but N=1, best-of-32 and rerank there used the surviving candidates only.
4. **Juliet build flags.** The paper says the Juliet binaries were built with `-O2 -fno-inline`. The Juliet `CMakeLists.txt` has `add_compile_options(-O0)` active and the `-O2 -fno-inline` line commented out, and the binaries have -O0 code shape (frame pointer set up in every function, locals stored and reloaded, no inlining). Fix the text to -O0, or rebuild at -O2 and rerun.
