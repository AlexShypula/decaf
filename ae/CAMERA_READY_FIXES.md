# Camera-ready fixes

Differences between the NDSS submission and the stored results, found while recomputing the tables (`scripts/make_tables.py`, `ae/paper_cells.csv`). Table numbers are NDSS submission numbers.

## Rounding differences

The first eight cells are `within_rounding` in `make_tables.py`: the stored value was rounded to two decimals and then to one. Rounding the stored value once gives the value in the last column. The last row (54.5) is a typo in the submitted paper and is reported as `differs`.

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
| VII | Unstripped, Decaf-22B + Decaf ReRanker | Synth-O2 Acc | 54.5 | 54.6 | Typo in the submitted paper: every stored run of this reranker gives 54.6 | 54.6 |

## Other corrections for camera-ready

1. **Juliet caption.** The caption says 296 functions. The evaluated manifest has 238 functions, and all 16 Juliet values are computed over those 238. Change 296 to 238.
2. **Clang -Os byte distance (Table VIII). Decided: replace with the original-binary values.** We incorrectly used a gcc -Os build as the byte-distance reference for the clang -Os Byte Dist cells. The caption says Byte Dist is the distance to the original binary (the gcc -O2 build), and that is the realistic setting. The -O2 columns, None, Log Prob and the learned reranker are not affected. Corrected values (`scratch/ae/r1_followup/b_clang_os/b_results.json`, `paperO2`):

   | Byte Dist, -Os column | Acc (paper -> new) | Edit (paper -> new) | Comp (paper -> new) |
   |---|---|---|---|
   | Stripped Real | 63.7 -> 65.3 | 57.3 -> 57.4 | 99.6 -> 99.8 |
   | Stripped Synth | -- | 61.8 -> 62.1 | 96.6 -> 96.7 |
   | Unstripped Real | 64.2 -> 61.8 | 47.4 -> 47.8 | 99.4 -> 99.5 |
   | Unstripped Synth | 45.5 -> 45.1 | 38.3 -> 38.7 | 94.5 -> 94.5 |

   Two marks change, both in the stripped Real-Os columns: Acc, Byte Dist 65.3 now beats Log Prob 64.2, so the underline (second best) moves from Log Prob to Byte Dist (ReRanker 70.2 stays bold); Comp, Byte Dist 99.8 ties ReRanker 99.8, so both are bold and no cell is underlined. Every other -Os mark is unchanged. No sentence changes: the appendix stress-test paragraph and the discussion cite only None 59.1 and ReRanker 70.5 / 70.2, and the caption ("bytewise distance to original binary") becomes accurate.

   Additional check, not the fix: with a matched clang -Os reference (target and candidates both built by clang -Os), Byte Dist would be 78.5 / 54.6 / 99.7 (stripped Real), 60.2 / 96.8 (stripped Synth), 79.8 / 43.8 / 99.3 (unstripped Real), 50.3 / 36.8 / 94.5 (unstripped Synth), best on Real-Os Acc. Details: `scratch/ae/r1_followup/B_clang_Os_byte_dist.md`.
3. **Decaf-1.3B, unstripped Synth-O0 (Table VII): use the complete evaluation.** The paper row came from an evaluation that silently dropped candidates: `scripts/evaluator.py` discards a candidate whose evaluation raises, and that run hit storage pressure, keeping 21,606 of 32,000 candidates (105 rows with none). Scoring those empty rows with Edit 1.0 reproduces all four paper values exactly. The 2026-05-12 evaluation of the same generations (same checkpoint and config) is complete; use it:

   | Metric | Paper | Complete evaluation |
   |---|---|---|
   | Acc | 33.6 | 44.1 |
   | BM | 19.5 | 20.8 |
   | Edit | 46.9 | 41.6 |
   | Comp | 70.3 | 76.6 |

   Details: `scratch/ae/r1_followup/A_decaf13b_unstripped_synthO0.md`. Four more evaluations behind paper cells also lost candidates (no empty rows): 6.7B stripped Real-O2 (19,040 of 32,000 kept), 1.3B stripped Real-O2 (29,431), 1.3B stripped Real-O0 (31,266), 6.7B stripped Real-O0 (30,858). Their paper values match the stored files, but N=1, best-of-32 and rerank there used the surviving candidates only. Decided: the paper reports updated numbers for these four, with a note that we found some inconsistencies and updated the results. The complete numbers come from the 2026-11-19 fill (`detailed_results_filled.jsonl` next to each stored file: the April rows with every missing candidate evaluated with the same `evaluation_config.yaml`, 32,000 candidates each, 0 evaluation errors). Tables IV and VII, stripped rows, N=1 (`scratch/ae/drop_filled_metrics.py`):

   | Row | Column | Acc | BM | Edit | Comp |
   |---|---|---|---|---|---|
   | Decaf-1.3B | Real-O0 | 47.6 -> 47.7 | 17.8 -> 17.5 | 59.2 -> 59.2 | 89.7 -> 89.7 |
   | Decaf-1.3B | Real-O2 | 37.8 -> 38.4 | 25.4 -> 25.2 | 62.9 -> 62.8 | 87.1 -> 87.6 |
   | Decaf-6.7B | Real-O0 | 54.9 -> 56.0 | 21.0 -> 21.1 | 57.7 -> 57.7 | 91.3 -> 91.8 |
   | Decaf-6.7B | Real-O2 | 35.8 -> 42.5 | 29.3 -> 30.8 | 61.2 -> 61.0 | 91.1 -> 92.5 |

   No bold or underline is in these rows, and none of the new values passes a marked cell. With the update, Decaf-6.7B is above Decaf-1.3B on stripped Real-O2 Acc (42.5 vs 38.4; the paper had 35.8 vs 37.8). Caveat: in the April 6.7B Real-O2 eval, 704 kept candidates are byte-exact but failed I/O; the fill did not re-score them, so 6.7B Real-O2 Acc may still be slightly low. A full re-evaluation of all four (every candidate, new output directories) is running as a cross-check.
4. **Juliet build flags.** The paper says the Juliet binaries were built with `-O2 -fno-inline`. The Juliet `CMakeLists.txt` has `add_compile_options(-O0)` active and the `-O2 -fno-inline` line commented out, and the binaries have -O0 code shape (frame pointer set up in every function, locals stored and reloaded, no inlining). Fix the text to -O0, or rebuild at -O2 and rerun.
