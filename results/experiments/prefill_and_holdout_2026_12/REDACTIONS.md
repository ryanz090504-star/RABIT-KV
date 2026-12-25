# Redactions for the v0.2.0 archive

Before the v0.2.0 software archive, these files were redacted. Only deployment and account details were removed: Pod IDs (replaced by the run labels timed-ab, a3, a4, a5, ho1 or by "(redacted)"); in the results index, also the serving-image digest. No measurement, result, verdict or hash of a measured artifact was changed. The original text remains in Git history at commit `9eb803f`.

| File | SHA-256 before (Git-stored, `9eb803f`) | SHA-256 after |
|---|---|---|
| `README.md` | `c11c68947ad98a0a791ea919dc5a5034a97f575edeecdfe60354e52042dc85f1` | `e1735a95c189ee6e79fb3d1834e063421b69af09f23a6bcdd441edc9bb61247f` |
| `provenance.json` | `0431c39c8dc7d466727398048a52f6f98bd75358e58071cc2e5bc90586a6208c` | `ebf4690f127a84d7ad8c487d72fc25118132b7310d717687bf4226f4d755df3a` |
| `scripts/recompute.py` | `955c2a8c4f52ffb1a477ed0a33812d9806798b89f1ce52c6cc456263b600669e` | `34ac7d57fc15e4e6abba8af80d858507863dc9a7287615f2381b835b4c2ada9c` |
| `docs/research/RESULTS_INDEX_2026_12.md` (repository path) | `6d55c93ea9ffe8f009da595389257c35bdb249a907ed73851fca94897df900d9` | `6123caf343d071ba00e4029b156507d0dd735ed91a7ea0bd0fd942fdd957c478` |

`MANIFEST.sha256` is regenerated for the redacted files and this note. `provenance.json` still records the SHA-256 of the frozen outputs and tables as produced; those files are unchanged. `scripts/recompute.py` passes all 95 checks after the redaction.
