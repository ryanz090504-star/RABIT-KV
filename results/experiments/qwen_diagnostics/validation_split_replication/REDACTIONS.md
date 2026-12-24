# Redactions for the v0.2.0 archive

Before the v0.2.0 software archive, these files were redacted. Only deployment and account details were removed: Pod ID (also as the local result-directory name in code/recompute.py and in the input keys of reanalysis.json), Pod name, private registry image name (digests are kept), volume ID, data centre, account balances and running total. No measurement, result, verdict or hash of a measured artifact was changed. The original text remains in Git history at commit `9eb803f`.

| File | SHA-256 before (Git-stored, `9eb803f`) | SHA-256 after |
|---|---|---|
| `PROTOCOL.md` | `5242bf21110856ab32df9c601228e2eacc698a662849d2c30090f4e0cbec52d1` | `005589f0cb6aa82d7d5989cd812f0808dbf7acce4e8b264e477ba1f0b769c258` |
| `RUN-RECORD-H001R.md` | `f837892d0085759d16f237f82d32c1b3ccfba677b705501eb73fc46d1b05e59a` | `499c19436a2d60b5311b9bbfbd8015a72fba686c0216d66b498cec0a18a8e61f` |
| `H001R-CHANGES.md` | `c760842cf0533b933342d5e523f2702d3b7dd3c58a28227f2d2a97ca5e8da17d` | `907914c02af7d9a9767965e3d7db812aa9b1355a8514f198ac0c7f8152c85799` |
| `code/recompute.py` | `26bc40e17c2d35d2f04030735caed1a4875a31afd6c6de38c6ad7b33726e7385` | `63e05e21928c7f979e7703e14a06d8d0b47ac290dc7fc3668fdffc5166630c92` |
| `reanalysis.json` | `5f1d20f001e88f5d8590388e9a6d04f54933e1c16401e9049ddc0e69db1e2e31` | `1adbffa757877694a3dc2d6318db8fc9edf909cecf1497679406a7d849a75ba1` |

`freeze-record.json` pins `PROTOCOL.md` and `H001R-CHANGES.md` by their original SHA-256. Those pins refer to the original bytes, which remain in Git history at `9eb803f`; `freeze-record.json` itself is unchanged.

`code/recompute.py` now takes the local result-directory name as an optional second argument (default `<pod>`). Re-run on the original local data before release, it produced output identical to the original script, and identical to `reanalysis.json` once the directory name is replaced by `<pod>`.
