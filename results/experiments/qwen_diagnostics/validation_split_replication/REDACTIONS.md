# Redactions for the v0.2.0 archive

Before the v0.2.0 software archive, these files were redacted. Only deployment and account details were removed: Pod ID (also as the local result-directory name in `code/recompute.py` and in the input keys of `reanalysis.json`), Pod name, private registry image name, image digest and local image IDs, volume ID, data centre, account balances and running total. No measurement, result, verdict or hash of a measured artifact was changed. The original text remains in Git history at commit `9eb803f`.

| File | SHA-256 before (Git-stored, `9eb803f`) | SHA-256 after |
|---|---|---|
| `PROTOCOL.md` | `5242bf21110856ab32df9c601228e2eacc698a662849d2c30090f4e0cbec52d1` | `1acc05733d1532fb8d53b809a88e7183a8fc7d08a49936dfc29a9f805aa0fc2f` |
| `RUN-RECORD-H001R.md` | `f837892d0085759d16f237f82d32c1b3ccfba677b705501eb73fc46d1b05e59a` | `8d8004fe8c91b13744bdd02c65c2f086f2e1f27acfeef565204d5b4bdd598b78` |
| `H001R-CHANGES.md` | `c760842cf0533b933342d5e523f2702d3b7dd3c58a28227f2d2a97ca5e8da17d` | `d4bf0031edca3bbdd410c63fadb732ec800b2c559a79ceb474822f74af382dda` |
| `freeze-record.json` | `ca3b5f4b8e4f8753ef476ca328b1b3c00e2d25e88c23f294c09527cecb7f5baf` | `0bd0ff4e18e5c6a1e3fcf46ef142551d96d5c6c4253a319eea4e2db585053d38` |
| `code/recompute.py` | `26bc40e17c2d35d2f04030735caed1a4875a31afd6c6de38c6ad7b33726e7385` | `63e05e21928c7f979e7703e14a06d8d0b47ac290dc7fc3668fdffc5166630c92` |
| `reanalysis.json` | `5f1d20f001e88f5d8590388e9a6d04f54933e1c16401e9049ddc0e69db1e2e31` | `1adbffa757877694a3dc2d6318db8fc9edf909cecf1497679406a7d849a75ba1` |

In `freeze-record.json` only the `image_id` value was replaced. Its other SHA-256 pins, including those of `PROTOCOL.md` and `H001R-CHANGES.md`, refer to the bytes **before** redaction (commit `9eb803f`, kept in Git history).

`code/recompute.py` takes the local result-directory name as an optional second argument (default `<pod>`). Re-run on the original local data, it gives output identical to the original script, and identical to `reanalysis.json` once the directory name is replaced by `<pod>`.
