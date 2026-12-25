# Redactions for the v0.2.0 archive

Before the v0.2.0 software archive, these files were redacted. Only deployment and account details were removed: Pod IDs and Pod name, private registry image name and digest, Modal image ID, volume ID, data centre, account balance. No measurement, result, verdict or hash of a measured artifact was changed. The original text remains in Git history at commit `9eb803f`.

| File | SHA-256 before (Git-stored, `9eb803f`) | SHA-256 after |
|---|---|---|
| `REPORT.md` | `d5ef85856c3f44f0e6f007321469aba4a14d48b77e7b9db3053125e8b2199e37` | `ec59be1eae721c8af87bd57b5cc3559679ddef29cc2879e92668fcd03fd46657` |
| `artifacts/provenance.json` | `e0fa0931328e775a18d47b6ae6c14ce0aaa12f13100b8e24dfa0eedd4d1cb783` | `a0c0e16f7dce48a03c78f3494539a8f9f39ae29324ac451f4aed91f870c30b20` |
| `code/registration.json` | `4a8dcb9f4d0d0e984a73d1d745b0a3f3c54f1606f72db6c604b4ffa9cedb7df4` | `279035b5163f46b3f2dfacf81d17db9bbcdef72ac8f5d73a3c3c79ddbe4b536b` |

`artifacts/provenance.json` records the SHA-256 of `code/registration.json` as staged for the run, i.e. before redaction.
