# Redactions for the v0.2.0 archive

Before the v0.2.0 software archive, these files were redacted. Only deployment and account details were removed: Modal app, function-call, volume and image IDs. No measurement, result, verdict or hash of a measured artifact was changed. The original text remains in Git history at commit `9eb803f`.

| File | SHA-256 before (Git-stored, `9eb803f`) | SHA-256 after |
|---|---|---|
| `REPORT.md` | `6d2b965ff4bcbb9d6ea1028144a2be5285f51e2b845366884a1cc436f675474b` | `4492668bb6274a4f276e197d58fd634715ab985926b1bbf370acfad402eda58d` |
| `artifacts/provenance.json` | `9a3b7f23b887f444dae4ca1021016ff61b1fa7aee3474aaf26db90bf258c2366` | `720788da3d56c74f8bd9428cbf94e860104ba2d48d026e8e55b049760f3d3a3f` |
| `code/registration.json` | `09cf9bd237fc8e63e957fb375d0ed024da5bd2b36ae55bdf5416a512f776bba4` | `a9d8cb37268bdb881ef7f94fa66d025d7ea584d1f6bd5bc9570bcf3a9dda04de` |

`artifacts/provenance.json` records the SHA-256 of `code/registration.json` as staged for the run, i.e. before redaction.
