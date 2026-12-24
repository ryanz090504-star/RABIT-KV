# Redactions for the v0.2.0 archive

Before the v0.2.0 software archive, these files were redacted. Only deployment and account details were removed: the local image ID of the private run image (`image_id`). No measurement, result, verdict or hash of a measured artifact was changed. The original text remains in Git history at commit `9eb803f`.

| File | SHA-256 before (Git-stored, `9eb803f`) | SHA-256 after |
|---|---|---|
| `freeze-record.json` | `5b55ae629270f5bd67ff9fb5220f020d0153208ad18c77bc05183f1d3ab82b55` | `8254e0d01618730cae21d1e621ef738070c8a9ff1206db7c7664d0dda008d135` |

Only the `image_id` value in `freeze-record.json` was replaced; its other SHA-256 pins refer to files that are unchanged.
