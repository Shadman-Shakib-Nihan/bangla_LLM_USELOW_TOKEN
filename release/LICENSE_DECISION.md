# License Decision

Status: finalized on 2026-12-02.

## Final decisions

| Material | License | Location |
| --- | --- | --- |
| Project source code, scripts, tests, and documentation | MIT License | [`LICENSE`](../LICENSE) |
| Project-created datasets, splits, drafted questions, human annotations, and evaluation artifacts under `data/`, `results/`, and `release/` | CC BY-SA 4.0 | [`DATA_LICENSE.md`](../DATA_LICENSE.md) |

Copyright (c) 2026 Shadman Shakib Nihan.

## Scope

The MIT License covers repository code, including analysis scripts, rebuild
tooling, tests, and documentation source. The CC BY-SA 4.0 license covers the
project-created data and annotation artifacts, including datasets, splits,
drafted questions, human review sheets, evaluation tables, reports, and release
artifacts.

## Upstream attribution

The data and evaluation artifacts incorporate or derive from upstream sources.
Those sources remain subject to their own terms:

- **Bangla Wikipedia**: CC BY-SA 3.0/4.0.
- **TyDi QA**: Apache-2.0.
- **MIRACL**: Apache-2.0.
- **FLORES-200**: CC BY-SA 4.0.

The project licenses do not override upstream rights. Upstream notices and
attribution information must be retained. See
[`DATA_LICENSE.md`](../DATA_LICENSE.md) for details and links.

## Release guidance

- Code may be redistributed under the MIT License with the copyright and
  permission notice.
- Project-created data and annotations may be redistributed under CC BY-SA 4.0
  with attribution, a link to the license, an indication of changes, and
  share-alike terms for adaptations.
- Do not remove upstream license notices or attribution.
- Do not represent third-party material as solely project-licensed where an
  upstream license applies.

This document records the project's license choices; it is not legal advice.
