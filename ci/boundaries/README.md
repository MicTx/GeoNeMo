<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Import rules

These files hold the dependency rules described in
[Import rules](../../docs/contribute/import-rules.md) (rule R1). [`ci/import_rules.py`](../import_rules.py) checks them, and the root test
`tests/test_import_rules.py` runs that check in the `migration_contract` job, where it blocks
merges. The design diagrams (`docs/diagrams/build.py`) read the same
files.

- [`tiers.toml`](tiers.toml) gives every module in the scanned Python packages a tier through
  path rules. The longest matching path wins.
  - Tiers in the toolkit: `core`, `knowledge`, `tools`, `skills`, `contracts`.
  - Packs: `pack:<name>`. The packs a pack requires are its `geonemo-pack-*` package
    dependencies in `packs/<name>/pyproject.toml` (design section 6.6), the same graph the
    package installs.
  - Reference parts: `refapp`, `reforch`. They may import `contracts/` and core's router
    extension, the core modules listed under `[router_extension]`, and nothing else in the
    repository.
  - `split`: the module mixes tiers today.
  - `[old_names]`: the old package names (decision P3) and the only files that may still
    import them.
- [`allowlist.txt`](allowlist.txt) lists the imports that break the rules today, each with its
  follow-up issue. It may only shrink, and `allowlist_max` in `tiers.toml` caps its length.

The check also reads each scanned folder's `scripts/` and `tests/`, with the folder's tier.
They may import any required folder, but follow their folder's rules for code in `packs/` and
`reference/`, including test and script modules imported by name (pytest's `pythonpath` in
the root `pyproject.toml`) and module paths loaded from a string. A folder that is not here,
such as a deleted optional part, is skipped, and its allowlist entries are not stale.

When the check fails:

- **A module matches no rule.** Add a rule for it to `tiers.toml`. New modules in an existing
  subpackage inherit that subpackage's tier. A new module at the top of a package that mixes
  tiers (such as `geonemo_services/`) needs its own rule.
- **A new import breaks a rule.** Change the import: go through `contracts/` or the extension
  registry instead (design section 6.1). A test or script that needs an optional part belongs
  in that part's folder, or in a support folder that skips the part when it is missing. Do not
  add it to the allowlist.
- **A file imports an old package name.** Import the new name. Only code that runs in the
  previous release's image (P71) is exempt.
- **An allowlist entry no longer occurs.** You fixed an import. Run
  `python3 ci/import_rules.py --write-allowlist`, and lower `allowlist_max` to the new length.

When the diagrams' block list and `tiers.toml` disagree about a module,
`docs/diagrams/build.py --check` fails, so the two stay in step.

```bash
python3 ci/import_rules.py
```
