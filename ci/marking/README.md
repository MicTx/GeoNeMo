<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Source marking

Every tracked GeoNeMo source file starts with this SPDX header, written in the file's
comment style:

```text
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
```

| File | Purpose |
|---|---|
| `add_headers.py` | Adds the header, or checks for it with `--dry-run` |
| `headers.yaml` | Header text, file types, comment styles and files left unmarked |

## Check and apply

Check, as CI's `migration_contract` job does. The command exits 1 and lists each file
that needs the header:

```bash
python3 ci/marking/add_headers.py -c ci/marking/headers.yaml --dry-run
```

Apply to every tracked file that lacks it:

```bash
python3 ci/marking/add_headers.py -c ci/marking/headers.yaml
```

The script needs PyYAML. It reads only files Git tracks, so run `git add` on a new file
before applying. Running it again changes nothing.

Commit a large header pass on its own and list it in `.git-blame-ignore-revs`, so
`git blame` skips it after `git config blame.ignoreRevsFile .git-blame-ignore-revs`.

## Where the header goes

| File type | Style | Placement |
|---|---|---|
| Python, shell, YAML, TOML, Dockerfile | `#` lines | After a shebang or a Docker `# syntax=` line |
| JavaScript, TypeScript | `//` lines | First line |
| CSS | `/* */` block | First line |
| Markdown | `<!-- -->` block | After front matter, such as a `SKILL.md`'s |

JSON, lockfiles, `.env` and `.in` files, images, patches and other data are not
marked: most of these formats cannot hold a comment.

## Files left unmarked

`headers.yaml` lists them, each with its reason:

- Third-party code (`vendor/allenai_s2`, `vendor/maplibre`), which keeps its own
  license and notices.
- Test fixtures.
- Files a tool rewrites, such as Next.js's `next-env.d.ts`.

Generators write the header into the files they produce: `ci/render_pipelines.py`,
`ci/collect_policy.py` and the Console's `scripts/generate-schema.sh`.

## License files

Each published package and each skill carries a copy of the root `LICENSE` (Apache
2.0) and `NOTICE`. `tests/test_marking.py` checks that every copy matches the root and
that every package declares `Apache-2.0` with both files.

## Origin

`add_headers.py` is adapted from an internal NVIDIA project's `scripts/add_headers.py`. Its docstring
lists GeoNeMo's changes, and each one is marked `GeoNeMo:` in the code.
