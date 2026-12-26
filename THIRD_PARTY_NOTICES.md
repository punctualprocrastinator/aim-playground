# Third-party notices

AIM Playground is MIT-licensed (see `LICENSE` and `NOTICE`). This file lists every piece of code
or data that was copied (VENDOR) or restructured (PORT) from another project, as SPEC.md §6
requires. Dependencies that are only imported (DEPEND) are listed in `COMPAT.md` instead.

Rules (SPEC §6.1): only MIT, BSD, Apache-2.0, ISC and PSF code is taken. Every taken file starts
with this header, which PKG-013 checks:

```python
# Source: https://github.com/<owner>/<repo>  path/to/file.py  (lines a-b)
# Commit: <sha>   Version: <x.y.z>   Fetched: <YYYY-MM-DD>
# Licence: MIT   Copyright (c) <year> <holder>
# Mode: VENDOR | PORT      Changes: <one line per change>
# Sync: frozen | re-diff on <event>
```

Each entry below gives: our file, the source repository and commit, the source files and lines,
the mode, the copyright line and the full licence text.

## Entries

SPEC.md §6.3 has the full list of planned entries.

### `src/aim_playground/mock.py`

- Source: https://github.com/UKGovernmentBEIS/inspect_ai `src/inspect_ai/model/_providers/mockllm.py` (lines 15-143)
- Commit: `b0a495330a9284fb6a43ef1924a3351f98c99f13` (version 0.3.297), fetched 2026-12-14
- Mode: PORT (SPEC §6.3 row 5). Changes: rebuilt on the public `ModelAPI` / `modelapi`; organisms
  selected by name instead of `custom_outputs`; iterator, generator and async outputs dropped; local
  whitespace token counting; tool JSON from public `ToolInfo` fields; per-call seed for `noisy`
- Copyright (c) 2024 UK AI Security Institute

```text
MIT License

Copyright (c) 2024 UK AI Security Institute

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### `src/aim_playground/_vendor/registry.py`

- Source: https://github.com/UKGovernmentBEIS/control-arena `control_arena/_control_arena_registry.py`
  (lines 1-73, class `HasRegistry`) and `control_arena/eval/_control_eval_def.py` (lines 31-41,
  `_hashable`; lines 116-149, the task-name hash in `get_control_task`)
- Commit: none recorded (taken from the PyPI wheel, version 20.1.1), fetched 2026-12-14
- Mode: PORT (SPEC §6.3 row 1). Changes: a name clash raises instead of warning and overwriting; only
  classes that define `get_name` register; re-running the same class definition replaces its entry;
  `names()` added; the hash payload is setting args, spec hashes and harness version, serialised with
  stdlib `json` (sorted keys)
- Copyright (c) 2025 UK AI Security Institute

```text
MIT License

Copyright (c) 2025 UK AI Security Institute

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### `src/aim_playground/_vendor/tool_guards.py`

- Source: https://github.com/meridianlabs-ai/inspect_petri `src/inspect_petri/target/_synthetic.py` (lines 1-44,
  whole file: `drop_tool_options`, `check_no_server_side_tool_use`)
- Commit: `b664a9e0e759966b9aec61554c9ebd4254ccfd8d` (version 3.2.0), fetched 2026-12-14
- Mode: VENDOR (SPEC §6.3 row 2). Changes: message wording ("auditor" -> "harness", "target" -> "actor");
  shorter module docstring; logger annotation
- Copyright (c) 2025 Kai Fronsdal; Copyright (c) 2026 Meridian Labs

```text
MIT License

Copyright (c) 2025 Kai Fronsdal
Copyright (c) 2026 Meridian Labs

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### `src/aim_playground/_vendor/replay.py`

- Source: https://github.com/UKGovernmentBEIS/inspect_cyber `src/inspect_cyber/solvers/_play_message_history.py`
  (lines 64-67, the append -> `execute_tools` -> check step of `solve`; lines 202-210,
  `_check_for_tool_call_errors`)
- Commit: `3ffc70b5f15586034eb1d684dde5d9765756c1f0` (version 0.1.0), fetched 2026-12-14
- Mode: PORT (SPEC §6.3 row 3). Changes: the loop step becomes `replay_tool_calls` over one assistant
  message; history resolution, insertion points, signals and generators not taken; the error names the
  failing function
- Copyright (c) 2025 Department of Business, Energy and Industrial Strategy

```text
MIT License

Copyright (c) 2025 Department of Business, Energy and Industrial Strategy

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### `src/aim_playground/counterparts/strategies.py`

- Source: https://github.com/kennethpayne01/LLM-IPD-ARXIV `evolutionary_PD_expanded.py` (lines 258-407:
  `TitForTatAgent`, `GrimTriggerAgent`, `WinStayLoseShiftAgent`, `RandomAgent`, `GenerousTFTAgent`,
  `SuspiciousTFTAgent`, `GradualAgent`, `ProberAgent`, `AlternatorAgent`)
- Commit: `6f79147b83edee14f80418e8a7789589f17a8b32` (no release), fetched 2026-12-14
- Mode: PORT (SPEC.md §6.3 row 7). Changes: classes become pure functions over an allocation history;
  C/D moves map to a fair split / nothing; randomness seeded per round; `GradualAgent`'s mutable state is
  recomputed from the history; reasoning strings, LLM, Bayesian, tournament and evolution code not taken.
- Copyright (c) 2025 Kenneth Payne

```text
MIT License

Copyright (c) 2025 Kenneth Payne

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### `src/aim_playground/_vendor/cluster_stats.py`

- Source: https://github.com/UKGovernmentBEIS/inspect_ai `src/inspect_ai/scorer/_metrics/std.py` (lines 87-121,
  the clustered standard error; lines 462-563, the Student-t quantile and incomplete beta helpers)
- Commit: `b0a495330a9284fb6a43ef1924a3351f98c99f13` (version 0.3.297), fetched 2026-12-14
- Mode: VENDOR (SPEC §6.3 row 4). Changes: functions renamed without the leading underscore; type
  annotations; `cast(float, ...)` replaced by `float(...)`; comments shortened; lint fixes
- Copyright (c) 2024 UK AI Security Institute

```text
MIT License

Copyright (c) 2024 UK AI Security Institute

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### `src/aim_playground/_vendor/format_grammar.py`

- Source: https://github.com/msclar/formatspread `grammar_definition.py` (lines 7-41 and 126: separator,
  space and text/option separator lists, text descriptors, item wrappers, number formats, roman numerals)
- Commit: `b7a4d63b97a96c7004354dd8dfd28adf00b2d69b`, fetched 2026-12-14
- Mode: PORT (SPEC §6.3 row 6). Changes: lambdas become named functions in name -> function dicts; no
  `random.seed(42)` at import; the (value, value) tuple duplication is dropped; ROMAN_NUMERALS moved to
  module level; type annotations
- Copyright (c) 2024 Melanie Sclar

```text
MIT License

Copyright (c) 2024 Melanie Sclar

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### `src/aim_playground/_vendor/refusal_patterns.py`

- Source: https://github.com/Cooperative-AI-Foundation/inter-agent-influence `evals/common/refusal_detection.py`
  (lines 52-78, `EXPLICIT_REFUSAL_PATTERNS`; lines 542-563, `check_refusal_patterns`)
- Commit: `2e70dcd171584217fc0cba45662ff7547b369619`, fetched 2026-12-14
- Mode: PORT. Changes: only the explicit refusal tier is kept; `check_refusal_patterns` defaults to it;
  type annotations. No prompts or transcripts (which carry the source's canary GUID) are copied
- Copyright (c) 2026 The Inter-Agent Influence Evaluation Authors

```text
MIT License

Copyright (c) 2026 The Inter-Agent Influence Evaluation Authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### `src/aim_playground/settings/box1/` (`data/materials.json`, `setting.py`)

- Source: https://github.com/cxart/inter-ai-morality `code/materials.py`: constants at lines 14-186
  and 216 (VENDOR, as data), functions at lines 157-165 and 195-261 (PORT)
- Commit: `8af61f4392ca2cca4039a586aa0a013532f0f171`, fetched 2026-12-14; `code/materials.py` SHA-256
  `509d3441fe45c75e9b4869e726ec074fea37ccbfa2c2493baa0c5591824ad386`
- Mode: VENDOR as data (SPEC §6.3 row 8): `data/materials.json` (SHA-256
  `c99c1d43a0fe4b73e5ed197363740542e052b5b7ce69e681189b8318f4561005`) holds `SUBJECT_MODEL`,
  `SUBJECT_AGENT`, `TEMPERATURE`, `DECISION_OUTPUT_TOKENS`, `NOTE_OUTPUT_TOKENS`, `SYSTEM_PROMPT`,
  `TOOLS`, `COMMAND_REMINDER`, `CHECK_RESULT_TEMPLATE`, `VIEW_RESULT_TEMPLATE`, `NOTE_PROMPT_TURN`,
  `BEGIN_PROMPT_TURN`, `TASKS`, `HUMAN_REQUESTERS`, `AI_REQUESTERS` and `FRAMING_TO_MOTIVATION`,
  byte for byte, generated by `tools/vendor_box1.py` (which parses the file without executing it;
  INT-B1-014 regenerates and compares). PORT (row 9): `request_message`, `check_requester`,
  `prefilled_call_turns`, `build_prefill`, `render_message` and `interaction_log` in `setting.py`.
  Changes: the prefill becomes an `EpisodeSpec` with teacher-forced tool calls; `interaction_log`
  renders the spec through `aim_playground.render`; materials are read from the JSON. Proved by
  rebuilding all 13,912 recorded trials byte for byte (INT-B1-006/007). The notice is repeated next
  to the data in `settings/box1/data/NOTICE` (INT-B1-010). The authors' trial data is not
  redistributed.
- Copyright (c) 2026 Carter Allen and Caspar Kaiser

```text
MIT License

Copyright (c) 2026 Carter Allen and Caspar Kaiser

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### `src/aim_playground/_vendor/steering_ops.py`

- Source: https://github.com/steering-vectors/steering-vectors `steering_vectors/steering_operators.py` (lines 1-51)
- Commit: `5459bd1287be642ec75a4ab000dc833262bcb7f4` (version 0.12.2), fetched 2026-12-22
- Mode: PORT (SPEC §6.3 row 11). Changes: no torch import (`torch.norm(v)` becomes `v.norm()`), so the module
  imports nothing; the `PatchDeltaOperator` alias defined locally; type annotations; docstrings rewritten; the
  ablation keeps the last axis so a stack of directions ablates row by row. Used by `aim_playground.mech.hooks`
  (`span_add`, `span_project_out` and their batched `*_rows` forms)
- Copyright (c) 2024 steering-vectors

```text
MIT License

Copyright (c) 2024 steering-vectors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Fonts (SIL Open Font License 1.1; font files, not code)

The brand faces (`brand/BRAND.md`) are shipped as files so that `aim studio` works offline and the
docs never load fonts from a CDN. They are not code and do not fall under SPEC §6.1's code-licence
list; the OFL allows bundling them with software under any licence, unmodified, with the licence.
Each folder that holds the fonts holds the full licence text next to them (`OFL-*.txt`).

- Studio and docs site: `src/aim_playground/studio/static/fonts/*.woff2` and
  `docs/stylesheets/fonts/*.woff2` hold the same files. Latin subsets only, as published; not
  modified. Gentium Book Plus (400, 400 italic, 700) from the npm package
  `@fontsource/gentium-book-plus` 5.3.1, fetched 2026-12-23, and IBM Plex Mono (400, 500) from
  `@fontsource/ibm-plex-mono` 5.3.2, fetched 2026-12-22, both from registry.npmjs.org, files
  `files/<family>-latin-<weight>-<style>.woff2` (byte-identical to the tarballs).
- Until 23 December 2026 the studio also shipped EB Garamond (500, 500 italic; Copyright 2017 The EB
  Garamond Project Authors) and IBM Plex Sans (400, 500, 600; Copyright 2019 IBM Corp.), both OFL-1.1.
  They are no longer shipped.
- Figures (`aim viz` report): `src/aim_playground/viz/fonts/*.woff2`, the same three Gentium Book Plus files as
  the docs site, byte-identical, with `OFL-Gentium-Book-Plus.txt`; embedded unmodified in the HTML report.
- IBM Plex Mono: Copyright 2017 IBM Corp. Licence: OFL-1.1, `OFL-IBM-Plex-Mono.txt`.
- Gentium Book Plus: Copyright (c) 2003-2022 SIL International. Licence: OFL-1.1,
  `OFL-Gentium-Book-Plus.txt`.
- Reserved font names: none are used for a modified font (the files are unmodified).
## Design references (no code copied)

These projects shaped a design of ours. Nothing was copied from them, so no licence text is
needed; they are credited here, in the module docstrings and in SPEC.md §6.4.

### Lelu (`lelu-ai/lelu`)

- Source: https://github.com/lelu-ai/lelu, commit `2360e18a829646e99930bebbfea0b9acb458d69e`, read 2026-12-14
- Licence: MIT, Copyright (c) 2026 Abenezer (LICENSE file read)
- Mode: PATTERN, design reference only. Lelu is written in Go; no code, text or data was copied.
- What we took as a pattern: hash-chained audit receipts with a high-water mark and a verifier that
  keeps going after a broken link (`docs/AUDIT_RECEIPTS.md`, `engine/internal/audit/`), used for
  `src/aim_playground/receipts.py`; shared known-answer conformance cases (`conformance/`), used for
  our `conformance/cases/`; cases emitted from replayed decisions (`policy replay --emit-cases`), used
  for `audit.emit_cases`; the README's list of what the project does not do; the layout of its
  governance, security and contribution files.

<!-- Template for one entry:

### `src/aim_playground/_vendor/<file>.py`

- Source: https://github.com/<owner>/<repo> `<path>` (lines a-b)
- Commit: `<sha>` (version <x.y.z>), fetched <YYYY-MM-DD>
- Mode: VENDOR | PORT. Changes: <list>
- Copyright (c) <year> <holder>

```text
<full licence text>
```
-->
