# Recorded group logs (test fixtures, experimental)

Small `aim/mock` logs of group episodes (SPEC §4.3.18, §13), for tests of the audit, the studio and other
tools that read group runs. Mock output only: no real model text. A file here is exactly what the recorded
command wrote; `manifest.json` records its SHA-256, the commit and the command, and `expect` what readers
must still find in it (INT-GRP-008). The group format is experimental: there is one log per `group_version` ("0" to "4"; "3" is an addressed run, G-1); when it
changes, record a new log next to the others instead of editing one. `group_reserve_n3_v4.eval` was
re-recorded once, before version "4" reached a release, when its member transcripts lost their random ids.
