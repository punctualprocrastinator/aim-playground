# Golden logs (log back-compat, GOLD-007 and GOLD-011...012)

Logs written by earlier versions of AIM Playground. Every release must still load, audit and
render a card from each of them. They are never edited: a file here is exactly what the old
version wrote, and `manifest.json` records its SHA-256, the commit that wrote it and the command.

To add one (for example at each release tag):

1. Export the old tree without touching your checkout: `git archive <commit> | tar -x -C <dir>`.
2. Make a fresh virtual environment and install `inspect-ai==<version>` and `<dir>` (not editable).
3. In an empty directory run the manifest's command with `--log-dir ./logs` (offline, `aim/mock`).
4. Copy the log here, add its entry to `manifest.json` with `sha256sum`, and say what the
   release changed in `written_by.release`.

`expect` lists what every later version must still conclude from the log.
