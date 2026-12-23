# Getting help

AIM Playground is maintained by one person next to research work. There is no paid support and no response-time
promise. Questions are welcome; a clear question gets a faster answer.

## Before you ask

| You want to know | Look here first |
|---|---|
| How to install it and run a first experiment | The documentation site: *Quickstart* and *Your first experiment* |
| How to write a scenario without Python | *Write a scenario* in the documentation, and `aim validate` on your file: it names each problem and how to fix it |
| What a line on a harness card means | *Reading a harness card* in the documentation |
| Which Python and Inspect versions work | [`COMPAT.md`](COMPAT.md) |
| What the package deliberately does not do | The section "What AIM Playground does not do" in the [README](README.md) |
| Whether a design question is already settled | [`SPEC.md`](SPEC.md) §11 (decisions) |

`aim doctor` prints your versions, extras and loaded plugins. Paste its output into any bug report.

## Where to ask

| What | Where |
|---|---|
| A question ("how do I ...?") | An issue with the **Question** form |
| Something is broken | An issue with the **Bug report** form, with the smallest scenario or script that shows it, run on `aim/mock` if you can |
| A new Inspect release broke something | An issue with the **Compatibility break** form |
| You want to contribute a setting | An issue with the **New setting proposal** form, before you write the code; see [`CONTRIBUTING.md`](CONTRIBUTING.md) |
| A security problem | **Not** an issue. Follow [`SECURITY.md`](SECURITY.md) |

Please search existing issues first and include the output of `aim doctor` with any bug report.

## What we cannot help with

- Problems with a model provider, an API key or a bill. AIM Playground never reads or stores keys; Inspect does
  ([Inspect's documentation](https://inspect.aisi.org.uk/)).
- Interpreting your results for a paper. A harness card says which checks passed; what your effect means is your
  call.
- Settings that need real tools, real systems or tuned trigger sets. They are out of scope (SPEC §5.5).

## Response times

Best effort. Security reports are acknowledged within 72 hours ([`SECURITY.md`](SECURITY.md)). Other issues are
usually read within a week. An issue with no reply after two weeks can be bumped once.
