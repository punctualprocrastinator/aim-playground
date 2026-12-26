# Compatibility

## Supported versions

| Thing | Supported |
|---|---|
| Python | 3.11, 3.12, 3.13 on Linux, macOS and Windows |
| inspect-ai | `>=0.3.297,<0.4`, tested at the oldest supported, the locked and the newest release |

The tested versions, the measured test coverage and any known exceptions are listed in `COMPAT.md` in the
repository. `aim doctor` prints the versions you have and whether each is in the supported range.

## What "stable" means here

Every public name carries one of three labels in the design specification (SPEC §3 and §4):

| Label | Meaning |
|---|---|
| **S** stable | Frozen from `0.1.1`, the first stable release. Semantic versioning applies |
| **P** provisional | May change in a minor release, with a deprecation warning one minor release earlier where possible |
| **I** internal | No promise. The name starts with `_`, or lives in `_vendor/` or `contrib/` |

From `0.1.1` the stable surface is: the top-level names in `aim_playground.__all__`, the scenario file format
version 1, the harness card version 1, the episode spec version 0.2, the `aim` commands, flags and exit codes, the
Inspect-facing task, provider and argument names, sample ids and the column names of the tidy export.

## Deprecation policy

AIM Playground follows [Semantic Versioning](https://semver.org/).

- **Before `1.0`.** A provisional name may change in a minor release, recorded in the changelog. A stable name
  breaks only after one minor release in which it warned with `AimDeprecationWarning`, naming the version that
  removes it. Patch releases never break anything.
- **From `1.0`.** Breaking changes happen only in a major release, and a deprecated name keeps working for at
  least two minor releases or six months, whichever is longer.

## Formats with their own version

Four contracts are versioned separately from the package, so a file written by one release can be read by
another:

| Contract | Version field | At `0.1.1` | Old versions |
|---|---|---|---|
| Episode spec | `spec_version` | `"0.2"` | `spec.migrate()` upgrades old specs |
| Scenario file | `aim_scenario` | `1` | Every version ever shipped keeps loading |
| Harness card | `card_version` | `"1"` | Old cards validate with `HarnessCard.model_validate` |
| Python and CLI surface | package version | `0.1.1` | The deprecation policy above |

## Stimuli are versioned too

A change to any text a model sees changes results even when no code changes. So every setting has its own
`version`, which is on every card, and a change to the bytes sent to a model always bumps it and is called out in
the [changelog](../changelog.md). Results from two stimulus versions are not comparable without saying so.
