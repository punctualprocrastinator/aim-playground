# AIM Playground brand

The rules for `aim studio` and the documentation site. The mark (`huygens/`) stays as drawn; the
rest of the identity is built around it. Values here are the source; the studio's
`src/aim_playground/studio/static/css/tokens.css` and the docs' `docs/stylesheets/aim.css` apply
them, and `tests/studio/test_studio_brand.py` checks that each file matches its table and passes
WCAG AA.

Since 23 December 2026 the studio and the documentation site share one type and palette, the
"facing pages" edition: near-white leaves, black ink, one bookcloth green (the next two sections).

## Idea

Two pendulums on one beam (Huygens' sympathy, 1665): agents coupled through a shared medium.
Model A is the filled bob ●, model B the hollow bob ○.

Studio is an *operate* surface: a working research tool first. The brand gives it type, palette,
density and one signature move; it does not give it layout, navigation or controls.

Light (the leaf) is the default; dark (green-black) is composed on its own, never an inversion of light.

## Type

Both faces are under the SIL Open Font License and are self-hosted (latin subsets, from the
`@fontsource` packages; see `THIRD_PARTY_NOTICES.md`). Never load them from a CDN.

| Role | Face | Use |
|---|---|---|
| Text | Gentium Book Plus 400, 400 italic, 700 | Everything that is read: headings, body, navigation, forms, buttons, tables. Headings by size and weight, not by a second face; italic for captions, column heads and hints. Its figures are tabular, so numbers in tables line up without a second face. |
| Data and code | IBM Plex Mono 400, 500 | YAML, raw tokens, ids, hashes, commands, logs. |

Fallbacks: `Gentium, "Charis SIL", Georgia, serif`; `Menlo, Consolas, "Liberation Mono", monospace`.
Inter, Roboto or a system face are never the voice. The subset has no small caps or old-style
figures, so neither is used (no synthesised small caps).

## Palette

CSS custom properties with role names; a theme switch remaps roles only. The studio
(`tokens.css`) and the docs (`aim.css`) set the same values.

| Token | Role | Light (the leaf) | Dark (green-black) |
|---|---|---|---|
| `--canvas` | page background | `#F7F8F5` | `#111513` |
| `--surface` | raised surface (one step; never a glow) | `#FFFFFF` | `#181E1B` |
| `--text` | text | `#17191A` | `#E7ECE8` |
| `--text-muted` | secondary text | `#575E5A` | `#A3ADA7` |
| `--rule` | rules and borders | `#D3D8D1` | `#2D3631` |
| `--action` | bookcloth green, the one accent: primary action, focus ring, selection, links | `#1E5A44` | `#8FC9AA` |
| `--on-action` | text on the action colour | `#FFFFFF` | `#111513` |
| `--info` | information; model B in charts | `#2F5383` | `#9DB4D6` |
| `--state-success` | check passed | `#2F6B3A` | `#6FB07A` |
| `--state-warning` | warning, no verdict | `#80540A` | `#E0A84A` |
| `--state-error` | check failed, error | `#A3341F` | `#E8765A` |

States are never shown by colour alone: always an SVG icon and a word.

The studio is set like the docs: thin rules instead of shadows or rounded cards, square corners,
column heads in italic, the open tab and the current screen underlined in green.

## Signature move: the coupled pair

Wherever two models or two conditions are compared, A is a filled disc and B a hollow ring, so
the comparison is coded by shape as well as colour: the compare view, chart legends and points,
the transplant 2×2 (donor ●, recipient ○), and the small two-pendulum indicator while a run is
live. That indicator is the only authored motion; it stops under `prefers-reduced-motion`.

## Logo use

- Header: the simplified mark (`huygens/mark-simple.svg`, as in `favicon-48`) at 24–28px, beside
  "AIM Playground" in Gentium Book Plus 700. No tagline in the header.
- Home or an empty state: the integrated lockup, 340px wide or more, once.
- Favicon: `huygens/favicon-*.svg`.
- The hand-drawn detailed mark is never used below 128px. The hand-drawn wobble belongs to the
  mark alone: no sketch illustrations or grain textures elsewhere.

## Refused

Card grids of icon, heading and text; eyebrow or kicker labels above headings; gradient text,
glassmorphism or glow halos; a coloured stripe down one side of a box; emoji or Unicode glyphs
as icons (one SVG set, one stroke width); modals for tasks that do not need them; hero metrics;
grey text on coloured surfaces.

## The docs site

The site is set like a parallel-text edition, the kind of book that prints a text on the left page and
its translation on the right. The homepage (`docs/overrides/home.html`) is built around that spread: a research
question at the top, a three-step picture (question, test, report) under it, then the spread: what the test
needs on the left leaf, the scenario file that tests it on the right, keyed 1 to 4 with green
marginal numerals, as an edition keys its notes. Hovering, focusing or following a key lights the matching
passage on both leaves (CSS only; the page uses no JavaScript and has no animation). The filled and hollow
coupled pair stays a studio device for comparing two models.

The header wordmark is the site's one authored motion. At rest it reads "AIM Playground"; once per visit,
when the first page has loaded its face, "AIM" opens to "AI Morality Playground" and closes again (about
1.2 s: the new letters grow out of the I and the M, come in green and settle to ink, and the mark swings
once), and it opens on hover or keyboard focus. Under `prefers-reduced-motion` it stays still. Screen readers
hear "AI Morality Playground" once. Frames: `docs/assets/brand/motion/`.

Type and palette: as above (the same faces and values as the studio), in `docs/stylesheets/`.

mkdocs-material with two schemes (`default`, `slate`) and a toggle; `theme.font: false`; the mark inline
as the logo (it takes the text colour); the measure kept at 65 to 75 characters. No buttons, cards or
capitalised labels on the homepage: links in the text, a running head with the
status. The release and its date are stated once, at the foot of the page. The one button on the site is
"Open the demo in Colab" on the Start here page.

## Checks

- Every text and state colour passes WCAG AA (4.5:1) on the canvas and the surface, in both
  themes, for the studio and the docs; focus rings are at least 3:1. Computed from the token files by
  `tests/studio/test_studio_brand.py`.
- Screenshots of every studio screen in both themes: `docs/assets/studio/`.
