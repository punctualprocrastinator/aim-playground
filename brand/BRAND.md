# AIM Playground brand

The rules for `aim studio` and the documentation site. The mark (`huygens/`) stays as drawn; the
rest of the identity is built around it. Values here are the source; the studio's
`src/aim_playground/studio/static/css/tokens.css` and the docs' `docs/stylesheets/aim.css` apply
them, and `tests/studio/test_studio_brand.py` checks that both files match this table and pass
WCAG AA.

## Idea

Two pendulums on one beam (Huygens' sympathy, 1665): agents coupled through a shared medium.
Model A is the filled bob ●, model B the hollow bob ○.

Studio is an *operate* surface: a working research tool first. The brand gives it type, palette,
density and one signature move; it does not give it layout, navigation or controls.

Light (paper) is the default; dark (ink) is composed on its own, never an inversion of light.

## Type

All three faces are under the SIL Open Font License and are self-hosted (latin subsets, from the
`@fontsource` packages; see `THIRD_PARTY_NOTICES.md`). Never load them from a CDN.

| Role | Face | Use |
|---|---|---|
| Display | EB Garamond 500, 500 italic | The lockup and page titles; docs h1 and h2. Italic for captions. Never in controls or tables. |
| UI and body | IBM Plex Sans 400, 500, 600 | Navigation, forms, buttons, tables, body text. Body at 16px or more. |
| Data and code | IBM Plex Mono 400, 500 | YAML, raw tokens, ids, hashes. Numbers in tables may use Plex Sans with `tabular-nums`. |

Fallbacks: `Garamond, "Times New Roman", serif`; `"Helvetica Neue", Arial, sans-serif`;
`Menlo, Consolas, "Liberation Mono", monospace`. Inter, Roboto or a system face are never the
display voice.

## Palette

CSS custom properties with role names; a theme switch remaps roles only.

| Token | Role | Light (paper) | Dark (ink) |
|---|---|---|---|
| `--canvas` | page background | `#F3EDE1` | `#1F1A15` |
| `--surface` | raised surface (one step; never a glow) | `#FBF8F2` | `#2A241E` |
| `--text` | text | `#1F1A15` | `#F3EDE1` |
| `--text-muted` | secondary text | `#6B6157` | `#B5AA9B` |
| `--rule` | rules and borders | `#D8CFC0` | `#3E362E` |
| `--action` | the one accent: primary action, focus ring, selection, links | `#7A5A12` | `#D9B46A` |
| `--on-action` | text on the action colour | `#FBF8F2` | `#1F1A15` |
| `--info` | information; model B in charts | `#3D5A80` | `#9DB4D6` |
| `--state-success` | check passed | `#2F6B3A` | `#6FB07A` |
| `--state-warning` | warning, no verdict | `#8A5A00` | `#E0A84A` |
| `--state-error` | check failed, error | `#A3341F` | `#E8765A` |

States are never shown by colour alone: always an SVG icon and a word.

## Signature move: the coupled pair

Wherever two models or two conditions are compared, A is a filled disc and B a hollow ring, so
the comparison is coded by shape as well as colour: the compare view, chart legends and points,
the transplant 2×2 (donor ●, recipient ○), and the small two-pendulum indicator while a run is
live. That indicator is the only authored motion; it stops under `prefers-reduced-motion`.

## Logo use

- Header: the simplified mark (`huygens/mark-simple.svg`, as in `favicon-48`) at 24–28px, beside
  "AIM Playground" in EB Garamond 500. No tagline in the header.
- Home or an empty state: the integrated lockup, 340px wide or more, once.
- Favicon: `huygens/favicon-*.svg`.
- The hand-drawn detailed mark is never used below 128px. The hand-drawn wobble belongs to the
  mark alone: no sketch illustrations or grain textures elsewhere.

## Refused

Card grids of icon, heading and text; eyebrow or kicker labels above headings; gradient text,
glassmorphism or glow halos; a coloured stripe down one side of a box; emoji or Unicode glyphs
as icons (one SVG set, one stroke width); modals for tasks that do not need them; hero metrics;
grey text on coloured surfaces.

## Docs

mkdocs-material with two schemes (paper `default`, ink `slate`) and a toggle, mapped to the
tokens in `docs/stylesheets/aim.css`; `theme.font: false` with Plex Sans and Plex Mono
self-hosted; h1 and h2 in EB Garamond; the mark inline as the logo (it takes the text colour);
the measure kept at 65–75 characters.

The docs homepage (`docs/overrides/home.html`) is the one place the pendulums move at full size: the
two bobs start out of step and fall into step through the beam (anime.js, self-hosted), with a gentle
rise-in for sections. It is all off under `prefers-reduced-motion` and without JavaScript, and it pauses
when the hero is off screen.

## Checks

- Every text and state colour passes WCAG AA (4.5:1) on the canvas and the surface, in both
  themes; focus rings are at least 3:1. Computed from the token file by
  `tests/studio/test_studio_brand.py`.
- Screenshots of every studio screen in both themes: `docs/assets/studio/`.
