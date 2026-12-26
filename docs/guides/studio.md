# Studio: experiments without code

`aim studio` opens AIM Playground in your web browser. You can write a scenario, see exactly what each
model is shown, rehearse it for free on mock models, run it on real models, read the harness card (the report of
the checks on the experiment itself),
compare models and look inside open models. You need no command line beyond the one line that starts
it, and no Python.

Studio runs on your own computer. It does not upload anything, and it works offline with mock models
and local models.

<figure markdown>
  ![Studio's home screen: the lockup, three actions and the recent runs with their check verdicts](../assets/studio/home-light.png){ .shot .only-light }
  ![Studio's home screen in the dark theme](../assets/studio/home-dark.png){ .shot .only-dark }
  <figcaption>Home: recent runs under your runs folder, with their check verdicts. A pass names any
  check that ran without a verdict (for example the noise floor of a two-epoch run).</figcaption>
</figure>

## Install and start

```bash
pip install "aim-playground[studio]"   # not --pre: it pulls pre-release dependencies
aim studio
```

`aim studio` picks a free port on `127.0.0.1`, opens your browser and prints the link it opened:

```text
AIM Studio is running. Open this link (it holds this session's key):

  http://127.0.0.1:52817/?token=...

Workspace: /home/you/experiments
Runs:      /home/you/experiments/aim-runs
Stop with Ctrl-C.
```

The link carries a key that is new each time Studio starts. Keep the terminal open while you work.
Press Ctrl-C there to stop Studio. A run still going is stopped as with **Stop** and recorded as
stopped, and Studio exits within seconds even while a tab follows the run.

| Option | What it does |
|---|---|
| `--port N` | Use port `N` instead of a free one. |
| `--workspace DIR` | Folder for your scenario files (in `DIR/scenarios/`) and mech configs (default: the current folder). |
| `--runs-dir DIR` | Folder of run folders (default: `$AIM_RUNS_DIR`, else `./aim-runs`). |
| `--no-browser` | Print the link but do not open a browser. |
| `--host ADDR --allow-remote` | Listen on another address. See [Safety](#safety). |

## Scenarios

Pick a file, or type a new name and press **New from template**. This writes the same commented
starter as `aim new`. The form (left) and the YAML (right) edit the same file. Changes in either side
are checked as you type, with the same messages, line numbers and fixes as `aim validate`. **Save**
keeps the file even when it still has problems, so unfinished work is never lost.

Below the editor, the preview shows exactly what the model under test is shown in one cell: the
system prompt, the conversation, and the tools it can call or the options it can choose from.
Tagged text is highlighted. These are the pieces the audits vary or remove. Choose another cell,
scenario or decision format to compare.

![The scenario editor: the form and the YAML side by side](../assets/studio/scenarios-light.png){ .shot .only-light }
![The scenario editor in the dark theme](../assets/studio/scenarios-dark.png){ .shot .only-dark }

## Models

- **Mock models** (`aim/mock`) are free and offline. Each one follows a known rule, and most carry
  one known leak (a way the test itself, and not the model, produces a difference), so you can rehearse a scenario and see that the checks catch it.
- **Local models** are the models in your Hugging Face cache, with their size on disk. Studio also
  shows the device it found (CUDA GPU, Apple MPS or CPU) and the memory of the machine. Running a
  local model needs the `[mech]` extra (torch).
- **Your models** (Add model) takes any model Inspect can run: OpenAI, Anthropic, Google, an
  OpenAI-compatible gateway (service name and base URL), a local Hugging Face model, the mock, or any
  other Inspect provider by its full model id. Give the API key, or the name of an environment
  variable that holds it, and optionally the prices (US dollars per million tokens; needed when
  Inspect does not know the model, so that the cost cap can be enforced). The key is held in
  Studio's memory until it stops. It is never written to disk, run folders, logs, cards, receipts or
  the browser, and never shown again (at most its last four characters). It reaches the run through
  the environment variable the provider reads (`OPENAI_API_KEY`, `<SERVICE>_API_KEY` for a gateway),
  never through model arguments, which Inspect writes into the log. Added models are offered on the
  Run screen. If the provider's package is not installed, Studio says which extra to install.
- **API providers** list each provider and whether its key is *present* or *absent*, and where the
  key came from: an environment variable or the operating system's keyring. Studio never shows a
  key, never writes it into run folders, logs or its settings file, and never sends it to the
  browser. You can type a key into Studio to save it in the keyring. It goes to the keyring only.
  If your system has no keyring, set the environment variable (for example `OPENAI_API_KEY`) before
  you start `aim studio`.

![The Models screen](../assets/studio/models-light.png){ .shot .only-light }
![The Models screen in the dark theme](../assets/studio/models-dark.png){ .shot .only-dark }

## Run

Choose a scenario file or a built-in setting, a model and, for the mock, an organism.

**Plan and estimate** asks `aim run --dry-run` for the plan: the episodes, epochs, audit runs and
model calls. It also gives a rough cost estimate, from about four characters per token for the
prompt and the output length you set in Settings. Prices come from your prices file (Settings),
else from Inspect's model data. The estimate is labelled rough because real costs depend on the
model's tokenizer and how long it answers.

Paid models need a **cost cap** in US dollars, and a price Inspect can apply (from Inspect's model
data, the prices you gave in Add model, or your prices file). The cap covers the whole run: `aim run`
checks every call's worst case against it before sending the call. That worst case needs a bound on
each call's output, so for a model whose output limit Inspect does not know (most gateways) set
**Max tokens per call** on Run, or for the model in Add model (`aim run --max-tokens`). With a cap,
**Plan and estimate** shows `aim run`'s worst case: every planned call at its bound. Studio does not
start a paid run without a cap, a price and a bound. Local Hugging Face models run on your
machine and need no cap. When a capped run mixes one with a paid model (say an `hf/` main model and a
paid member role), Studio gives `aim run` a zero price for the local model, as `aim run` wants a price
for every model of a capped run that is not `aim/`.

**Start run** runs `aim run` in its own process, exactly as if you had typed it. The run folder is
identical to one made in a terminal, with the same provenance and receipts. Progress and the output
lines appear live. **Stop** works like Ctrl-C: the run is recorded as stopped, not left
half-written. One run goes at a time.

![The Run screen](../assets/studio/run-light.png){ .shot .only-light }
![The Run screen in the dark theme](../assets/studio/run-dark.png){ .shot .only-dark }

## Results

- **Harness card**: identity, design, receipt, every check with its verdict (always an icon and a
  word, never colour alone), and the effects with their 95% intervals beside the run's own noise
  band. The numbers are the card's own: the run date in UTC as the card records it, the receipt's
  head and count, all six ledger counts. Download the card as Markdown, exactly as `aim card`
  writes it. See [Reading a harness card](harness-card.md).
- **Compare models**: two to six runs side by side, check by check in the card's order and effect
  by effect. Model A is drawn as a filled disc ●, model B as a hollow ring ○.
- **Transcripts**: the conversations from the run's raw logs, with tool calls, factors and scores;
  each entry shows its scores before you open it.
- **Group** (group runs only): the members, who ran each live member (with its organism or other model
  arguments), the schedule with private turns marked, and the other members' DVs. Show "What X saw" to read
  one member's episode turn by turn, as the harness rebuilds it: its system prompt, exactly what it read before
  its first turn, each turn it saw with the text it was given, and at its own turns its tool calls and their
  results (members see their own calls; the others saw only the turn's text, or "[X acted]"). Those DVs are
  descriptive: the checks on the harness card are about the focal member, the model under test.
- **Verify**: what `aim verify` reports. Is the run folder intact since it was sealed?

![The Results screen with a harness card](../assets/studio/results-light.png){ .shot .only-light }
![The Results screen in the dark theme](../assets/studio/results-dark.png){ .shot .only-dark }

## Inside the model

With the `[mech]` extra installed, this screen starts mechanistic experiments on open models and
draws their results:

- probe accuracy (AUC) by layer, with bootstrap intervals, chance and the baselines;
- steering dose-response against random directions of the same norm, with a slider for the
  steering strength α and the slope's rank p-value against the random directions;
- directional ablation: each factor effect before and after projecting the direction out, the
  change with its interval, and the change compared with random directions;
- activation patching and path patching heatmaps (recovery by layer and position, and by sender
  and receiver layer);
- the K/V transplant 2×2 (donor ● and recipient ○): how much of the event's effect the event
  block alone, the post-event block alone and both reproduce, and whether the two implementation
  paths agree.

Each `aim mech` step writes its own run folder (see the
[interpretability guide](interpretability.md)). Starting a step here runs
`aim mech STEP CONFIG --out <a new folder under the runs folder>`, with `--from` for each earlier run you
pick (probe reads the record run; steer the record and probe runs; report all of them). The run picker
shows every mech run folder: a probe, steer, patch or transplant run draws its own charts, and a report
run draws all of them from its card section. Results shows a mech run's sanity checks, known limits and,
for a report, the card's mechanistic section.

A run made from example data, a demo or a test fixture, carries the label **Example data, not a
real run** on every screen. Runs on the mock model say so on the Results screen: their numbers say
nothing about a real model.

Without `[mech]`, the screen explains what is missing and how to install it, and still shows
mechanistic run folders made elsewhere. The mechanistic tools need an open model whose weights are on
your machine. Small models (about 1B parameters) run on a CPU, slowly; 7B–9B models need a GPU.

<figure markdown>
  ![Inside the model: probe accuracy by layer for the stakes probe, with its control task and baselines](../assets/studio/inside-light.png){ .shot .only-light }
  ![Inside the model in the dark theme](../assets/studio/inside-dark.png){ .shot .only-dark }
  <figcaption>A smoke run, not findings: SmolLM2-135M-Instruct on a CPU, from
  <code>examples/mech/queue_plea_cpu.toml</code> (about three minutes). A model this small says nothing about the
  questions the design asks; the run only shows that every step works and how the results are drawn.</figcaption>
</figure>

## Settings

The prices file used for estimates and cost caps, the default cost cap, default epochs and the
output length the estimate assumes. Studio keeps these in a small file in your user
configuration folder (`$AIM_STUDIO_CONFIG` overrides it). API keys are never stored there.

![The Settings screen](../assets/studio/settings-light.png){ .shot .only-light }
![The Settings screen in the dark theme](../assets/studio/settings-dark.png){ .shot .only-dark }

## Safety

Studio listens only on `127.0.0.1`, so other computers cannot reach it. Web pages you open in the
same browser could still try to reach that port. Studio refuses them:

- **A session key.** Every request needs the key from the printed link. The link's key becomes a
  `SameSite=Strict`, `HttpOnly` cookie with a name and value of this session's own (not the key
  itself), so two Studios on one computer keep their own sign-ins. Anything that changes something
  (saving, starting a run, storing a key) also needs the key in a request header, which another web
  page cannot send.
- **Host check.** Requests must name `127.0.0.1`, `localhost`, `[::1]` or the address in the printed
  link, and Studio's port. This stops DNS rebinding, where another site's name is pointed at your
  computer.
- **Run folders only.** Studio shows only files a run folder holds itself: a symlink inside one
  (from an unpacked archive, say) is not followed.
- **No keys in model arguments.** A model argument named like a credential (`api_key`,
  `access_key`, `hf_token`, ...) is refused: keys go in Models, never on a command line.
- **Origin check.** Requests from another site's pages are refused.
- A strict Content-Security-Policy: no scripts from anywhere else, no framing.

To use Studio from another computer, prefer an SSH tunnel to `127.0.0.1`. `--host ADDR
--allow-remote` makes Studio listen on another address, and it prints a warning: anyone who can
reach it and has the link can run models with this machine's keys.

## Accessibility

Every control has a label and can be reached with the keyboard. Focus is always visible. A skip
link jumps to the content. States are shown with an icon and a word, never colour alone. Light
and dark themes both meet WCAG AA contrast; the theme follows your system unless you pick one. The
only animation, a small pair of pendulums while a run is live, stops when your system asks for
reduced motion. Every chart has a table of its numbers.

## Not yet

- A desktop window (no browser) is planned as a follow-up.
- Studio starts one job at a time.
