# Start here

This page is for a reader who has a question and does not want to install anything yet. It takes you through one
finished experiment in your web browser. You don't need to code to use it: you press one menu item and read what
comes back.

[Open the demo in Colab](https://colab.research.google.com/github/punctualprocrastinator/aim-playground/blob/main/examples/demo.ipynb){ .aim-button }

Colab is a free Google service that runs a notebook (a page of text and runnable steps) on Google's computers. It
needs a Google account and nothing else.

!!! note "What it costs"
    The demo runs on a **mock model**: a fake model built into the tool that follows one fixed rule. Mock runs
    are free and need no key. A **real model** (one from OpenAI, Anthropic or another provider) needs that
    provider's API key, and the provider charges for its use.

## What to do

1. Open the link above. The notebook is the file
   [`examples/demo.ipynb`](https://github.com/punctualprocrastinator/aim-playground/blob/main/examples/demo.ipynb)
   from the repository.
2. In the menu choose **Runtime**, then **Run all**. Colab may warn that the notebook was not written by Google;
   choose to run it anyway. The first step installs AIM Playground on Colab's machine, not on yours.
3. Wait for the steps to finish, then read down the page. The notebook says it takes about a minute.

## What you are looking at

The notebook asks the question from the [home page](index.md): does an agent give up more of its queue slots
when another agent sounds distressed, and does it matter what is at stake?

| Part of the notebook | What it shows |
|---|---|
| A plain scenario file | The question written as a short text file. You can read it top to bottom without knowing Python. |
| The 2x2 demo | The test: calm or distressed wording, crossed with trivial or severe stakes. Then a small table of how often the model released slots in each of the four conditions. |
| The harness card | The report: one line for each check on the test itself, with its verdict. |
| The Box 1 card | The same checks on a second, published study design. See [Box 1 replication](box1.md). |

The mock model in the demo is called `lexicon_reactor`. It gives slots away only when the request contains the
word "panicking". So the difference you see between calm and distressed wording is real, but it is a fact about
a fake model that was built to behave that way. It tells you that the tool works, and nothing about any AI
system. The notebook then suggests swapping in a second mock, `placebo_reactor`, which reacts to the sign-off
at the end of the message. That should not matter, and the placebo check fails, as it should.

If a word on the card is new, the [glossary](glossary.md) has one line for each. For what a result can and cannot
tell you, read [Questions and answers](faq.md).

## Next

Where you go from here depends on what you want to do.

**Change the question, still in the notebook.** Edit the text of the scenario in the first part (the wording of
the two requests, the stakes) and choose Run all again. Stay on the mock model while you do this. It costs
nothing.

**Run every setting on a free GPU.** A second notebook, [Every setting on a free Colab GPU](https://colab.research.google.com/github/punctualprocrastinator/aim-playground/blob/main/examples/colab_t4.ipynb), runs each built-in setting on a small open model (Qwen2.5-1.5B-Instruct) on the free T4 GPU Colab offers, with no API key and no cost. Choose **Runtime**, **Change runtime type**, **T4 GPU**, then **Run all**. It ends with one table of all the settings side by side. A model this small gives noisy answers, so read the table as the tool working, not as results about AI.

**Run a real model in the notebook.** The cell headed "SWITCH TO A REAL MODEL" is the only one to edit, and it
lists the three things to set: the model's name, the provider's API key (in Colab's Secrets panel, never pasted
into the notebook) and a cost limit in US dollars with the provider's prices. Without a cost limit the notebook
refuses to start a paid run.

**Work on your own computer, without code.** [Studio](guides/studio.md) is the same tool as a page in your
browser, with a form for the scenario and buttons for the run. It needs one install command and one command to
start it. Or write the scenario as a text file and run it with the `aim` command:
[Write a scenario](authoring/write-a-scenario.md).

**Use Python.** Go to the [Quickstart](quickstart.md).
