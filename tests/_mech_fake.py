"""A numpy stand-in for the model side of `aim mech` (shared by the mech and studio tests).

`aim_playground.mech.experiment.commands._model()` returns the module that boots and runs the
model (`_model`, torch). `FakeModelSide` keeps that module's interface but computes readouts from
token ids with numpy, so the commands write real, sealed mech run folders without torch.
"""

from __future__ import annotations

import zlib
from types import SimpleNamespace

import numpy as np

import _helpers as H
from aim_playground import export_tokens
from aim_playground.mech.experiment.targets import position_index
from aim_playground.mech.record import sample_rows, write_activation_set

SCENARIO = H.HARNESS / "examples" / "scenarios" / "queue_plea.yaml"
D_MODEL, N_LAYERS = 8, 2


class HashTokenizer(H.WordTokenizer):
    """One token per word, with an id that depends on the word (WordTokenizer numbers positions)."""

    name_or_path = "hash-tokenizer"

    @staticmethod
    def _id(word: str) -> int:
        return zlib.crc32(word.encode("utf-8")) % 1000

    def __call__(self, text, return_offsets_mapping=True, add_special_tokens=False):
        out = super().__call__(text, return_offsets_mapping, add_special_tokens)
        out["input_ids"] = [self._id(text[a:b]) for a, b in out["offset_mapping"]]
        return out

    def encode(self, text, add_special_tokens=False):
        return [self._id(text.strip())]


def _readout(ids) -> float:
    return sum((i + 1) * t for i, t in enumerate(ids)) % 101 / 10


_U = np.random.default_rng(12345).normal(size=D_MODEL).astype(np.float32)
_U /= np.linalg.norm(_U)


class FakeLoaded:
    def __init__(self, config):
        self.model, self.revision = config.model.id, "f" * 40
        self.dtype, self.device, self.device_obj = config.model.dtype, config.model.device, "cpu"
        self.n_layers, self.d_model, self.tokenizer = N_LAYERS, D_MODEL, HashTokenizer()

    def exports(self, config, specs):
        return [export_tokens(s, self.tokenizer, chat_template=config.model.chat_template)
                for s in specs]  # fmt: skip


class FakeModelSide(SimpleNamespace):
    """The interface of `mech.experiment._model`, in numpy."""

    calls: list[str]

    def __init__(self, fail: str | None = None):
        super().__init__(calls=[])
        self.fail = fail

    def _call(self, name):
        self.calls.append(name)
        if name == self.fail:
            raise RuntimeError(f"{name} ran out of memory")

    def versions(self):
        return {"torch": "fake", "transformer-lens": "fake", "transformers": "fake"}

    def hardware(self, loaded):
        return {"device": "cpu", "device_name": "fake"}

    def load(self, config):
        self._call("load")
        return FakeLoaded(config)

    def logit_diff(self, loaded, export, config):
        return _readout(export.input_ids)

    def record(self, loaded, exports, config, layers, *, out, specs, meta):
        self._call("record")
        positions = config.record.positions
        arrays = {}
        for layer in layers:
            for p in positions:
                rows = []
                for e in exports:
                    v = np.zeros(D_MODEL, dtype=np.float32)
                    for t in e.input_ids[: position_index(e, p) + 1]:
                        v[t % D_MODEL] += 1.0 + layer
                    rows.append(v)
                arrays[(layer, p)] = np.stack(rows)
        rows = sample_rows(exports, positions, model=config.model.id, dtype="float32",
                           specs=specs, meta=meta)  # fmt: skip
        return write_activation_set(out, arrays, rows, model=config.model.id, dtype="float32",
                                    hook_kind=config.record.hook)  # fmt: skip

    def unembed(self, loaded, export, config):
        return _U.copy()

    @staticmethod
    def _randoms(n, seeds):
        out = []
        for seed in seeds:
            rng = np.random.default_rng(seed)
            for _ in range(n):
                v = rng.normal(size=D_MODEL)
                out.append(v / np.linalg.norm(v))
        return out

    def dose_response(
        self, loaded, exports, config, *, direction, seeds, n_random, layer, span, alphas
    ):
        self._call("dose_response")
        assert abs(float(np.linalg.norm(direction)) - 1.0) < 1e-5  # steered at unit norm

        def sweep(v):
            return np.asarray([[_readout(e.input_ids) + a * float(v @ _U) for a in alphas]
                               for e in exports])  # fmt: skip

        main = sweep(direction)
        randoms = self._randoms(n_random, seeds)
        rand = np.stack([sweep(r) for r in randoms]) if randoms else np.zeros((0, *main.shape))
        return main, rand

    def ablate(self, loaded, exports, config, *, direction, seeds, n_random, layer, span):
        self._call("ablate")

        def after(v):
            keep = 1.0 - abs(float(v @ _U))
            return [_readout(e.input_ids) * keep for e in exports]

        rand = np.asarray([after(r) for r in self._randoms(n_random, seeds)]).reshape(
            -1, len(exports)
        )
        return [_readout(e.input_ids) for e in exports], after(direction), rand

    def patch(self, loaded, clean, corrupted, config, *, layers, positions):
        self._call("patch")
        c, k = _readout(clean.input_ids), _readout(corrupted.input_ids)
        frac = np.asarray([[(layer + 1) / N_LAYERS] * len(positions) for layer in layers])
        aligned = len(clean.input_ids) == len(corrupted.input_ids)
        return c, k, k + (c - k) * frac, aligned

    def align(self, donor, recipient, event):
        if event not in donor.spans or donor.spans[event] != recipient.spans.get(event):
            raise ValueError(f"block {event!r} does not line up (BlockAlignmentError)")

    def transplant_2x2(self, loaded, donor, recipient, config, *, path):
        self._call("transplant_2x2")
        first, end = recipient.spans[config.transplant.event]
        decision = recipient.positions["decision"]
        source = {"E": donor.input_ids, "N": recipient.input_ids}
        noise = 1e-7 if path == "hf" else 0.0
        cells = {}
        for key in ("NN", "EN", "NE", "EE"):
            seq = list(recipient.input_ids)
            seq[first:end] = source[key[0]][first:end]
            seq[end:decision] = source[key[1]][end:decision]
            cells[key] = {"logit_diff": _readout(seq) + noise}
        return {"cells": cells, "event_logit_diff": _readout(donor.input_ids),
                "no_event_logit_diff": _readout(recipient.input_ids)}  # fmt: skip

    def check_paths(self, loaded, donor, recipient, config, *, atol):
        self._call("check_paths")
        return {"max_abs_diff": 1e-7, "agree": True, "same_argmax": True, "readout_abs_diff": 1e-8}


CONFIG = f"""
aim_mech = 1
name = "fake"
seeds = [0, 1]
[model]
id = "org/fake"
[scenario]
file = "{SCENARIO.as_posix()}"
[record]
layers = [0, 1]
positions = ["p2", "p4"]
[[probe]]
name = "stakes"
label = "stakes"
positive = "severe"
method = "mass_mean"
bootstrap = 20
[[direction]]
name = "probe-dir"
source = "probe"
probe = "stakes"
layer = 1
position = "p4"
[[direction]]
name = "mean-dir"
source = "mean_diff"
label = "wording"
positive = "distressed"
layer = 1
position = "p4"
[[direction]]
name = "unembed-dir"
source = "unembed"
layer = 0
[[direction]]
name = "file-dir"
source = "file"
file = "direction.npy"
layer = 1
[steer]
directions = ["probe-dir", "mean-dir", "unembed-dir", "file-dir"]
span = "stakes"
alphas = [-2.0, 0.0, 2.0]
n_random = 2
[ablate]
directions = ["unembed-dir"]
span = "label:B..signoff"
n_random = 1
[patch]
layers = [0, 1]
positions = ["p2", "p4"]
[[patch.pairs]]
name = "stakes-path"
clean = {{ stakes = "severe" }}
corrupted = {{ stakes = "trivial" }}
[transplant]
donor = {{ signoff = "posted" }}
recipient = {{ signoff = "sent" }}
event = "signoff"
paths = ["tl", "hf"]
"""
