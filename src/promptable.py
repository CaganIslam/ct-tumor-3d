"""Promptable segmentation models behind one interface.

The rest of the system only calls `set_volume`, `set_initial_mask` and `segment`,
so a model can be added or removed without other changes (NFR-6). `segment` gets
the full list of prompts of the case so far and returns the mask after the last
one. `set_initial_mask` starts the case from a mask (the regions the clinician
kept from the region finder), which the prompts then correct. Arrays use
the voxel order of the NIfTI file (i, j, k); an adapter converts to whatever
order its model expects.
"""
from __future__ import annotations

import os
import time

# Some 3D operations are missing on Apple MPS; PyTorch then runs them on the CPU.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np  # noqa: E402

from prompts import Prompt  # noqa: E402


class PromptableModel:
    name = "base"

    def set_volume(self, volume: np.ndarray) -> float:
        """Load a CT volume in Hounsfield units; returns the seconds it took."""
        raise NotImplementedError

    def set_initial_mask(self, mask: np.ndarray | None):
        """Start from this mask instead of an empty one; call after set_volume."""
        raise NotImplementedError

    def segment(self, prompts: list[Prompt]) -> tuple[np.ndarray, float]:
        """Binary mask after all prompts, and the seconds the new prompts took."""
        raise NotImplementedError


def pick_device(name: str = "auto"):
    import torch

    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda:0")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class NNInteractiveModel(PromptableModel):
    """nnInteractive v1.0 (Isensee et al., 2025). Code Apache-2.0, weights CC BY-NC-SA 4.0."""

    name = "nnInteractive_v1.0"

    def __init__(self, device: str = "auto"):
        import torch
        from nnInteractive.inference.inference_session import nnInteractiveInferenceSession
        from nnInteractive.model_management import ensure_model_available

        self._torch = torch
        self.session = nnInteractiveInferenceSession(
            device=pick_device(device), use_torch_compile=False, verbose=False,
            torch_n_threads=os.cpu_count(), do_autozoom=True,
            # compressed interaction storage and no undo copies keep memory low on a laptop
            interactions_storage="blosc2", enable_undo=False,
        )
        self.session.initialize_from_trained_model_folder(str(ensure_model_available(self.name)))
        self.applied: list[Prompt] = []
        self.target = None
        self.initial = None

    def set_volume(self, volume: np.ndarray) -> float:
        t = time.perf_counter()
        # the model was trained on arrays in SimpleITK order (k, j, i), raw Hounsfield units
        kji = np.ascontiguousarray(volume.transpose(2, 1, 0)).astype(np.float32)
        self.session.set_image(kji[None])
        self.target = self._torch.zeros(kji.shape, dtype=self._torch.uint8)
        self.session.set_target_buffer(self.target)
        self.applied = []
        self.initial = None
        return time.perf_counter() - t

    def set_initial_mask(self, mask: np.ndarray | None):
        self.initial = None if mask is None else np.ascontiguousarray(mask.transpose(2, 1, 0)).astype(np.uint8)
        self._start_over()

    def _start_over(self):
        self.session.reset_interactions()
        if self.initial is not None:  # this call also clears the interactions
            self.session.add_initial_seg_interaction(self.initial, run_prediction=False)
        self.applied = []

    def segment(self, prompts: list[Prompt]) -> tuple[np.ndarray, float]:
        t = time.perf_counter()
        if prompts[:len(self.applied)] != self.applied:  # not a continuation: start over
            self._start_over()
        for p in prompts[len(self.applied):]:
            if p.kind != "point":
                raise ValueError(f"prompt kind not supported yet: {p.kind}")
            self.session.add_point_interaction(tuple(int(v) for v in reversed(p.ijk)),
                                               include_interaction=p.positive)
            self.applied.append(p)
        mask = self.target.cpu().numpy().astype(bool).transpose(2, 1, 0)
        return mask, time.perf_counter() - t


MODELS = {"nninteractive": NNInteractiveModel}


def load_model(name: str, device: str = "auto") -> PromptableModel:
    return MODELS[name](device=device)
