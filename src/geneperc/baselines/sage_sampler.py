from __future__ import annotations

import os
from collections.abc import Iterator

import numpy as np
from torch.utils.data import DataLoader
from torch.utils.data import Sampler


class ExactGlobalBatchSampler(Sampler[list[tuple[int, int]]]):
    """Distribute an exact global batch as evenly as possible across ranks.

    Every gene-person pair is globally shuffled each epoch, matching the
    upstream ``DataLoader(..., shuffle=True)`` sampling semantics.  Each full
    global batch is then split across ranks without overlap or duplication.
    """

    def __init__(
        self,
        n_regions: int,
        n_samples: int,
        global_batch_size: int = 6,
        world_size: int = 4,
        seed: int = 42,
    ) -> None:
        if global_batch_size < world_size:
            raise ValueError("Global batch size must be at least the world size")
        self.n_regions = int(n_regions)
        self.n_samples = int(n_samples)
        self.global_batch_size = int(global_batch_size)
        self.world_size = int(world_size)
        self.seed = int(seed)
        self.epoch = 0
        self._resume_batch_index = 0
        self._consumed_batches = 0

    @property
    def rank(self) -> int:
        return int(os.environ.get("LOCAL_RANK", os.environ.get("RANK", "0"))) % self.world_size

    def set_epoch(self, epoch: int) -> None:
        epoch = int(epoch)
        if epoch != self.epoch:
            self._resume_batch_index = 0
            self._consumed_batches = 0
        self.epoch = epoch

    def mark_consumed(self, consumed_batches: int) -> None:
        self._consumed_batches = max(self._consumed_batches, int(consumed_batches))

    def state_dict(self) -> dict[str, int]:
        return {
            "epoch": self.epoch,
            "consumed_batches": self._consumed_batches,
        }

    def load_state_dict(self, state_dict: dict[str, int]) -> None:
        self.epoch = int(state_dict["epoch"])
        self._consumed_batches = int(state_dict["consumed_batches"])
        self._resume_batch_index = self._consumed_batches

    def _rank_slice(self, indices: list[int]) -> list[tuple[int, int]]:
        total = len(indices)
        quotient, remainder = divmod(total, self.world_size)
        sizes = [quotient + int(rank < remainder) for rank in range(self.world_size)]
        start = sum(sizes[: self.rank])
        local = indices[start : start + sizes[self.rank]]
        if not local:
            raise RuntimeError(f"Rank {self.rank} received an empty local batch from {total} samples")
        return [(index, total) for index in local]

    def __iter__(self) -> Iterator[list[tuple[int, int]]]:
        rng = np.random.default_rng(self.seed + self.epoch)
        total = self.n_regions * self.n_samples
        shuffled_indices = rng.permutation(total)
        full_batches, remainder = divmod(total, self.global_batch_size)
        batch_count = full_batches + int(remainder >= self.world_size)
        if full_batches == 0:
            batch_count = 1
        resume_batch_index = self._resume_batch_index
        self._resume_batch_index = 0

        for batch_index in range(batch_count):
            if batch_index < resume_batch_index:
                continue
            start = batch_index * self.global_batch_size
            if (
                0 < remainder < self.world_size
                and batch_index == batch_count - 1
            ):
                end = total
            else:
                end = min(start + self.global_batch_size, total)
            indices = shuffled_indices[start:end].tolist()
            yield self._rank_slice(indices)

    def __len__(self) -> int:
        total = self.n_regions * self.n_samples
        full, remainder = divmod(total, self.global_batch_size)
        if full == 0:
            return 1
        return full + int(remainder >= self.world_size)


class ResumableDataLoader(DataLoader):
    """Expose batch-sampler progress to Lightning checkpoints."""

    def state_dict(self) -> dict[str, object]:
        batch_sampler = self.batch_sampler
        if not hasattr(batch_sampler, "state_dict"):
            return {}
        return {"batch_sampler": batch_sampler.state_dict()}

    def load_state_dict(self, state_dict: dict[str, object]) -> None:
        sampler_state = state_dict.get("batch_sampler")
        if sampler_state is None:
            return
        batch_sampler = self.batch_sampler
        if not hasattr(batch_sampler, "load_state_dict"):
            raise TypeError("The configured batch sampler is not resumable")
        batch_sampler.load_state_dict(sampler_state)
