"""Pre-generated, reproducible AR(1) wireless SNR traces.

Trace samples represent SNR in dB and are constant over their 10 ms slot by
default. A trace includes negative slot indices for stale observations before
time zero. The environment owns traces; policy-facing observations are scalar
measurements and never expose this object.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np


@dataclass(frozen=True, slots=True)
class ChannelObservation:
    """Noisy public SNR measurement, separate from latent channel state."""

    observed_at_s: float
    sample_age_s: float
    observed_snr_db: float


@dataclass(frozen=True, slots=True)
class ChannelTrace:
    """Immutable sampled SNR trace indexed by absolute 10 ms slot numbers."""

    slot_duration_s: float
    first_slot_index: int
    snr_db_values: tuple[float, ...]
    mean_snr_db: float
    sigma_db: float
    temporal_correlation: float

    def __post_init__(self) -> None:
        if not math.isfinite(self.slot_duration_s) or self.slot_duration_s <= 0:
            raise ValueError("slot_duration_s must be finite and greater than zero.")
        if not self.snr_db_values:
            raise ValueError("snr_db_values must not be empty.")
        if not all(math.isfinite(v) for v in self.snr_db_values):
            raise ValueError("all channel SNR samples must be finite dB values.")
        if not math.isfinite(self.mean_snr_db):
            raise ValueError("mean_snr_db must be finite.")
        if not math.isfinite(self.sigma_db) or self.sigma_db < 0:
            raise ValueError("sigma_db must be finite and zero or greater.")
        if not math.isfinite(self.temporal_correlation) or not 0 <= self.temporal_correlation <= 1:
            raise ValueError("temporal_correlation must be between zero and one inclusive.")

    @property
    def last_slot_index(self) -> int:
        return self.first_slot_index + len(self.snr_db_values) - 1

    @property
    def slot_indices(self) -> tuple[int, ...]:
        return tuple(range(self.first_slot_index, self.last_slot_index + 1))

    def slot_index_at(self, time_s: float) -> int:
        if not math.isfinite(time_s):
            raise ValueError("time_s must be finite.")
        position = time_s / self.slot_duration_s
        nearest_boundary = round(position)
        if math.isclose(position, nearest_boundary, rel_tol=0.0, abs_tol=1e-12):
            return int(nearest_boundary)
        return math.floor(position)

    def slot_index_before(self, time_s: float) -> int:
        """Return the last slot with positive overlap before ``time_s``."""
        position = time_s / self.slot_duration_s
        nearest_boundary = round(position)
        if math.isclose(position, nearest_boundary, rel_tol=0.0, abs_tol=1e-12):
            return int(nearest_boundary) - 1
        return math.floor(position)

    def snr_db_for_slot(self, slot_index: int) -> float:
        offset = slot_index - self.first_slot_index
        if offset < 0 or offset >= len(self.snr_db_values):
            raise IndexError(f"channel trace does not cover slot {slot_index}.")
        return self.snr_db_values[offset]

    def snr_db_at(self, time_s: float) -> float:
        """Return the latent SNR in the slot containing absolute ``time_s``."""
        return self.snr_db_for_slot(self.slot_index_at(time_s))

    def observe(
        self,
        *,
        observed_at_s: float,
        age_s: float,
        noise_std_dev_db: float,
        rng: np.random.Generator,
    ) -> ChannelObservation:
        """Create a noisy stale observation; does not return latent SNR."""
        if not math.isfinite(age_s) or age_s < 0:
            raise ValueError("age_s must be finite and zero or greater.")
        if not math.isfinite(noise_std_dev_db) or noise_std_dev_db < 0:
            raise ValueError("noise_std_dev_db must be finite and zero or greater.")
        if not isinstance(rng, np.random.Generator):
            raise TypeError("rng must be an explicit numpy.random.Generator.")
        sampled_at_s = observed_at_s - age_s
        actual_snr_db = self.snr_db_at(sampled_at_s)
        noise_db = float(rng.normal(0.0, noise_std_dev_db))
        return ChannelObservation(
            observed_at_s=observed_at_s,
            sample_age_s=age_s,
            observed_snr_db=actual_snr_db + noise_db,
        )


def generate_channel_trace(
    *,
    seed: int,
    horizon_s: float,
    mean_snr_db: float,
    sigma_db: float,
    temporal_correlation: float,
    slot_duration_s: float = 0.01,
    prehistory_s: float = 0.0,
) -> ChannelTrace:
    """Pre-generate a stationary AR(1) SNR trace with negative-time history.

    The zero-mean deviation follows ``X[k+1] = rho*X[k] +
    sigma*sqrt(1-rho**2)*Z[k]``. The initial sample is drawn from the
    stationary ``Normal(0, sigma**2)`` distribution, then samples are
    generated forward from the earliest retained (possibly negative) slot.
    ``mean_snr_db`` can be set to either a poor or good channel scenario; the
    same seed and arguments always produce the same immutable trace.
    """
    values = (horizon_s, mean_snr_db, sigma_db, temporal_correlation, slot_duration_s, prehistory_s)
    if not all(math.isfinite(v) for v in values):
        raise ValueError("channel parameters must be finite.")
    if horizon_s <= 0:
        raise ValueError("horizon_s must be greater than zero.")
    if slot_duration_s <= 0:
        raise ValueError("slot_duration_s must be greater than zero.")
    if sigma_db < 0:
        raise ValueError("sigma_db must be zero or greater.")
    if not 0 <= temporal_correlation <= 1:
        raise ValueError("temporal_correlation must be between zero and one inclusive.")
    if prehistory_s < 0:
        raise ValueError("prehistory_s must be zero or greater.")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise ValueError("seed must be an integer.")

    first_slot = -math.ceil(prehistory_s / slot_duration_s)
    last_slot = math.floor(horizon_s / slot_duration_s)
    count = last_slot - first_slot + 1
    rng = np.random.default_rng(int(seed))
    deviations = np.empty(count, dtype=np.float64)
    deviations[0] = float(rng.normal(0.0, sigma_db))
    innovation_scale = sigma_db * math.sqrt(1.0 - temporal_correlation**2)
    for i in range(1, count):
        z = float(rng.standard_normal())
        deviations[i] = temporal_correlation * deviations[i - 1] + innovation_scale * z
    samples = tuple(float(mean_snr_db + x) for x in deviations)
    return ChannelTrace(
        slot_duration_s=slot_duration_s,
        first_slot_index=first_slot,
        snr_db_values=samples,
        mean_snr_db=float(mean_snr_db),
        sigma_db=float(sigma_db),
        temporal_correlation=float(temporal_correlation),
    )
