"""Gaussian filtering for the public, dB-valued AR(1) channel model."""

from __future__ import annotations

from dataclasses import dataclass
import math

from .channel import ChannelObservation


@dataclass(frozen=True, slots=True)
class GaussianChannelBelief:
    """Posterior over latent SNR in dB, without access to channel state.

    ``variance_db2`` is variance in squared dB units. The AR(1) stationary
    variance is ``sigma_db**2`` and transitions are counted in channel slots.
    """

    mean_snr_db: float
    variance_db2: float
    measurement_timestamp_s: float
    channel_mean_snr_db: float
    channel_std_dev_db: float
    temporal_correlation: float
    slot_duration_s: float
    prediction_timestamp_s: float | None = None

    def __post_init__(self) -> None:
        values = (self.mean_snr_db, self.variance_db2, self.measurement_timestamp_s,
                  self.channel_mean_snr_db, self.channel_std_dev_db,
                  self.temporal_correlation, self.slot_duration_s)
        if not all(math.isfinite(v) for v in values):
            raise ValueError("belief parameters must be finite.")
        if self.prediction_timestamp_s is None:
            object.__setattr__(self, "prediction_timestamp_s", self.measurement_timestamp_s)
        elif not math.isfinite(self.prediction_timestamp_s):
            raise ValueError("prediction_timestamp_s must be finite.")
        if self.variance_db2 < 0 or self.channel_std_dev_db < 0:
            raise ValueError("belief variance and channel standard deviation must be non-negative.")
        if not 0 <= self.temporal_correlation <= 1 or self.slot_duration_s <= 0:
            raise ValueError("belief correlation must be in [0, 1] and slot duration positive.")

    @classmethod
    def from_observation(
        cls,
        observation: ChannelObservation,
        *,
        channel_mean_snr_db: float,
        channel_std_dev_db: float,
        observation_noise_std_dev_db: float,
        temporal_correlation: float,
        slot_duration_s: float,
    ) -> "GaussianChannelBelief":
        """Initialize from the stationary Gaussian prior and a noisy sample."""
        sample_time = observation.observed_at_s - observation.sample_age_s
        prior = cls(
            channel_mean_snr_db,
            channel_std_dev_db**2,
            sample_time,
            channel_mean_snr_db,
            channel_std_dev_db,
            temporal_correlation,
            slot_duration_s,
        )
        return prior.update(
            observation.observed_snr_db,
            measurement_timestamp_s=sample_time,
            noise_variance_db2=observation_noise_std_dev_db**2,
        )

    def _slot_steps_to(self, timestamp_s: float) -> int:
        assert self.prediction_timestamp_s is not None
        if not math.isfinite(timestamp_s) or timestamp_s < self.prediction_timestamp_s - 1e-12:
            raise ValueError("prediction timestamp must be finite and non-decreasing.")
        # Count crossed absolute slot boundaries, rather than flooring elapsed
        # duration: even a short interval that straddles a boundary advances
        # the AR(1) process by one sample.
        old_slot = math.floor(self.prediction_timestamp_s / self.slot_duration_s + 1e-12)
        new_slot = math.floor(timestamp_s / self.slot_duration_s + 1e-12)
        return max(0, new_slot - old_slot)

    def predict(self, timestamp_s: float) -> "GaussianChannelBelief":
        """Predict mean and variance to a time using the AR(1) transition law."""
        steps = self._slot_steps_to(timestamp_s)
        rho_n = self.temporal_correlation**steps
        variance = rho_n**2 * self.variance_db2 + self.channel_std_dev_db**2 * (1.0 - rho_n**2)
        mean = self.channel_mean_snr_db + rho_n * (self.mean_snr_db - self.channel_mean_snr_db)
        return GaussianChannelBelief(
            mean, max(0.0, variance), self.measurement_timestamp_s,
            self.channel_mean_snr_db, self.channel_std_dev_db,
            self.temporal_correlation, self.slot_duration_s, timestamp_s,
        )

    def update(
        self,
        observed_snr_db: float,
        *,
        measurement_timestamp_s: float,
        noise_variance_db2: float,
    ) -> "GaussianChannelBelief":
        """Apply a scalar Gaussian measurement update at its sample timestamp."""
        if not all(math.isfinite(v) for v in (observed_snr_db, measurement_timestamp_s, noise_variance_db2)):
            raise ValueError("observation and timestamp must be finite.")
        if noise_variance_db2 < 0:
            raise ValueError("measurement noise variance must be non-negative.")
        prior = self.predict(measurement_timestamp_s)
        denominator = prior.variance_db2 + noise_variance_db2
        gain = 0.0 if denominator == 0 else prior.variance_db2 / denominator
        mean = prior.mean_snr_db + gain * (observed_snr_db - prior.mean_snr_db)
        variance = (1.0 - gain) * prior.variance_db2
        return GaussianChannelBelief(
            mean, max(0.0, variance), measurement_timestamp_s,
            self.channel_mean_snr_db, self.channel_std_dev_db,
            self.temporal_correlation, self.slot_duration_s, measurement_timestamp_s,
        )

    def observation_age_s(self, now_s: float) -> float:
        if not math.isfinite(now_s) or now_s < self.measurement_timestamp_s - 1e-12:
            raise ValueError("now_s must be finite and at or after the measurement.")
        return max(0.0, now_s - self.measurement_timestamp_s)

    @property
    def posterior_variance_db2(self) -> float:
        return self.variance_db2
