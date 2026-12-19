"""Waveform decoding, fixed-hop slicing, quality estimation and onset evidence."""

from __future__ import annotations

import math
from collections.abc import Iterator
from pathlib import Path

import numpy as np
from scipy import fft, ndimage, signal

from .config import AudioSettings

SAMPLE_RATE = 32000


def resample(wave: np.ndarray, native_rate: int, target_rate: int) -> np.ndarray:
    """Resample with an anti-aliasing filter."""
    if native_rate != target_rate:
        gcd = math.gcd(native_rate, target_rate)
        wave = signal.resample_poly(wave, target_rate // gcd, native_rate // gcd)
    return np.asarray(wave, dtype=np.float32)


def load_audio(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Return 32 kHz mono and native samples for clipping measurement."""
    if path.stat().st_size == 0:
        raise ValueError("zero_length")
    try:
        import soundfile as sf
    except ImportError:
        if path.suffix.lower() != ".wav":
            raise
        from scipy.io import wavfile

        native_rate, samples = wavfile.read(path)
        if samples.dtype.kind in "iu":
            limits = np.iinfo(samples.dtype)
            center = (limits.max + 1) / 2 if samples.dtype.kind == "u" else 0
            scale = max(-limits.min, limits.max + 1) - center
            samples = (samples.astype(np.float32) - center) / scale
        samples = np.asarray(samples, dtype=np.float32).reshape(len(samples), -1)
    else:
        samples, native_rate = sf.read(path, dtype="float32", always_2d=True)
    if not len(samples) or not np.isfinite(samples).all():
        raise ValueError("empty_or_invalid_samples")
    return resample(samples.mean(axis=1, dtype=np.float32), native_rate, SAMPLE_RATE), samples


def iter_windows(wave: np.ndarray, settings: AudioSettings) -> Iterator[tuple[int, int, np.ndarray]]:
    """Yield actual sample bounds and a fixed-size repeat-padded model window."""
    size = round(settings.window_seconds * SAMPLE_RATE)
    hop = round(settings.hop_seconds * SAMPLE_RATE)
    if not 0 < hop <= size:
        raise ValueError("Window and hop must span at least one sample")
    for start in range(0, len(wave), hop):
        end = min(start + size, len(wave))
        yield start, end, np.resize(wave[start:end], size)
        if end == len(wave):
            break


def audio_quality(wave: np.ndarray, settings: AudioSettings, native: np.ndarray | None = None) -> dict[str, float]:
    """Measure rolling band SNR, spectral flatness, clipping, silence and bass energy."""
    size, hop = 1024, 320
    tail = max(0, size - len(wave)) if len(wave) < size else (-(len(wave) - size)) % hop
    padded = np.pad(wave, (0, tail)) if tail else wave
    frames = np.lib.stride_tricks.sliding_window_view(padded, size)[::hop]
    spectrum = np.abs(fft.rfft(frames * np.hanning(size).astype(np.float32), axis=1)) ** 2
    frequencies = np.fft.rfftfreq(size, 1 / SAMPLE_RATE)
    band = spectrum[:, (frequencies >= 100) & (frequencies <= 10000)]
    energy = band.sum(axis=1)
    rolling = max(3, round(settings.noise_floor_seconds * SAMPLE_RATE / hop) | 1)
    floor = ndimage.percentile_filter(energy, settings.noise_floor_percentile, size=rolling, mode="nearest")
    excess = np.maximum(0, energy - floor).mean()
    eps = 1e-12
    snr = float(np.clip(10 * np.log10((excess + eps) / (floor.mean() + eps)), -40, 60))
    flatness = np.exp(np.log(np.maximum(band, eps)).mean(axis=1)) / np.maximum(band.mean(axis=1), eps)
    active = np.sqrt(np.mean(frames**2, axis=1)) >= settings.silence_rms
    clipping = wave if native is None else native
    bass = spectrum[:, (frequencies >= 100) & (frequencies <= settings.noise_low_frequency_hz)].sum()
    return {"snr_db": snr if active.any() else -40.0,
            "spectral_flatness": float(np.clip(np.median(flatness[active]), 0, 1)) if active.any() else 0.0,
            "clipping_ratio": float(np.mean(np.abs(clipping) >= 0.999)), "silence_ratio": float(1 - active.mean()),
            "low_frequency_ratio": float(np.clip(bass / max(float(spectrum[:, frequencies >= 100].sum()), eps), 0, 1))}


def mel_spectrogram(wave: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute a mel power spectrogram and its band centers."""
    padded = np.pad(wave, (0, max(0, 1024 - len(wave))))
    try:
        import librosa

        mel = librosa.feature.melspectrogram(y=padded, sr=SAMPLE_RATE, n_fft=1024, hop_length=320,
                                            n_mels=64, fmin=100, fmax=12000, center=False)
        return mel, librosa.mel_frequencies(n_mels=66, fmin=100, fmax=12000)[1:-1]
    except ImportError:
        # The engineering diagnostics can run from a minimal scientific Python install.
        frames = np.lib.stride_tricks.sliding_window_view(padded, 1024)[::320]
        spectrum = np.abs(fft.rfft(frames * np.hanning(1024))) ** 2
        edges = 700 * np.expm1(np.linspace(np.log1p(100 / 700), np.log1p(12000 / 700), 66))
        centers = edges[1:-1]
        frequencies = np.fft.rfftfreq(1024, 1 / SAMPLE_RATE)
        left = (frequencies - edges[:-2, None]) / (centers - edges[:-2])[:, None]
        right = (edges[2:, None] - frequencies) / (edges[2:] - centers)[:, None]
        filters = np.maximum(0, np.minimum(left, right))
        return filters @ spectrum.T, centers


def concurrent_onsets(wave: np.ndarray, settings: AudioSettings) -> bool:
    """Find adjacent-in-time onsets carrying substantial energy in disjoint bands."""
    if len(wave) < SAMPLE_RATE // 5:
        return False
    mel, centers = mel_spectrogram(wave)
    if mel.max() <= 1e-10:
        return False
    total = mel.sum(axis=0)
    active_bands = []
    for lo, hi in settings.overlap_bands_hz:
        band = mel[(centers >= lo) & (centers < hi)]
        if not len(band) or band.max() <= mel.max() * 0.01:
            continue
        try:
            import librosa

            envelope = librosa.onset.onset_strength(S=librosa.power_to_db(band, ref=np.max),
                                                    sr=SAMPLE_RATE, hop_length=320, center=False)
            onsets = librosa.onset.onset_detect(onset_envelope=envelope, sr=SAMPLE_RATE, hop_length=320)
        except ImportError:
            log_power = 10 * np.log10(np.maximum(band, band.max() * 1e-6))
            envelope = np.maximum(0, np.diff(log_power, axis=1, prepend=log_power[:, :1])).mean(axis=0)
            onsets, _ = signal.find_peaks(envelope, prominence=max(0.5, 0.25 * envelope.max()), distance=5)
        energy = band.sum(axis=0)
        active_bands.append([int(frame) for frame in onsets
                             if energy[frame:frame + 6].sum() >= 0.12 * total[frame:frame + 6].sum()])
    margin = round(settings.overlap_tolerance_seconds * SAMPLE_RATE / 320)
    return any(abs(left - right) <= margin for i, band in enumerate(active_bands)
               for other in active_bands[i + 1:] for left in band for right in other)
