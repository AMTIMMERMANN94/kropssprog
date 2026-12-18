"""Hvem taler? Kobler stemmer sammen, så taleren ikke kun gættes ud fra mundbevægelser.

Mundbevægelser alene fejler, når taleren er uden for billedet (fx når et interview viser
den, der lytter), eller når to personer bevæger munden samtidig. Her får hvert talesegment
et stemmefingeraftryk (MFCC, klassisk taleteknik, ingen ekstra model). Segmenter med samme
stemme samles i grupper, og hver gruppe kobles til den person, hvis mund oftest bevægede sig,
mens den stemme talte.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

SR = 16000


def _mel_filters(n_fft: int, n_mels: int = 40, fmin: float = 60, fmax: float = 7600) -> np.ndarray:
    def hz2mel(f):
        return 2595 * np.log10(1 + f / 700)

    def mel2hz(m):
        return 700 * (10 ** (m / 2595) - 1)

    mels = np.linspace(hz2mel(fmin), hz2mel(fmax), n_mels + 2)
    bins = np.floor((n_fft + 1) * mel2hz(mels) / SR).astype(int)
    fb = np.zeros((n_mels, n_fft // 2 + 1))
    for i in range(1, n_mels + 1):
        a, b, c = bins[i - 1], bins[i], bins[i + 1]
        for k in range(a, b):
            fb[i - 1, k] = (k - a) / max(b - a, 1)
        for k in range(b, c):
            fb[i - 1, k] = (c - k) / max(c - b, 1)
    return fb


_FB = _mel_filters(512)
_DCT = np.cos(np.pi / 40 * (np.arange(40)[None, :] + 0.5) * np.arange(20)[:, None])


def mfcc(x: np.ndarray) -> np.ndarray:
    """MFCC-koefficienter (20) pr. 10 ms."""
    win, hop = 400, 160
    if len(x) < win:
        return np.zeros((0, 20))
    n = 1 + (len(x) - win) // hop
    idx = np.arange(win)[None, :] + hop * np.arange(n)[:, None]
    frames = x[idx] * np.hamming(win)
    spec = np.abs(np.fft.rfft(frames, 512)) ** 2
    energy = spec.sum(axis=1)
    keep = energy > np.percentile(energy, 30)          # kun stemte/høje rammer
    mel = np.log(spec[keep] @ _FB.T + 1e-10)
    return mel @ _DCT.T


def segment_embedding(audio: np.ndarray, start: float, end: float, pitch: Optional[float]) -> Optional[np.ndarray]:
    if end - start < 0.6:
        return None
    x = audio[int(start * SR):int(end * SR)]
    c = mfcc(x)
    if len(c) < 20:
        return None
    feat = np.concatenate([c[:, 1:].mean(0), c[:, 1:].std(0)])
    p = np.log(pitch) if pitch else np.nan
    return np.concatenate([feat, [p]])


def _cluster_all(X: np.ndarray, ks) -> dict[int, np.ndarray]:
    """Gennemsnitlig kobling på cosinus-lighed, kørt én gang. Returnerer gruppe-nummer pr. række for hvert k."""
    n = len(X)
    S = X @ X.T
    np.fill_diagonal(S, -np.inf)
    size = np.ones(n)
    alive = np.ones(n, bool)
    member = np.arange(n)
    want = sorted({k for k in ks if 1 <= k < n}, reverse=True)
    out: dict[int, np.ndarray] = {}
    count = n
    for k in want:
        while count > k:
            flat = int(np.argmax(S))
            i, j = divmod(flat, n)
            # Lance-Williams for gennemsnitlig kobling
            new = (size[i] * S[i] + size[j] * S[j]) / (size[i] + size[j])
            S[i, :] = new
            S[:, i] = new
            S[i, i] = -np.inf
            S[j, :] = -np.inf
            S[:, j] = -np.inf
            size[i] += size[j]
            alive[j] = False
            member[member == j] = i
            count -= 1
        _, lab = np.unique(member, return_inverse=True)
        out[k] = lab
    return out


def _cluster(X: np.ndarray, k: int) -> np.ndarray:
    return _cluster_all(X, [k])[k]


def _silhouette(X: np.ndarray, labels: np.ndarray) -> float:
    D = 1 - X @ X.T
    sil = []
    for i in range(len(X)):
        same = labels == labels[i]
        same[i] = False
        if not same.any():
            sil.append(0.0)
            continue
        a = D[i, same].mean()
        b = min(D[i, labels == g].mean() for g in set(labels) if g != labels[i])
        sil.append((b - a) / max(a, b, 1e-9))
    return float(np.mean(sil))


# Kræv tydelig adskillelse, så én stemme ikke deles i to.
MIN_SILHOUETTE = 0.2


def voice_groups(embs: list[np.ndarray], max_speakers: int = 4) -> Optional[np.ndarray]:
    """Grupperer stemmer. None hvis der er for få segmenter."""
    X = np.array(embs, float)
    if len(X) < 4:
        return None
    # Tonehøjde mangler i nogle segmenter: brug medianen.
    col = X[:, -1]
    col[np.isnan(col)] = np.nanmedian(col) if np.isfinite(col).any() else 0.0
    X = (X - X.mean(0)) / (X.std(0) + 1e-6)
    X[:, -1] *= 2.0                                    # tonehøjden er et stærkt kendetegn
    X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-9
    best_k, best_s, best_lab = 1, MIN_SILHOUETTE, np.zeros(len(X), int)
    all_labels = _cluster_all(X, range(2, min(max_speakers, len(X) - 1) + 1))
    for k, lab in all_labels.items():
        s = _silhouette(X, lab)
        if s > best_s:
            best_k, best_s, best_lab = k, s, lab
    return best_lab


def refine_speakers(segments, audio: np.ndarray, visible: dict[int, np.ndarray], times: np.ndarray,
                    max_speakers: int = 4) -> None:
    """Retter talerne ud fra stemmegrupper.

    segments: talesegmenter, hvor speaker/speaker_sure allerede er gættet ud fra munden.
    visible: pid -> bool-array over times (personens ansigt er synligt).
    """
    idx, embs = [], []
    for i, s in enumerate(segments):
        e = segment_embedding(audio, s.start, s.end, s.pitch_hz)
        if e is not None:
            idx.append(i)
            embs.append(e)
    labels = voice_groups(embs, max_speakers)
    if labels is None:
        return
    # Stemmer fra mundbevægelser: sikre gæt tæller dobbelt.
    votes: dict[int, dict[int, float]] = {}
    for i, g in zip(idx, labels):
        s = segments[i]
        if s.speaker is not None:
            votes.setdefault(int(g), {}).setdefault(s.speaker, 0.0)
            votes[int(g)][s.speaker] += 2.0 if s.speaker_sure else 1.0
    # Én person pr. stemmegruppe og én stemmegruppe pr. person: de stærkeste par vælges først.
    owner: dict[int, tuple[int, bool]] = {}
    taken: set[int] = set()
    pairs = []
    for g, v in votes.items():
        total = sum(v.values())
        for pid, w in v.items():
            pairs.append((w, w / total, g, pid))
    for w, share, g, pid in sorted(pairs, reverse=True):
        if g in owner or pid in taken:
            continue
        if w >= 2 and share >= 0.6:
            owner[g] = (pid, w >= 4 and share >= 0.75)
            taken.add(pid)
    for i, g in zip(idx, labels):
        s = segments[i]
        if int(g) not in owner:
            continue
        pid, strong = owner[int(g)]
        if s.speaker == pid:
            s.speaker_sure = s.speaker_sure or strong
            continue
        # Stemmen peger på en anden person end munden. Et sikkert mund-gæt overskrives aldrig,
        # men markeres som usikkert. Ellers følges stemmen, men linjen markeres altid som usikker.
        if s.speaker_sure:
            s.speaker_sure = False
            continue
        s.speaker = pid
        s.speaker_sure = False
