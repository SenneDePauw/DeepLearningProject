"""Data: .wav's laden -> centreren + normaliseren -> log-Mel features -> stratified split.
Ondersteunt augmentatie, eigen opnames (--own) en een 'noise'-klasse."""
import re
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torchaudio
from scipy.io import wavfile
from tqdm import tqdm

SR = 16000          # sample rate
N_SAMPLES = SR      # 1 seconde per commando
N_MELS = 40
NOISE = "noise"     # naam van de 'geen commando'-klasse

_mel = torchaudio.transforms.MelSpectrogram(
    sample_rate=SR, n_fft=480, hop_length=160, n_mels=N_MELS)
_db = torchaudio.transforms.AmplitudeToDB(top_db=80)


def norm_label(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def with_noise(classes):
    """Voeg de klasse 'noise' (achteraan) toe als die er nog niet in zit."""
    classes = list(classes)
    if not any(norm_label(c) == NOISE for c in classes):
        classes.append(NOISE)
    return classes


def stratified_split(y, rng, val_frac=0.1, test_frac=0.1):
    """80/10/10-split waarbij elke klasse in dezelfde verhouding in train/val/test zit."""
    tr, va, te = [], [], []
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        n_va = max(1, int(round(len(idx) * val_frac)))
        n_te = max(1, int(round(len(idx) * test_frac)))
        va += idx[:n_va].tolist()
        te += idx[n_va:n_va + n_te].tolist()
        tr += idx[n_va + n_te:].tolist()
    return (np.array(tr, dtype=int), np.array(va, dtype=int), np.array(te, dtype=int))


def discover_classes(root):
    """Alle klassemappen (mappen die direct .wav-bestanden bevatten), alfabetisch."""
    root = Path(root)
    names = {w.parent.name for w in root.rglob("*.wav")
             if w.parent != root and not w.parent.name.startswith(".")}
    return sorted(names)


def get_label(path: Path, mode: str) -> str:
    if mode == "parent":
        return path.parent.name
    if mode == "grandparent":
        return path.parent.parent.name
    if mode == "prefix":            # bv. play_0001.wav -> "play"
        return path.stem.split("_")[0]
    raise ValueError(mode)


def inspect(root: str):
    wavs = sorted(Path(root).rglob("*.wav"))
    print(f"{len(wavs)} .wav bestanden gevonden in {root}\n")
    for w in wavs[:8]:
        print("  ", w.relative_to(root))
    for mode in ("parent", "grandparent", "prefix"):
        c = Counter(get_label(w, mode) for w in wavs)
        print(f"\n--label_from {mode}: {len(c)} labels, top 15:")
        print("  ", c.most_common(15))


def load_wave(path) -> torch.Tensor:
    sr, wav = wavfile.read(str(path))
    if wav.dtype == np.int16:
        wav = wav.astype(np.float32) / 32768.0
    elif wav.dtype == np.int32:
        wav = wav.astype(np.float32) / 2147483648.0
    elif wav.dtype == np.uint8:
        wav = (wav.astype(np.float32) - 128.0) / 128.0
    else:
        wav = wav.astype(np.float32)
    if wav.ndim == 1:
        wav = wav[:, None]
    wav = torch.from_numpy(np.ascontiguousarray(wav.mean(axis=1, dtype=np.float32)))
    if sr != SR:
        wav = torchaudio.functional.resample(wav, sr, SR)
    return wav


def center_word(wav: torch.Tensor) -> torch.Tensor:
    """Peak-normaliseer en centreer het woord op het zwaartepunt van de energie."""
    peak = wav.abs().max()
    if peak > 1e-6:
        wav = wav / peak
    frame = 160
    n = wav.numel() // frame
    noise_floor = 1e-4 * torch.randn(N_SAMPLES)
    if n < 5:
        return noise_floor
    env = wav[: n * frame].view(n, frame).pow(2).mean(1).sqrt()
    env = F.avg_pool1d(env.view(1, 1, -1), kernel_size=5, stride=1, padding=2).view(-1)
    if env.max() <= 1e-8:
        return noise_floor
    e2 = env.pow(2) * (env > 0.1 * env.max()).float()
    if e2.sum() <= 0:
        return noise_floor
    centroid = (e2 * torch.arange(n, dtype=torch.float32)).sum() / e2.sum()
    center = int((centroid.item() + 0.5) * frame)
    start = center - N_SAMPLES // 2
    out = torch.zeros(N_SAMPLES)
    s0, e0 = max(start, 0), min(start + N_SAMPLES, wav.numel())
    if e0 > s0:
        out[s0 - start: e0 - start] = wav[s0:e0]
    return out + noise_floor


def features(wav: torch.Tensor) -> torch.Tensor:
    return _db(_mel(center_word(wav))).T             # (T=101, 40)


def load_features(path) -> torch.Tensor:
    return features(load_wave(path))


def augment_wave(wav: torch.Tensor, rng) -> torch.Tensor:
    """Snelheid, galm, micro-filters en achtergrondruis (allemaal willekeurig)."""
    # 1. snelheid (snelle lineaire interpolatie)
    f = rng.uniform(0.85, 1.15)
    new_len = max(int(wav.numel() / f), 16)
    wav = F.interpolate(wav.view(1, 1, -1), size=new_len, mode="linear",
                        align_corners=False).view(-1)

    # 2. galm: synthetische kamerimpulsrespons (exponentieel wegstervende ruis)
    if rng.random() < 0.5:
        rt = rng.uniform(0.05, 0.3)                      # galmduur in seconden
        L = int(rt * SR)
        t = torch.arange(L, dtype=torch.float32) / SR
        rir = torch.randn(L) * torch.exp(-6.9 * t / rt)
        rir[0] = 1.0                                     # direct geluid
        rir = rir / rir.abs().sum()
        wav = torchaudio.functional.fftconvolve(wav, rir)[: wav.numel()]

    # 3. micro-nabootsing: laagdoorlaat en/of hoogdoorlaat
    if rng.random() < 0.4:
        wav = torchaudio.functional.lowpass_biquad(wav, SR, float(rng.uniform(2500, 7000)))
    if rng.random() < 0.4:
        wav = torchaudio.functional.highpass_biquad(wav, SR, float(rng.uniform(100, 400)))

    # 4. achtergrondruis
    snr_db = rng.uniform(0, 30)
    sig_pow = wav.pow(2).mean().clamp_min(1e-10)
    noise = torch.randn_like(wav) * (sig_pow / 10 ** (snr_db / 10)).sqrt()
    return wav + noise


# ---------------------------------------------------------------- noise-klasse
def _colored_noise(rng, beta):
    """Ruis met spectrum 1/f^beta (0 = wit, 1 = roze, 2 = bruin)."""
    f = np.fft.rfftfreq(N_SAMPLES, 1 / SR)
    f[0] = f[1]
    spec = rng.standard_normal(len(f)) + 1j * rng.standard_normal(len(f))
    x = np.fft.irfft(spec * f ** (-beta / 2), n=N_SAMPLES)
    return torch.from_numpy((x / (np.abs(x).max() + 1e-9)).astype(np.float32))


def synth_noise(rng) -> torch.Tensor:
    """1 seconde synthetisch 'geen-spraak'-geluid: ruis, brom, tikken, pieptonen, wind."""
    kind = int(rng.integers(0, 5))
    t = np.arange(N_SAMPLES) / SR
    if kind == 0:                                        # wit / roze / bruin
        return _colored_noise(rng, rng.uniform(0, 2))
    if kind == 1:                                        # brom + harmonischen
        f0 = float(rng.choice([50.0, 60.0, 100.0]))
        x = sum(rng.uniform(0.1, 1) * np.sin(2 * np.pi * f0 * k * t + rng.uniform(0, 6.28))
                for k in range(1, 5))
        return torch.from_numpy(np.asarray(x, dtype=np.float32)) + 0.1 * _colored_noise(rng, 1)
    if kind == 2:                                        # klikken / tikken
        x = 0.02 * _colored_noise(rng, 1)
        for _ in range(int(rng.integers(1, 6))):
            pos = int(rng.integers(0, N_SAMPLES - 400))
            L = int(rng.integers(50, 400))
            burst = torch.randn(L) * torch.exp(-torch.arange(L, dtype=torch.float32) / (L / 5))
            x[pos:pos + L] += burst * float(rng.uniform(0.5, 1.0))
        return x
    if kind == 3:                                        # piepje
        x = 0.05 * _colored_noise(rng, 0)
        start, length = int(rng.integers(0, 8000)), int(rng.integers(2000, 8000))
        tone = torch.from_numpy(np.sin(2 * np.pi * rng.uniform(200, 4000) * t[:length]).astype(np.float32))
        x[start:start + length] += tone * torch.hann_window(length)
        return x
    # kind == 4: wind / ademhaling (traag aanzwellende bruine ruis)
    mod = 0.5 + 0.5 * np.sin(2 * np.pi * rng.uniform(0.5, 3) * t + rng.uniform(0, 6.28))
    return _colored_noise(rng, 2) * torch.from_numpy(mod.astype(np.float32))


def speechlike_noise(pool, rng) -> torch.Tensor:
    """Spraakachtig geluid dat GEEN commando is: omgekeerd, gehusseld of dooreen gemixt."""
    w = pool[int(rng.integers(len(pool)))]
    mode = int(rng.integers(0, 3))
    if mode == 0:                                        # achterstevoren
        return torch.flip(w, [0])
    if mode == 1:                                        # in stukjes geknipt en gehusseld
        chunks = list(torch.chunk(w, int(rng.integers(4, 9))))
        order = rng.permutation(len(chunks))
        return torch.cat([chunks[i] for i in order])
    w2 = pool[int(rng.integers(len(pool)))]              # twee woorden door elkaar
    L = max(w.numel(), w2.numel())
    return F.pad(w, (0, L - w.numel())) + F.pad(torch.flip(w2, [0]), (L - w2.numel(), 0))


def unknown_word_noise(pool, rng) -> torch.Tensor:
    """Klinkt als een woord, maar is GEEN van de commando's."""
    w = pool[int(rng.integers(len(pool)))]
    n = w.numel()
    mode = int(rng.integers(0, 5))
    if mode == 0:                                        # stukje van een woord
        L = int(rng.uniform(0.2, 0.5) * SR)
        if n <= L:
            return w
        s = int(rng.integers(0, n - L))
        return w[s:s + L]
    if mode == 1:                                        # helft van woord A + helft van woord B
        w2 = pool[int(rng.integers(len(pool)))]
        return torch.cat([w[: n // 2], w2[w2.numel() // 2:]])
    if mode == 2:                                        # veel te snel/traag = andere klank
        f = rng.uniform(0.55, 0.8) if rng.random() < 0.5 else rng.uniform(1.3, 1.7)
        new_len = max(int(n / f), 16)
        return F.interpolate(w.view(1, 1, -1), size=new_len, mode="linear",
                             align_corners=False).view(-1)
    if mode == 3:                                        # 3 korte stukjes van verschillende woorden
        parts = []
        for _ in range(3):
            x = pool[int(rng.integers(len(pool)))]
            L = min(int(rng.uniform(0.15, 0.3) * SR), x.numel())
            s = int(rng.integers(0, max(1, x.numel() - L)))
            parts.append(x[s:s + L])
        return torch.cat(parts)
    return speechlike_noise(pool, rng)                   # omgekeerd / gehusseld / gemixt


def make_demo_data(root: str, n=150, seed=0):
    """Nepdata: twee 'woorden' = lage vs hoge toon met ruis. Enkel om de pipeline te testen."""
    rng = np.random.default_rng(seed)
    t = np.arange(SR) / SR
    for name, f0 in (("low", 300), ("high", 1200)):
        d = Path(root) / name
        d.mkdir(parents=True, exist_ok=True)
        for i in range(n):
            f = f0 * rng.uniform(0.8, 1.2)
            x = 0.3 * np.sin(2 * np.pi * f * t) + 0.05 * rng.standard_normal(SR)
            wavfile.write(str(d / f"{name}_{i:04d}.wav"), SR, x.astype("float32"))


def build_splits(root, classes, label_from="parent", seed=42,
                 own=None, n_aug=2, n_own_aug=8, max_per_class=None, n_noise=None,
                 standardize=True):
    """Als 'noise' in classes zit, wordt die klasse automatisch gegenereerd
    (+ eigen opnames uit <own>/noise indien aanwezig)."""
    print("Stap 1/4: bestanden zoeken...")
    wavs = sorted(Path(root).rglob("*.wav"))
    by_label = {}
    for w in wavs:
        by_label.setdefault(norm_label(get_label(w, label_from)), []).append(w)

    wanted = [norm_label(c) for c in classes]
    has_noise = NOISE in wanted
    missing = [c for c in wanted if c not in by_label and c != NOISE]
    if missing:
        raise SystemExit(f"Klassen {missing} niet gevonden. Beschikbaar: "
                         f"{sorted(by_label)[:30]}\nProbeer --inspect of een andere --label_from.")

    rng = np.random.default_rng(seed)
    paths, labels = [], []
    for idx, c in enumerate(wanted):
        if c == NOISE:
            continue
        files = list(by_label[c])
        rng.shuffle(files)
        files = files[:max_per_class]
        paths += files
        labels += [idx] * len(files)

    print("Stap 2/4: audio laden...")
    waves = [load_wave(p) for p in tqdm(paths, desc="Audio laden", unit="bestand")]

    if has_noise:
        noise_idx = wanted.index(NOISE)
        n_noise = n_noise or int(2.5 * len(labels) / max(1, len(classes) - 1))
        print(f"Noise-klasse genereren: {n_noise} samples "
              f"(20% synthetische ruis, 80% onbekend-woord-achtig geluid)")
        pool = list(waves)
        for _ in range(n_noise):
            if rng.random() < 0.2 or not pool:
                waves.append(synth_noise(rng))
            else:
                waves.append(unknown_word_noise(pool, rng))
            labels.append(noise_idx)

    print("Samples per klasse:", {classes[i]: labels.count(i) for i in range(len(classes))})
    y_all = np.array(labels)

    tr, va, te = stratified_split(y_all, rng)

    print(f"Stap 3/4: features maken (train x{1 + n_aug} door augmentatie)...")
    Xtr, ytr = [], []
    for i in tqdm(tr, desc="Train features", unit="sample"):
        Xtr.append(features(waves[i]))
        ytr.append(y_all[i])
        for _ in range(n_aug):
            Xtr.append(features(augment_wave(waves[i], rng)))
            ytr.append(y_all[i])
    Xva = [features(waves[i]) for i in tqdm(va, desc="Val features", unit="sample")]
    Xte = [features(waves[i]) for i in tqdm(te, desc="Test features", unit="sample")]
    yva, yte = list(y_all[va]), list(y_all[te])

    # eigen opnames: 70% train (sterk geaugmenteerd), 30% eigen test
    Xown, yown = [], []
    if own:
        print("Eigen opnames verwerken...")
        own_tr = 0
        for idx_c, c in enumerate(classes):
            files = sorted((Path(own) / c).glob("*.wav"))
            if not files:
                continue
            files = list(files)
            rng.shuffle(files)
            n_test = max(1, int(0.3 * len(files))) if len(files) >= 5 else 0
            for f in tqdm(files[n_test:], desc=f"Eigen train {c}", unit="opname"):
                w = load_wave(f)
                Xtr.append(features(w))
                ytr.append(idx_c)
                for _ in range(n_own_aug):
                    Xtr.append(features(augment_wave(w, rng)))
                    ytr.append(idx_c)
                own_tr += 1
            for f in files[:n_test]:
                Xown.append(features(load_wave(f)))
                yown.append(idx_c)
        print(f"Eigen opnames: {own_tr} in train, {len(Xown)} als eigen test")

    print("Stap 4/4: normaliseren...")
    Xtr = torch.stack(Xtr)
    if standardize:
        mean, std = Xtr.mean((0, 1)), Xtr.std((0, 1)) + 1e-5
    else:
        mean, std = torch.zeros(N_MELS), torch.ones(N_MELS)

    def prep(X, y):
        return (torch.stack(X) - mean) / std, torch.tensor(np.array(y))

    out = {
        "train": ((Xtr - mean) / std, torch.tensor(np.array(ytr))),
        "val": prep(Xva, yva),
        "test": prep(Xte, yte),
    }
    if Xown:
        out["own_test"] = prep(Xown, yown)

    Path("results").mkdir(exist_ok=True)
    torch.save({"mean": mean, "std": std, "classes": list(classes)}, "results/norm.pt")
    print(f"Klaar: train {len(out['train'][1])}, val {len(out['val'][1])}, "
          f"test {len(out['test'][1])} samples\n")
    return out