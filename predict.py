"""Test de getrainde modellen (LSTM + KWT) lokaal. Hiervoor heb je GEEN verbinding met de VSC nodig.

Je hebt enkel results/LSTM.pt, results/KWT.pt en results/norm.pt nodig.

Voorbeelden:
  python predict.py --list                       # toon beschikbare micro's
  python predict.py                              # live: zeg iets, zie ALLE klassen in %
  python predict.py --device 1                   # live met een bepaalde micro
  python predict.py --wav results/_mic.wav       # 1 bestand classificeren
  python predict.py --dataset C:\\kws_data\\extracted --n 50    # test per klasse op bestanden
"""
import argparse
import random
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torchaudio
from scipy.io import wavfile

from data import SR, features, get_label, load_features, norm_label
from models import build_models

p = argparse.ArgumentParser()
p.add_argument("--wav", help="classificeer 1 .wav-bestand i.p.v. de micro")
p.add_argument("--dataset", help="map met per-klasse-mappen; test per klasse op bestanden")
p.add_argument("--n", type=int, default=50, help="aantal bestanden per klasse (dataset-test)")
p.add_argument("--device", type=int, default=None, help="micro-nummer (zie --list)")
p.add_argument("--list", action="store_true", help="toon audioapparaten en stop")
p.add_argument("--threshold", type=float, default=0.8,
               help="onder deze zekerheid wordt het antwoord 'noise (onzeker)' (0 = uit)")
p.add_argument("--top", type=int, default=0, help="toon enkel de beste N klassen (0 = alle)")
p.add_argument("--playback", action="store_true", help="speel elke opname terug")
args = p.parse_args()

if args.list:
    import sounddevice as sd
    print(sd.query_devices())
    raise SystemExit

# ---------- modellen laden (altijd op CPU, ook als ze op de GPU getraind zijn) ----------
norm = torch.load("results/norm.pt", map_location="cpu", weights_only=False)
classes = norm["classes"]
n_cls = len(classes)

models = build_models(n_cls, norm.get("model_config"))
for name, m in models.items():
    m.load_state_dict(torch.load(f"results/{name}.pt", map_location="cpu"))
    m.eval()
    t = time.strftime("%d/%m/%Y %H:%M:%S", time.localtime(Path(f"results/{name}.pt").stat().st_mtime))
    print(f"Model {name}: results/{name}.pt (laatst gewijzigd {t})")
print(f"{n_cls} klassen: {classes}\n")


def logits_from_features(x):
    x = ((x - norm["mean"]) / norm["std"]).unsqueeze(0)
    with torch.no_grad():
        return {name: m(x)[0] for name, m in models.items()}


def probs_from_features(x):
    return {name: torch.softmax(logits, dim=0)
            for name, logits in logits_from_features(x).items()}


def verdict(probs):
    k = int(probs.argmax())
    pr = float(probs[k])
    if norm_label(classes[k]) == "noise":
        return "noise", pr
    if pr < args.threshold:
        return f"noise (onzeker, beste gok: {classes[k]})", pr
    return classes[k], pr


def bar(x, width=10):
    n = int(round(float(x) * width))
    return "#" * n + "." * (width - n)


def show(probs):
    names = list(models)
    avg = sum(probs[n] for n in names) / len(names)
    order = avg.argsort(descending=True).tolist()
    if args.top:
        order = order[:args.top]
    print(f"  {'Klasse':22s}" + "".join(f" {n:<17s}" for n in names))
    for k in order:
        print(f"  {classes[k]:22s}" + "".join(
            f" {float(probs[n][k]) * 100:5.1f}% {bar(probs[n][k])}" for n in names))
    print()
    labels = []
    for n in names:
        label, pr = verdict(probs[n])
        labels.append(label)
        print(f"  >> {n}: {label} ({pr:.0%})")
    k = int(avg.argmax())
    if len(set(labels)) > 1 or norm_label(classes[k]) == "noise" or float(avg[k]) < args.threshold:
        final = "noise"
    else:
        final = classes[k]
    print(f"  ==> EINDOORDEEL: {final} ({float(avg[k]):.0%})")
    print()


# ---------- micro ----------
def pick_device():
    import sounddevice as sd
    if args.device is not None:
        return args.device
    d = sd.default.device[0]
    if d is not None and d >= 0:
        return d
    for i, info in enumerate(sd.query_devices()):      # geen standaardmicro: neem de eerste met input
        if info["max_input_channels"] > 0:
            return i
    raise SystemExit("Geen opname-apparaat gevonden. Sluit een micro aan en controleer "
                     "Windows > Instellingen > Privacy en beveiliging > Microfoon.")


def record(dev, seconds=2.0):
    import sounddevice as sd
    try:
        rec = sd.rec(int(seconds * SR), samplerate=SR, channels=1, dtype="float32", device=dev)
        sd.wait()
        return rec[:, 0].copy()
    except sd.PortAudioError:                          # micro ondersteunt 16 kHz niet: resample
        sr = int(sd.query_devices(dev)["default_samplerate"])
        rec = sd.rec(int(seconds * sr), samplerate=sr, channels=1, dtype="float32", device=dev)
        sd.wait()
        wav = torch.from_numpy(rec[:, 0].copy())
        return torchaudio.functional.resample(wav, sr, SR).numpy()


def live():
    import sounddevice as sd
    dev = pick_device()
    print(f"Micro: {sd.query_devices(dev)['name']} (nummer {dev})")
    print("Zeg een commando, of iets anders (dat hoort 'noise' te geven). Stoppen: Ctrl+C\n")
    Path("results").mkdir(exist_ok=True)
    try:
        while True:
            input("Druk Enter en spreek meteen (opname van 2 seconden)... ")
            print("  Opnemen...")
            rec = record(dev)
            peak = float(np.abs(rec).max())
            if peak < 0.02:
                print(f"  Waarschuwing: heel zacht (piek {peak:.3f}). Spreek luider of kies een andere micro.")
            wavfile.write("results/_mic.wav", SR, rec.astype(np.float32))
            show(probs_from_features(features(torch.from_numpy(rec))))
            if args.playback:
                try:
                    sd.play(rec, SR)
                    sd.wait()
                except Exception as e:
                    print("  (terugspelen mislukt:", e, ")")
    except KeyboardInterrupt:
        print("\nGestopt.")


# ---------- test op datasetbestanden ----------
def dataset_test():
    print("=== Test op datasetbestanden ===")
    by_label = {}
    for w in sorted(Path(args.dataset).rglob("*.wav")):
        by_label.setdefault(norm_label(get_label(w, "parent")), []).append(w)
    ok = {n: 0 for n in models}
    total = 0
    for idx, c in enumerate(classes):
        files = by_label.get(norm_label(c), [])
        if not files:
            print(f"  {c:22s} (geen bestanden gevonden)")
            continue
        random.shuffle(files)
        files = files[:args.n]
        good = {n: 0 for n in models}
        for f in files:
            logits = logits_from_features(load_features(f))
            for n in models:
                good[n] += int(int(logits[n].argmax()) == idx)
        total += len(files)
        line = f"  {c:22s}"
        for n in models:
            ok[n] += good[n]
            line += f" | {n} {good[n]:3d}/{len(files):<3d} {good[n] / len(files):4.0%}"
        print(line)
    print("\n  TOTAAL:" + "".join(
        f"  {n}: {ok[n]}/{total} = {ok[n] / max(total, 1):.1%}" for n in models))
    print("  (Bestanden uit de trainingsdata geven een te rooskleurig beeld; live testen met je")
    print("   eigen stem is de echte test.)")


if args.wav:
    show(probs_from_features(load_features(args.wav)))
elif args.dataset:
    dataset_test()
else:
    live()