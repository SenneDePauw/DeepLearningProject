"""Train en vergelijk LSTM en KWT. Slaat modellen, resultaten en confusion matrices op in results/."""
import argparse
import copy
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from data import build_splits, discover_classes, inspect, make_demo_data, with_noise
from models import KWT, LSTMKWS

STANDARDIZE = True
BATCHNORM = True
OPTIMIZER = "Adam"
LR = 1e-4
BATCH_SIZE = 32
HIDDEN_DIM = 200
DROPOUT = 0.2
SEARCH_EPOCHS = 8

p = argparse.ArgumentParser()
p.add_argument("--demo", action="store_true", help="nepdata gebruiken")
p.add_argument("--data", help="map met .wav bestanden")
p.add_argument("--inspect", action="store_true", help="toon paden en labels en stop")
p.add_argument("--classes", nargs="+",
               help="te trainen klassen; standaard alle mappen met WAV-bestanden")
p.add_argument("--label_from", default="parent", choices=["parent", "grandparent", "prefix"])
p.add_argument("--own", help="map met eigen opnames (submappen per klasse)")
p.add_argument("--epochs", type=int, default=25)
p.add_argument("--bs", type=int, default=BATCH_SIZE)
p.add_argument("--seed", type=int, default=42)
p.add_argument("--n_aug", type=int, default=2, help="geaugmenteerde kopieen per train-sample")
p.add_argument("--require_cuda", action="store_true",
               help="stop als CUDA niet beschikbaar is (voor GPU-jobs)")
p.add_argument("--tune", action="store_true",
               help="vergelijk snel vijf configuraties per model op validation")
args = p.parse_args()

if args.inspect:
    if not args.data:
        raise SystemExit("Geef --data PAD mee bij --inspect")
    inspect(args.data)
    raise SystemExit

if args.demo:
    make_demo_data("demo_data")
    args.data, args.classes, args.label_from = "demo_data", ["low", "high"], "parent"

if not args.data:
    raise SystemExit("Geef --data PAD mee, of gebruik --demo")
if args.classes is None:
    args.classes = discover_classes(args.data)
    if not args.classes:
        raise SystemExit(
            f"Geen klassemappen met WAV-bestanden gevonden in {args.data}"
        )
args.classes = with_noise(args.classes)          # <-- NIEUW
print(f"Klassen ({len(args.classes)}): {', '.join(args.classes)}")

torch.manual_seed(args.seed)
np.random.seed(args.seed)
if args.require_cuda and not torch.cuda.is_available():
    raise SystemExit("CUDA is niet beschikbaar; de GPU-job wordt niet op CPU uitgevoerd.")
device = "cuda" if torch.cuda.is_available() else "cpu"
Path("results").mkdir(exist_ok=True)
print(f"Device: {device}\n")

splits = build_splits(args.data, args.classes, args.label_from,
                      args.seed, own=args.own, n_aug=args.n_aug,
                      standardize=STANDARDIZE)
n_classes = len(args.classes)


def loader(split, shuffle, batch_size, batchnorm):
    X, y = splits[split]
    batch_size = min(batch_size, len(y))
    if split == "train" and batchnorm and batch_size < 2:
        raise SystemExit("BatchNorm vereist minstens twee trainingssamples per batch.")
    drop_last = (split == "train" and batchnorm
                 and len(y) > batch_size and len(y) % batch_size == 1)
    generator = torch.Generator().manual_seed(args.seed) if shuffle else None
    return DataLoader(TensorDataset(X, y), batch_size=batch_size,
                      shuffle=shuffle, drop_last=drop_last, generator=generator)


def accuracy(y, predictions):
    return float(np.mean(y == predictions))


def macro_f1(y, predictions, n_classes):
    scores = []
    for label in range(n_classes):
        true_positive = np.count_nonzero((y == label) & (predictions == label))
        false_positive = np.count_nonzero((y != label) & (predictions == label))
        false_negative = np.count_nonzero((y == label) & (predictions != label))
        denominator = 2 * true_positive + false_positive + false_negative
        scores.append(2 * true_positive / denominator if denominator else 0.0)
    return float(np.mean(scores))


def confusion(y, predictions, n_classes):
    matrix = np.zeros((n_classes, n_classes), dtype=np.int64)
    np.add.at(matrix, (y, predictions), 1)
    return matrix


own_dl = loader("own_test", False, BATCH_SIZE, BATCHNORM) if "own_test" in splits else None


def spec_augment(x):
    """Willekeurige tijd- en frequentiemaskers (op genormaliseerde features: 0 = gemiddelde)."""
    x = x.clone()
    B, T, M = x.shape
    for b in range(B):
        if np.random.rand() < 0.5:
            w = np.random.randint(0, 10)
            s = np.random.randint(0, T - w)
            x[b, s:s + w] = 0
        if np.random.rand() < 0.5:
            w = np.random.randint(0, 6)
            s = np.random.randint(0, M - w)
            x[b, :, s:s + w] = 0
    return x


@torch.no_grad()
def evaluate(model, dl):
    model.eval()
    loss_sum, confident_wrong = 0.0, 0
    preds, ys = [], []
    loss_fn = nn.CrossEntropyLoss(reduction="sum")
    for xb, yb in dl:
        logits = model(xb.to(device))
        targets = yb.to(device)
        loss_sum += loss_fn(logits, targets).item()
        predictions = logits.argmax(1)
        confident_wrong += int(
            ((logits.softmax(dim=1).amax(dim=1) >= 0.8)
             & (predictions != targets)).sum().item()
        )
        preds.append(predictions.cpu())
        ys.append(yb)
    return (loss_sum / len(dl.dataset), torch.cat(ys).numpy(),
            torch.cat(preds).numpy(), confident_wrong)


@torch.no_grad()
def predict(model, dl):
    _, y, predictions, _ = evaluate(model, dl)
    return y, predictions


def train_model(name, model, train_dl, val_dl, config, epochs, restore_best=True):
    model.to(device)
    if config["optimizer"] != "Adam":
        raise ValueError(f"Niet-ondersteunde optimizer: {config['optimizer']}")
    opt = torch.optim.Adam(model.parameters(), lr=config["lr"])
    loss_fn = nn.CrossEntropyLoss()
    best_val_loss, best_state, best_metrics = float("inf"), None, None
    epoch_bar = tqdm(range(1, epochs + 1), desc=f"{name} totaal", unit="epoch")
    for ep in epoch_bar:
        model.train()
        total, n = 0.0, 0
        batch_bar = tqdm(train_dl, desc=f"  {name} epoch {ep}/{epochs}",
                         leave=False, unit="batch")
        for xb, yb in batch_bar:
            xb, yb = spec_augment(xb).to(device), yb.to(device)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            total += loss.item() * len(yb)
            n += len(yb)
            batch_bar.set_postfix(loss=f"{total / n:.3f}")
        val_loss, y, pr, confidently_wrong = evaluate(model, val_dl)
        val_acc = accuracy(y, pr)
        tqdm.write(
            f"[{name}] epoch {ep:02d}  train_loss {total / n:.3f}  "
            f"val_loss {val_loss:.3f}  val_acc {val_acc:.3f}  "
            f"val_confidently_wrong {confidently_wrong}"
        )
        epoch_bar.set_postfix(val_loss=f"{val_loss:.3f}", val_acc=f"{val_acc:.3f}")
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            best_metrics = {
                "best_epoch": ep,
                "val_loss": val_loss,
                "val_acc": val_acc,
                "val_confidently_wrong": confidently_wrong,
            }
    if restore_best and best_state is not None:
        model.load_state_dict(best_state)
    return model, best_metrics


def ms_per_pred(model, n=100):
    """Gemiddelde inferentietijd per sample op CPU (batch van 1)."""
    model = model.to("cpu").eval()
    X = splits["val"][0][:n]
    with torch.no_grad():
        for x in X[:10]:
            model(x.unsqueeze(0))
        t0 = time.perf_counter()
        for x in X:
            model(x.unsqueeze(0))
    return (time.perf_counter() - t0) / len(X) * 1000


def save_confusion(cm, name):
    fig, ax = plt.subplots(figsize=(4 + 0.4 * n_classes, 4 + 0.4 * n_classes))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(n_classes))
    ax.set_yticks(range(n_classes))
    ax.set_xticklabels(args.classes, rotation=45, ha="right")
    ax.set_yticklabels(args.classes)
    ax.set_xlabel("Voorspeld")
    ax.set_ylabel("Echt")
    ax.set_title(f"Confusion matrix {name}")
    for i in range(n_classes):
        for j in range(n_classes):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.tight_layout()
    fig.savefig(f"results/confusion_{name}.png", dpi=120)
    plt.close(fig)


def quick_search_configs(base):
    candidates = [
        base,
        {**base, "lr": 3e-4},
        {**base, "batch_size": 64},
        {**base, "hidden_dim": 100},
        {**base, "dropout": 0.1},
    ]
    unique = {}
    for config in candidates:
        key = tuple(config[k] for k in (
            "optimizer", "lr", "batch_size", "hidden_dim", "dropout", "batchnorm"
        ))
        unique[key] = config
    return list(unique.values())


def create_model(name, config):
    if name == "LSTM":
        return LSTMKWS(n_classes=n_classes, hidden=config["hidden_dim"],
                       dropout=config["dropout"], batchnorm=config["batchnorm"])
    return KWT(n_classes=n_classes, dim=config["hidden_dim"],
               dropout=config["dropout"], batchnorm=config["batchnorm"])


def fit_config(name, config, epochs):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    model = create_model(name, config)
    train_dl = loader("train", True, config["batch_size"], config["batchnorm"])
    val_dl = loader("val", False, config["batch_size"], config["batchnorm"])
    return train_model(name, model, train_dl, val_dl, config, epochs,
                       restore_best=True)

results = {}
trained_models = {}
selected_configs = {}
model_configs = {}
base_config = {
    "optimizer": OPTIMIZER,
    "lr": LR,
    "batch_size": args.bs,
    "hidden_dim": HIDDEN_DIM,
    "dropout": DROPOUT,
    "batchnorm": BATCHNORM,
}

for name in ("LSTM", "KWT"):
    candidates = quick_search_configs(base_config) if args.tune else [base_config]
    search_trials = []
    if args.tune:
        tune_epochs = min(args.epochs, SEARCH_EPOCHS)
        print(f"\n=== Snelle validation-zoektocht {name} ({len(candidates)} configuraties, "
              f"{tune_epochs} epochs per configuratie) ===")
        for trial, config in enumerate(candidates, start=1):
            _, metrics = fit_config(name, config, tune_epochs)
            search_trials.append({"config": config, **metrics})
            tqdm.write(
                f"[{name}] configuratie {trial}/{len(candidates)}  "
                f"val_loss {metrics['val_loss']:.3f}  val_acc {metrics['val_acc']:.3f}"
            )
        selected_config = min(
            search_trials,
            key=lambda result: (result["val_loss"], -result["val_acc"]),
        )["config"]
        print(f"[{name}] gekozen op validation-loss: {selected_config}")
    else:
        selected_config = base_config

    print(f"\n=== Definitieve training {name} ===")
    model, validation = fit_config(name, selected_config, args.epochs)
    validation["selected_config"] = selected_config
    validation["search_trials"] = search_trials
    selected_configs[name] = selected_config
    model_configs[name] = {
        key: selected_config[key] for key in ("hidden_dim", "dropout", "batchnorm")
    }
    trained_models[name] = model
    results[name] = validation

test_dl = loader("test", False, BATCH_SIZE, BATCHNORM)
for name, model in trained_models.items():
    print(f"\n=== Definitieve test: {name} ===")
    test_loss, y, pr, confidently_wrong = evaluate(model.to(device), test_dl)
    cm = confusion(y, pr, n_classes)
    save_confusion(cm, name)
    torch.save(model.state_dict(), f"results/{name}.pt")
    results[name].update({
        "test_loss": test_loss,
        "acc": accuracy(y, pr),
        "test_acc": accuracy(y, pr),
        "macro_f1": macro_f1(y, pr, n_classes),
        "test_confidently_wrong": confidently_wrong,
        "params": sum(p.numel() for p in model.parameters()),
        "ms_per_pred": ms_per_pred(model),
    })
    if own_dl is not None:
        yo, po = predict(model.to(device), own_dl)
        results[name]["own_acc"] = accuracy(yo, po)
        results[name]["own_n"] = int(len(yo))

norm_path = Path("results/norm.pt")
norm_data = torch.load(norm_path, map_location="cpu", weights_only=False)
norm_data["model_config"] = model_configs
torch.save(norm_data, norm_path)

print(f"\n{'Model':8s} {'ValAcc':>7s} {'TestAcc':>8s} {'MacroF1':>8s} "
      f"{'Params':>10s} {'ms/pred':>8s} {'EigenAcc':>9s}")
for name, r in results.items():
    own = f"{r['own_acc']:9.3f}" if "own_acc" in r else f"{'-':>9s}"
    print(f"{name:8s} {r['val_acc']:7.3f} {r['test_acc']:8.3f} "
          f"{r['macro_f1']:8.3f} {r['params']:10,d} {r['ms_per_pred']:8.2f} {own}")
if own_dl is not None:
    print(f"(EigenAcc = nauwkeurigheid op {results['LSTM']['own_n']} eigen opnames die NIET in de training zaten)")

with open("results/results.json", "w") as f:
    json.dump({
        "args": vars(args),
        "training_config": {
            "standardize": STANDARDIZE,
            "search": "quick-validation" if args.tune else "fixed",
            "search_epochs": min(args.epochs, SEARCH_EPOCHS) if args.tune else None,
            "selected": selected_configs,
        },
        "results": results,
    }, f, indent=2)
print("\nModellen, norm.pt, results.json en confusion matrices staan in results/")