# KWS: LSTM vs Keyword Transformer (SynTTS-Commands)

## Setup
Op de Vlaamse Supercomputer worden de Python- en PyTorch-modules geladen via `module load`.
Installeer geen packages met `pip`.

## 1. Pipeline testen (nepdata, geen download nodig)
    python train.py --demo

## 2. Echte data
Download en pak alle Engelse commando-klassen rechtstreeks uit Hugging Face uit op
de cluster. De download is ongeveer 1.6 GB gecomprimeerd en wordt niet in Git gezet.

Voer vanuit de projectmap in een VSC-terminal uit:

    module load PyTorch-bundle/2.9.1-foss-2025a-CUDA-12.8.0-whl
    python download_data.py

De downloader haalt alle ZIP-bestanden uit `Free_ST_English` en maakt
`data/Free_ST_English/<commando>/*.wav`. Daarna dien je, nog steeds vanuit de
projectmap, de GPU-training in:

    sbatch gpu.slurm

Standaard worden alle gevonden commando-mappen als klassen gebruikt; je hoeft dus geen
`--classes` mee te geven. Elk WAV-bestand wordt gebruikt in de train-, validatie- of
testset (80/10/10). De uitvoer komt in `results/` (modellen, resultaten en confusion
matrices). Het SLURM-script laadt de benodigde modules via `module load`; `pip install`
is niet nodig.

De `noise`-klasse wordt tijdens de training synthetisch gegenereerd met willekeurige
achtergrondgeluiden. Er worden geen fragmenten van de commando-opnames gebruikt als
noise-voorbeelden.

Training gebruikt gestandaardiseerde invoer, BatchNorm, Adam (learning rate `1e-4`),
batch size `32`, hidden dimension `200` en dropout `0.2`. Per model wordt het epoch met
de laagste validatie-loss bewaard; de testset wordt pas na alle training gebruikt voor
de definitieve meting.

Wil je snel waarden vergelijken, dien dan in:

    sbatch gpu.slurm --tune

Per model worden vijf configuraties op de validatieset vergeleken (maximaal 8 epochs
per configuratie). De gekozen configuratie wordt daarna opnieuw met het volledige
epoch-aantal getraind; pas daarna wordt de testset gebruikt. De zoekronde varieert
learning rate, batch size, hidden dimension en dropout. Adam, standaardiseren en
BatchNorm blijven daarbij vast. De gekozen waarden en scores staan in
`results/results.json`.