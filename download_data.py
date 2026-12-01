"""Download and extract all Free_ST_English command classes from Hugging Face."""
from pathlib import Path
from shutil import copyfileobj
from zipfile import ZipFile

from huggingface_hub import HfApi, hf_hub_download

REPO_ID = "lugan/Syntts-Commands-Media-Dataset"
PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data" / "Free_ST_English"
DOWNLOAD_DIR = PROJECT_DIR / "data" / ".hf_download"
COMPLETE_MARKER = DATA_DIR / ".download_complete"


def main():
    if COMPLETE_MARKER.exists():
        print(f"Dataset is al volledig gedownload: {DATA_DIR}")
        return

    files = HfApi().list_repo_files(REPO_ID, repo_type="dataset")
    archives = sorted(
        name for name in files
        if name.startswith("Free_ST_English/") and name.lower().endswith(".zip")
    )
    if not archives:
        raise RuntimeError(f"Geen klasse-archieven gevonden in {REPO_ID}")

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    DOWNLOAD_DIR.mkdir(parents=True, exist_ok=True)
    for archive in archives:
        class_name = Path(archive).stem
        class_dir = DATA_DIR / class_name
        class_marker = class_dir / ".download_complete"
        if class_marker.exists():
            print(f"Overslaan, al uitgepakt: {class_name}")
            continue

        print(f"Downloaden en uitpakken: {class_name}")
        zip_path = Path(hf_hub_download(
            repo_id=REPO_ID,
            repo_type="dataset",
            filename=archive,
            local_dir=str(DOWNLOAD_DIR),
        ))
        class_dir.mkdir(parents=True, exist_ok=True)
        wav_count = 0
        seen_names = set()
        with ZipFile(zip_path) as zipped:
            for member in zipped.infolist():
                if member.is_dir() or not member.filename.lower().endswith(".wav"):
                    continue
                filename = Path(member.filename).name
                if filename in seen_names:
                    raise RuntimeError(
                        f"Dubbele WAV-bestandsnaam in {archive}: {filename}"
                    )
                seen_names.add(filename)
                with zipped.open(member) as source, (class_dir / filename).open("wb") as target:
                    copyfileobj(source, target)
                wav_count += 1

        if not wav_count:
            raise RuntimeError(f"Geen WAV-bestanden gevonden in {archive}")
        class_marker.write_text(f"{wav_count}\n", encoding="utf-8")
        zip_path.unlink()
        print(f"  {wav_count} bestanden uitgepakt")

    classes = sorted(
        folder.name for folder in DATA_DIR.iterdir()
        if folder.is_dir() and any(folder.glob("*.wav"))
    )
    if len(classes) != len(archives):
        raise RuntimeError(
            f"Verwachtte {len(archives)} klassen maar vond {len(classes)} uitgepakte klassen"
        )
    total = sum(len(list((DATA_DIR / name).glob("*.wav"))) for name in classes)
    COMPLETE_MARKER.write_text("\n".join(classes) + "\n", encoding="utf-8")
    print(f"\nKlaar: {total} WAV-bestanden in {len(classes)} klassen.")
    print(f"Datasetmap: {DATA_DIR}")


if __name__ == "__main__":
    main()
