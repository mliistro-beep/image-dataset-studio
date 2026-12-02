# Image Dataset Studio

Desktop app (PySide6) to prepare LoRA training datasets: **WD14 tagging**, **natural-language captioning with VLMs** and **prompt extraction from a single image**. Interface in English, Italian, Spanish, German, French, Brazilian Portuguese, Simplified Chinese and Japanese.

*[Versione italiana più sotto](#italiano)*

Current version: **1.1.0**, with the new advanced mode. See the [CHANGELOG](CHANGELOG.md).

## Features

| Tab | What it does |
|---|---|
| **Batch Tag (WD14)** | Auto-tagging with WD14 ConvNeXtV2 / SwinV2 / MOAT or WD v3 SwinV2 / ViT Large / EVA02 Large (ONNX). Confidence thresholds, rating/banned tag filters, min/max tags, trigger word, prepend/postpend, append or overwrite, manual review, plus a **Mass Tag Editor** (frequency table, bulk replace/add/delete). |
| **Batch Caption (VLM)** | Natural-language captions with Florence-2, moondream2 or JoyCaption. Custom instruction with presets, prefix (trigger word), append/overwrite, find & replace across captions, and a clearly visible **ETA**. |
| **Single Image / Prompt Extraction** | Drop, open or paste (Ctrl+V) an image and get tags, a description or both (tags first), ready to copy to the clipboard. Nothing is written to disk; the last 20 analyses of the session are kept in a history panel. |

WD14 and the VLM are **never loaded in memory at the same time**: the app unloads one model before loading the other.

### Advanced mode (🧪)

The 🧪 switch in the header shows two more tabs; with it off, the app works as before.

- **🧪 Project**: LoRA type and trigger word saved with the dataset; a concept filter (single tags or whole Danbooru tag groups, reversible); a dataset check; consistency analysis with proposals of tags to omit; variety and quality report with an optional aesthetic score; verification of uncertain tags with JoyCaption; caption ↔ tag comparison; export in a training format (Anima or generic); suggested repeats and epochs with a dataset TOML for sd-scripts and a command for Anima LoRA Studio; text search over the images.
- **🧪 Duplicates**: identical, near-identical and similar images in one or two folders; the images you keep are copied to a new folder.

Nothing in `original_dataset/` or in the source folders is modified, and every proposed change to the `.txt` files is applied only after you choose it.

### Hardware profiles for captioning

| Profile | Recommended model | Alternative | Notes |
|---|---|---|---|
| Universal (CPU) | Florence-2-large (0.77B) | moondream2 | ~4 GB RAM, ~40-70 s/image on an older CPU |
| GPU (CUDA) | JoyCaption Beta One (Llama 3.1 8B, 4-bit NF4) | — | ~6-7 GB VRAM, e.g. RTX 3060 12 GB. Linux/Windows only |
| Older laptop / limited RAM | moondream2 (bf16) | Florence-2-base (0.23B) | 8 GB RAM: close other heavy apps |

Florence-2 does not accept free-form instructions: with it the instruction field becomes a level-of-detail selector.

## Installation

### Automatic (Linux)

```bash
curl -fsSL https://raw.githubusercontent.com/mliistro-beep/image-dataset-studio/main/install.sh | bash
```

The script detects an NVIDIA GPU and picks the matching PyTorch CUDA build (otherwise it installs the CPU version), installs missing system packages (asking first), downloads the repository into `~/image-dataset-studio`, creates the virtual environment and adds an `image-dataset-studio` command plus an applications menu entry. Run it again to update. Options: `--dir PATH`, `--cpu`, `--gpu`, `--no-desktop`, `--yes`, `--uninstall`.

### Manual

Requires Python 3.10+.

```bash
git clone https://github.com/mliistro-beep/image-dataset-studio.git
cd image-dataset-studio
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
```

CPU (desktop, laptop, Mac):

```bash
pip install -r requirements.txt
```

NVIDIA GPU (enables the JoyCaption profile):

```bash
pip install -r requirements-gpu.txt
```

Model weights are downloaded automatically from HuggingFace the first time they are used (WD14 into `~/.cache/wd14_tagger`, VLMs into the standard HuggingFace cache). Cached WD14 files are checked once against the HuggingFace hash: an incomplete or corrupted file is downloaded again. Without a network connection the cached file is used and the check is retried on the next run.

## Usage

```bash
python run.py
```

On first start you must accept the license. The interface language follows the operating system (English if the system language is not supported) and can be changed from the 🌐 menu; the choice is remembered. Languages other than Italian and English were translated with the help of AI: corrections are welcome as issues or pull requests. On Linux, Chinese and Japanese need a CJK font (e.g. `fonts-noto-cjk`).

The ℹ️ **About** window shows the author, the links to the repository and to bug reports, the credits (models and libraries with their licenses) and the full license text.

### Dataset folder structure

Selecting a folder of images (or a ZIP/TAR archive) creates:

```
my_dataset/
├── original_dataset/    # copies of the source images renamed 000.jpg, 001.jpg, ... (source of truth) + rename_map.csv
├── dataset_tags/        # same images + .txt with WD14 tags
└── dataset_captions/    # same images + .txt with natural-language captions
```

Source files are never modified. Images are numbered in natural order (`img2` comes before `img10`). Use **Import new images** to add pictures to an existing dataset: they are numbered after the last one and only the new ones are processed. If `original_dataset` contains files with non-conforming names (e.g. `photo.jpg`, `0009.jpg`, `005.jpg` + `005.png`) processing is blocked with an explicit error.

## Development

The tests cover the pure logic (tags, dataset layout, archives, settings, downloads, translations, credits) and need neither torch nor onnxruntime:

```bash
python3 -m venv .venv
.venv/bin/pip install PySide6-Essentials numpy Pillow tqdm pytest
.venv/bin/python -m pytest -q tests
```

`tools/exit_repro.py` is a manual check for the crash on exit fixed in `run.py`. It needs the full installation and the WD14 model in the cache: `~/image-dataset-studio/venv/bin/python -I tools/exit_repro.py tags --runs 8` (the crash is intermittent, so it runs several times; exit code 1 if any run crashes).

Interface texts: Italian and English are in `dataset_studio/i18n_strings.py`, the other languages in `dataset_studio/translations/<language>.py`. `tests/test_i18n.py` checks that every language has every key with the same `{placeholders}`.

## License

Copyright © 2026 Mauro Liistro

This program is free software: you can redistribute it and/or modify it under the terms of the **GNU Affero General Public License, version 3 only** (`AGPL-3.0-only`), as published by the Free Software Foundation. It is distributed WITHOUT ANY WARRANTY. See [LICENSE](LICENSE).

If you distribute this program or a modified version, **or let others use it over a network**, you must make the complete source code available under the same license.

The AI models are **not** part of this repository and are subject to their own licenses: WD14 Tagger by SmilingWolf (Apache-2.0), Florence-2 by Microsoft (MIT), moondream2 by vikhyatk (Apache-2.0), JoyCaption by fancyfeast (no license of its own; derived from Llama 3.1, under the Llama 3.1 Community License, and SigLIP 2, under Apache-2.0).

---

<a name="italiano"></a>
# Italiano

Applicazione desktop (PySide6) per preparare dataset di training LoRA: **tagging WD14**, **caption in linguaggio naturale con VLM** ed **estrazione del prompt da una singola immagine**. Interfaccia in italiano, inglese, spagnolo, tedesco, francese, portoghese brasiliano, cinese semplificato e giapponese.

Versione attuale: **1.1.0**, con la nuova modalità avanzata. Vedi il [CHANGELOG](CHANGELOG.md#italiano).

## Funzionalità

| Scheda | Cosa fa |
|---|---|
| **Batch Tag (WD14)** | Auto-tagging con WD14 ConvNeXtV2 / SwinV2 / MOAT o WD v3 SwinV2 / ViT Large / EVA02 Large (ONNX). Soglie di confidenza, filtri rating/tag bannati, min/max tag, trigger word, prepend/postpend, append o sovrascrittura, revisione manuale e **Mass Tag Editor** (tabella frequenze, sostituzione/aggiunta/eliminazione in massa). |
| **Batch Caption (VLM)** | Caption in linguaggio naturale con Florence-2, moondream2 o JoyCaption. Istruzione personalizzabile con preset, prefisso (trigger word), append/sovrascrittura, trova e sostituisci su tutte le caption e **stima del tempo residuo** ben visibile. |
| **Singola Immagine / Estrazione Prompt** | Trascina, apri o incolla (Ctrl+V) un'immagine e ottieni tag, descrizione o entrambi (prima i tag), pronti da copiare negli appunti. Nessun file viene scritto su disco; le ultime 20 analisi della sessione restano nello storico. |

WD14 e il VLM **non vengono mai tenuti in memoria insieme**: l'app scarica un modello prima di caricare l'altro.

### Modalità avanzata (🧪)

L'interruttore 🧪 nell'intestazione mostra due schede in più; spento, l'app funziona come prima.

- **🧪 Progetto**: tipo di LoRA e trigger word salvati con il dataset; filtro dei concetti (singoli tag o interi tag group di Danbooru, reversibile); controllo del dataset; analisi di coerenza con proposte di tag da omettere; varietà e qualità con punteggio estetico facoltativo; verifica dei tag incerti con JoyCaption; confronto caption ↔ tag; esportazione in un formato di training (Anima o generico); ripetizioni ed epoche suggerite con un TOML di dataset per sd-scripts e un comando per Anima LoRA Studio; ricerca testuale tra le immagini.
- **🧪 Duplicati**: immagini identiche, quasi uguali e simili in una o due cartelle; le immagini tenute si copiano in una cartella nuova.

Niente in `original_dataset/` o nelle cartelle sorgente viene modificato, e ogni modifica proposta ai `.txt` si applica solo dopo la tua scelta.

### Profili hardware per il captioning

| Profilo | Modello consigliato | Alternativa | Note |
|---|---|---|---|
| Universale (CPU) | Florence-2-large (0.77B) | moondream2 | ~4 GB di RAM, ~40-70 s/immagine su una CPU datata |
| GPU (CUDA) | JoyCaption Beta One (Llama 3.1 8B, 4-bit NF4) | — | ~6-7 GB di VRAM, es. RTX 3060 12 GB. Solo Linux/Windows |
| Portatile datato / RAM limitata | moondream2 (bf16) | Florence-2-base (0.23B) | 8 GB di RAM: chiudi le altre app pesanti |

Florence-2 non accetta istruzioni libere: con questo modello il campo istruzione diventa un selettore del livello di dettaglio.

## Installazione

### Automatica (Linux)

```bash
curl -fsSL https://raw.githubusercontent.com/mliistro-beep/image-dataset-studio/main/install.sh | bash
```

Lo script rileva una GPU NVIDIA e sceglie la versione di PyTorch CUDA adatta (altrimenti installa la versione CPU), installa i pacchetti di sistema mancanti (chiedendo prima), scarica il repository in `~/image-dataset-studio`, crea l'ambiente virtuale e aggiunge il comando `image-dataset-studio` e una voce nel menu applicazioni. Rilancialo per aggiornare. Opzioni: `--dir PERCORSO`, `--cpu`, `--gpu`, `--no-desktop`, `--yes`, `--uninstall`.

### Manuale

Serve Python 3.10 o superiore.

```bash
git clone https://github.com/mliistro-beep/image-dataset-studio.git
cd image-dataset-studio
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
```

CPU (desktop, portatile, Mac):

```bash
pip install -r requirements.txt
```

GPU NVIDIA (abilita il profilo JoyCaption):

```bash
pip install -r requirements-gpu.txt
```

I pesi dei modelli vengono scaricati automaticamente da HuggingFace al primo utilizzo (WD14 in `~/.cache/wd14_tagger`, i VLM nella cache standard di HuggingFace). I file WD14 in cache vengono controllati una volta con l'hash di HuggingFace: un file incompleto o danneggiato viene scaricato di nuovo. Senza connessione si usa il file in cache e il controllo si ripete all'avvio successivo.

## Uso

```bash
python run.py
```

Al primo avvio va accettata la licenza. La lingua dell'interfaccia segue quella del sistema operativo (inglese se la lingua del sistema non è supportata) e si può cambiare dal menu 🌐; la scelta viene ricordata. Le lingue diverse da italiano e inglese sono state tradotte con l'aiuto dell'IA: correzioni benvenute come issue o pull request. Su Linux cinese e giapponese richiedono un font CJK (es. `fonts-noto-cjk`).

La finestra ℹ️ **Informazioni** mostra l'autore, i link al repository e alle segnalazioni, i crediti (modelli e librerie con le loro licenze) e il testo completo della licenza.

### Struttura delle cartelle

Selezionando una cartella di immagini (o un archivio ZIP/TAR) viene creato:

```
mio_dataset/
├── original_dataset/    # copie delle immagini sorgente rinominate 000.jpg, 001.jpg, ... (fonte di verità) + rename_map.csv
├── dataset_tags/        # stesse immagini + .txt con i tag WD14
└── dataset_captions/    # stesse immagini + .txt con le caption in linguaggio naturale
```

I file sorgente non vengono mai modificati. Le immagini vengono numerate in ordine naturale (`img2` viene prima di `img10`). Con **Importa nuove immagini** si aggiungono foto a un dataset esistente: vengono numerate dopo l'ultima e si elaborano solo quelle nuove. Se `original_dataset` contiene file con nomi non conformi (es. `foto.jpg`, `0009.jpg`, `005.jpg` + `005.png`) l'elaborazione si blocca con un errore esplicito.

## Sviluppo

I test coprono la logica pura (tag, struttura del dataset, archivi, impostazioni, download, traduzioni, crediti) e non richiedono né torch né onnxruntime:

```bash
python3 -m venv .venv
.venv/bin/pip install PySide6-Essentials numpy Pillow tqdm pytest
.venv/bin/python -m pytest -q tests
```

`tools/exit_repro.py` è una prova manuale del crash alla chiusura corretto in `run.py`. Serve l'installazione completa con il modello WD14 in cache: `~/image-dataset-studio/venv/bin/python -I tools/exit_repro.py tags --runs 8` (il crash è intermittente, quindi la prova si ripete più volte; codice di uscita 1 se almeno un avvio va in crash).

Testi dell'interfaccia: italiano e inglese sono in `dataset_studio/i18n_strings.py`, le altre lingue in `dataset_studio/translations/<lingua>.py`. `tests/test_i18n.py` controlla che ogni lingua abbia tutte le chiavi con gli stessi `{segnaposto}`.

## Licenza

Copyright © 2026 Mauro Liistro

Questo programma è software libero: puoi ridistribuirlo e/o modificarlo secondo i termini della **GNU Affero General Public License, solo versione 3** (`AGPL-3.0-only`), pubblicata dalla Free Software Foundation. È distribuito SENZA ALCUNA GARANZIA. Vedi [LICENSE](LICENSE) (il testo in inglese è l'unico legalmente valido).

Se distribuisci il programma o una versione modificata, **oppure lo rendi utilizzabile ad altri tramite rete**, devi renderne disponibile il codice sorgente completo sotto la stessa licenza.

I modelli di intelligenza artificiale **non** fanno parte di questo repository e sono soggetti alle rispettive licenze: WD14 Tagger di SmilingWolf (Apache-2.0), Florence-2 di Microsoft (MIT), moondream2 di vikhyatk (Apache-2.0), JoyCaption di fancyfeast (senza una licenza propria; deriva da Llama 3.1, con la Llama 3.1 Community License, e da SigLIP 2, con Apache-2.0).
