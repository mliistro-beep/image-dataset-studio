# Changelog

*[Versione italiana più sotto](#italiano)*

## 1.1.0 — 2026-12-02

Adds an optional **advanced mode** (🧪 switch in the header). With the switch off, the app works as in 1.0.0, with more tagger models.

### Advanced mode

- **🧪 Project tab**: LoRA type (style, person, character, concept), trigger word, optional series and artist, saved
  in `ids_project.json` inside the dataset folder.
  - **Concept filter**: omit single tags or whole Danbooru tag groups from `dataset_tags/`. The full tagger output is
    kept in `ids_project.sqlite`, so a removed concept can come back; manual edits made after the filter are kept.
  - **Dataset check**: images without `.txt` and vice versa, BOM, empty files, missing trigger, repeated tags, messy
    separators, long captions, Danbooru aliases, tags implied by others. Only mechanical problems are fixed
    automatically.
  - **Consistency analysis**: tag frequencies, isolated tags, contradictions (hair and eye colour, hair length) and
    proposals of tags to omit for the chosen LoRA type.
  - **📊 Variety and quality**: repeated shots, framing/angle/background distribution, a "single subject" warning for
    style LoRAs, resolution, blur, JPEG quality, watermark-like tags and an optional aesthetic score.
  - **🔎 Uncertain tags**: tags with a borderline tagger confidence are checked by JoyCaption with a yes/no question;
    you choose which changes to apply.
  - **🔗 Captions and formats**: compares captions and tags (contradictions, tags named only in the caption) and
    exports the dataset in a training format (Anima or generic; tags and caption on two lines, one line, or tags only).
  - **🚀 Training**: suggested repeats and epochs for the LoRA type, a dataset TOML for sd-scripts and a command to copy
    for Anima LoRA Studio.
  - **🔎 Text search**: find the images that best match an English sentence.
- **🧪 Duplicates tab**: identical, near-identical and similar images in one or two folders, with a suggestion of
  which copy to keep; kept images are copied to a new folder.
- Danbooru vocabulary (aliases, implications, tag groups) from `deepghs/danbooru_wikis_full`, downloaded on request.

### New models (downloaded on first use, pinned to fixed revisions)

- WD v3 taggers (SwinV2, ViT Large, EVA02 Large), also available in the basic mode.
- SigLIP 2 base for embeddings (duplicates, variety, text search).
- Aesthetic scores: `deepghs/anime_aesthetic` for illustrations, Aesthetic Predictor V2.5 for photos.

### Reliability

- Advanced operations never modify `original_dataset/` or the source folders; every `.txt` change goes through the
  project database and skips files changed after the analysis.
- Still only one model in memory at a time; the Project tab shows a progress bar during long operations.

## 1.0.0 — 2026-11-27

First stable release.

### Features

- **Batch Tag (WD14)**: ConvNeXtV2 / SwinV2 / MOAT models (ONNX, CUDA with CPU fallback), confidence thresholds,
  rating and banned tag filters, min/max tags, trigger word, prepend/postpend, append or overwrite, manual review and
  a **Mass Tag Editor** (frequency table, bulk replace/add/delete).
- **Batch Caption (VLM)**: Florence-2, moondream2 and JoyCaption Beta One (4-bit on CUDA), instruction presets,
  prefix, append/overwrite, find & replace, ETA. One caption per line in each `.txt`.
- **Single Image / Prompt Extraction**: drop, open or paste an image and get tags, a description or both; nothing is
  written to disk, with a history of the last 20 analyses.
- Dataset layout with `original_dataset/` as the source of truth (sequential names in natural order,
  `rename_map.csv`), archive import, `dataset_tags/` and `dataset_captions/`.
- Interface in 8 languages (en, it, es, de, fr, pt_BR, zh_CN, ja); Linux installer with NVIDIA GPU detection.

### Reliability

- Only one model in memory at a time; Stop works during model downloads too.
- WD14 models verified against the Hugging Face hash; offline use of a verified cache.
- VLM models pinned to fixed Hub revisions; abandoned partial downloads are cleaned up.
- Text in the editors is never lost: save or confirm before discarding; `.txt` and `settings.json` written atomically.
- Clean exit with no crash when closing the app.

<a id="italiano"></a>

## 1.1.0 — 02/12/2026 (italiano)

Aggiunge una **modalità avanzata** facoltativa (interruttore 🧪 nell'intestazione). Con l'interruttore spento l'app
funziona come la 1.0.0, con più modelli di tagging.

### Modalità avanzata

- **Scheda 🧪 Progetto**: tipo di LoRA (stile, persona, personaggio, concetto), trigger word, serie e artista
  facoltativi, salvati in `ids_project.json` nella cartella del dataset.
  - **Filtro dei concetti**: omette singoli tag o interi tag group di Danbooru da `dataset_tags/`. L'output completo
    del tagger resta in `ids_project.sqlite`, così un concetto tolto può tornare; le modifiche a mano fatte dopo il
    filtro si conservano.
  - **Controllo del dataset**: immagini senza `.txt` e viceversa, BOM, file vuoti, trigger mancante, tag ripetuti,
    separatori disordinati, caption lunghe, alias di Danbooru, tag implicati da altri. Si correggono da soli solo i
    problemi meccanici.
  - **Analisi di coerenza**: frequenze dei tag, tag isolati, contraddizioni (colore di capelli e occhi, lunghezza dei
    capelli) e proposte di tag da omettere per il tipo di LoRA scelto.
  - **📊 Varietà e qualità**: scatti ripetuti, distribuzione di inquadrature, angolazioni e sfondi, avviso «soggetto
    unico» per le LoRA di stile, risoluzione, sfocatura, qualità JPEG, tag come watermark e punteggio estetico
    facoltativo.
  - **🔎 Tag incerti**: i tag con una confidenza del tagger al limite vengono giudicati da JoyCaption con una domanda
    sì/no; scegli tu quali modifiche applicare.
  - **🔗 Caption e formati**: confronta caption e tag (contraddizioni, tag nominati solo nella caption) ed esporta il
    dataset in un formato di training (Anima o generico; tag e caption su due righe, una riga sola o solo tag).
  - **🚀 Training**: ripetizioni ed epoche suggerite per il tipo di LoRA, un TOML di dataset per sd-scripts e un
    comando da copiare per Anima LoRA Studio.
  - **🔎 Ricerca testuale**: trova le immagini più vicine a una frase in inglese.
- **Scheda 🧪 Duplicati**: immagini identiche, quasi uguali e simili in una o due cartelle, con il suggerimento della
  copia da tenere; le immagini tenute si copiano in una cartella nuova.
- Vocabolario di Danbooru (alias, implicazioni, tag group) da `deepghs/danbooru_wikis_full`, scaricato su richiesta.

### Modelli nuovi (scaricati al primo uso, a revisioni fisse)

- Tagger WD v3 (SwinV2, ViT Large, EVA02 Large), disponibili anche nella modalità di base.
- SigLIP 2 base per gli embedding (duplicati, varietà, ricerca testuale).
- Punteggio estetico: `deepghs/anime_aesthetic` per le illustrazioni, Aesthetic Predictor V2.5 per le foto.

### Affidabilità

- Le operazioni avanzate non modificano mai `original_dataset/` né le cartelle sorgente; ogni modifica ai `.txt` passa
  dal database del progetto e salta i file cambiati dopo l'analisi.
- Sempre un solo modello in memoria alla volta; la scheda Progetto mostra una barra di avanzamento nelle operazioni
  lunghe.

## 1.0.0 — 27/11/2026 (italiano)

Prima versione stabile.

### Funzioni

- **Batch Tag (WD14)**: modelli ConvNeXtV2 / SwinV2 / MOAT (ONNX, CUDA con ripiego su CPU), soglie di confidenza,
  filtri per rating e tag esclusi, numero minimo/massimo di tag, trigger word, prefisso/suffisso, aggiunta in coda o
  sovrascrittura, revisione manuale e **Mass Tag Editor** (tabella delle frequenze, sostituzione/aggiunta/cancellazione
  in blocco).
- **Batch Caption (VLM)**: Florence-2, moondream2 e JoyCaption Beta One (4-bit su CUDA), istruzioni predefinite,
  prefisso, aggiunta in coda/sovrascrittura, trova e sostituisci, tempo stimato. Una caption per riga in ogni `.txt`.
- **Singola Immagine / Estrazione prompt**: trascina, apri o incolla un'immagine e ottieni tag, descrizione o
  entrambi; niente viene scritto su disco, con la cronologia delle ultime 20 analisi.
- Struttura del dataset con `original_dataset/` come fonte di verità (nomi sequenziali in ordine naturale,
  `rename_map.csv`), importazione di archivi, `dataset_tags/` e `dataset_captions/`.
- Interfaccia in 8 lingue (it, en, es, de, fr, pt_BR, zh_CN, ja); installazione per Linux con rilevamento della GPU
  NVIDIA.

### Affidabilità

- Un solo modello in memoria alla volta; lo Stop funziona anche durante i download dei modelli.
- Modelli WD14 verificati con l'hash di Hugging Face; uso senza rete di una cache verificata.
- Modelli VLM fissati a revisioni precise dell'Hub; i download parziali abbandonati vengono cancellati.
- Il testo negli editor non va mai perso: si salva o si chiede prima di scartarlo; `.txt` e `settings.json` scritti in
  modo atomico.
- Chiusura dell'app pulita, senza crash.
