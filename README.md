# Classificazione automatica di articoli di giornale per argomento

Progetto universitario di Machine Learning per valutare **quanto cambia la classificazione tematica usando solo il titolo rispetto al testo completo** (titolo + descrizione) sul dataset pubblico **AG News**.

> Nota: il repository contiene codice eseguibile, risultati esportati, grafici, una scheda fattuale e una scaletta per la presentazione orale (~7 minuti). I file CSV grezzi del dataset **non** sono inclusi nel repository e vengono scaricati localmente tramite script.

## Struttura del progetto

```text
.
├── .gitignore
├── README.md
├── requirements.txt
├── src/
│   ├── __init__.py
│   ├── config.py                  # Costanti, URL AG News, seed (42), parametri TF-IDF e griglie
│   ├── download_data.py           # Download di train.csv e test.csv in data/raw/ con SHA-256
│   ├── data_utils.py              # Caricamento e pulizia deterministica stateless
│   ├── inspect_data.py            # Ispezione struttura, bilanciamento, duplicati, lunghezze e grafici
│   └── run_experiments.py         # Pipeline TF-IDF + CV (solo train) + valutazione test + error analysis
├── data/
│   └── raw/                       # Escluso da git (creato da download_data.py)
├── results/
│   ├── dataset_summary.json       # Statistiche strutturali del dataset
│   ├── environment_info.json      # Versioni librerie, seed, configurazione TF-IDF e griglie
│   ├── cv_results.csv             # Risultati completi di GridSearchCV (5-fold su train)
│   ├── metrics_summary.csv        # Metriche finali sul test set per condizione e modello
│   ├── per_class_metrics.csv      # Precision, recall, F1 e support per classe
│   ├── comparison_title_vs_full.csv # Confronto diretto titolo vs testo completo
│   ├── top_confusions.csv         # Coppie (classe reale -> predetta) più confuse
│   ├── error_transitions.json     # Conteggio errori corretti/regressi tra titolo e testo completo
│   ├── error_analysis_samples.csv # Esempi qualitativi di errori per LinearSVC
│   └── figures/                   # Grafici PNG (distribuzioni, metriche, delta F1, matrici di confusione)
└── docs/
    ├── scheda_risultati_fattuali.md   # Appunti fattuali (base per la relazione personale)
    └── scaletta_presentazione_7min.md # Scaletta per presentazione orale di ~7 minuti
```

## Dataset: AG News

- **Origine**: *AG News* costruito da Xiang Zhang, Junbo Zhao e Yann LeCun (*Character-level Convolutional Networks for Text Classification*, NIPS 2015), derivato da *AG's corpus of news articles* (ComeToMyHead, Antonio Gulli).
- **Licenza / uso**: uso accademico e non commerciale (ricerca e didattica).
- **Classi (4)**: `1: World`, `2: Sports`, `3: Business`, `4: Sci/Tech`.
- **Dimensioni (split ufficiale)**:
  - `train.csv`: 120.000 articoli (30.000 per classe)
  - `test.csv`: 7.600 articoli (1.900 per classe)
- **Campi**: `class_index`, `title`, `description`.

## Requisiti e setup ambiente

Richiede Python 3.10+ (esperimenti eseguiti con Python 3.14.8).

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Esecuzione e riproduzione dei risultati

Eseguire dalla root del repository con `.venv` attivo:

```bash
# 1. Scarica train.csv e test.csv in data/raw/
python -m src.download_data

# 2. Ispeziona il dataset e genera results/dataset_summary.json + grafici esplorativi
python -m src.inspect_data

# 3. Esegue grid search (5-fold CV su train), valutazione su test, error analysis e grafici
python -m src.run_experiments
```

## Interfaccia web dimostrativa (per la presentazione)

È inclusa un'interfaccia locale senza dipendenze aggiuntive (basata su `http.server` della libreria standard Python) che permette di:
- verificare automaticamente dipendenze e dataset (scaricando AG News in automatico se mancante);
- avviare l'allenamento con barra di caricamento/buffering e log in tempo reale (modalità **Veloce/Demo** ~1–1,5 min o **Completa GridSearchCV 5-fold** ~3 min);
- classificare nuovi articoli confrontando in diretta **solo titolo** vs **testo completo** (con esempi rapidi);
- sfogliare tabella metriche e grafici sperimentali.

Per avviarla (con un solo comando che prepara anche `.venv` e `requirements.txt` se mancanti):

```bash
./start_app.sh
```

Oppure manualmente con `.venv` attivo:

```bash
python -m src.app
```

L'app si apre automaticamente su `http://127.0.0.1:8765` (usa `--no-browser` per non aprire il browser). I modelli addestrati vengono salvati localmente in `models/` (esclusa da git via `.gitignore`).

Riproducibilità:
- Seed fissato in `src/config.py`: `RANDOM_SEED = 42`.
- Split ufficiale train/test preservato; nessuna informazione del test set entra in TF-IDF o nella scelta degli iperparametri.
- Tutte le versioni esatte delle librerie utilizzate sono registrate in `requirements.txt` e in `results/environment_info.json`.
- Nota: con `scikit-learn 1.10.0` compare un `FutureWarning` per il parametro `C` di `LogisticRegression` (deprecato in favore di `alpha=1/C`, rimozione prevista in 1.14), senza impatto numerico sui risultati.

## Risultati principali in sintesi (Test set, n = 7.600)

| Modello | Accuracy (Titolo) | F1 Macro (Titolo) | Accuracy (Testo completo) | F1 Macro (Testo completo) | Δ F1 Macro |
| --- | ---: | ---: | ---: | ---: | ---: |
| `MultinomialNB` | 0.8613 | 0.8608 | 0.9012 | 0.9009 | +0.0401 |
| `LogisticRegression` | 0.8789 | 0.8786 | 0.9217 | 0.9216 | +0.0430 |
| `LinearSVC` | 0.8847 | 0.8844 | 0.9251 | 0.9250 | +0.0406 |

Per i dettagli completi per classe, matrici di confusione, analisi degli errori e limiti vedere `docs/scheda_risultati_fattuali.md` e i file in `results/`.
