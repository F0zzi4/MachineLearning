# Scaletta presentazione orale (~7 minuti)

**Titolo**: Classificazione automatica di articoli di giornale per argomento  
**Tempo totale indicativo**: 6:45 – 7:00 minuti (6 blocchi + chiusura)

---

### 1. Contesto e domanda sperimentale (0:00 – 0:45)
- **Slide suggerita**: Titolo + domanda sperimentale in evidenza.
- **Punti da esporre**:
  - Obiettivo: assegnare articoli di giornale a una delle 4 categorie tematiche usando solo testo.
  - Domanda sperimentale: *quanto cambia la classificazione usando solo il titolo rispetto a titolo + descrizione?*
  - Perché è interessante: in scenari reali (notifiche, anteprime, RSS) spesso si dispone solo del titolo, più breve ma meno informativo.

### 2. Dataset AG News e controlli qualità (0:45 – 1:45)
- **Grafici da mostrare**: `class_distribution.png`, `text_length_distribution.png`.
- **Punti da esporre**:
  - AG News (Zhang et al., 2015, uso accademico/non commerciale): 120.000 train, 7.600 test, 4 classi bilanciate (`World`, `Sports`, `Business`, `Sci/Tech`).
  - Lunghezza: titolo mediana 7 parole (media 6,79) vs testo completo mediana 37 parole (media 37,97).
  - Controlli svolti: 0 campi vuoti, pulizia di backslash e entità HTML, rilevati 83 duplicati nel train, 4 `full_text` sovrapposti tra train/test e 664 titoli ripetuti.

### 3. Protocollo sperimentale e modelli (1:45 – 3:00)
- **Slide suggerita**: Schema della pipeline senza leakage.
- **Punti da esporre**:
  - Split ufficiale preservato; preprocessing stateless.
  - Rappresentazione TF-IDF dentro `Pipeline` (fit solo sul train): unigrammi + bigrammi `(1, 2)`, `min_df=2`, `max_features=50000`, `sublinear_tf=True`.
  - Tre classificatori: `MultinomialNB` (baseline), `LogisticRegression`, `LinearSVC`.
  - Scelta iperparametri con `GridSearchCV` + `StratifiedKFold(5)` **solo sul training set**, criterio `f1_macro`, seed `42`. Test set usato solo per la valutazione finale.

### 4. Risultati principali: titolo vs testo completo (3:00 – 4:30)
- **Grafici da mostrare**: `metrics_comparison.png`, `delta_f1_title_to_full.png`.
- **Punti da esporre**:
  - `MultinomialNB`: F1 macro da 0.8608 → 0.9009 (+4,01 pp).
  - `LogisticRegression`: F1 macro da 0.8786 → 0.9216 (+4,30 pp).
  - `LinearSVC` (migliore): F1 macro da 0.8844 → 0.9250 (+4,06 pp); accuracy da 0.8847 → 0.9251.
  - Nota metodologica: qui `accuracy` ≈ `F1 macro` perché le classi sono bilanciate, ma su classi sbilanciate l'accuracy nasconde errori sulle classi rare.

### 5. Risultati per classe e analisi degli errori (4:30 – 5:45)
- **Grafici da mostrare**: `per_class_f1_comparison.png`, `confusion_matrices_full_text.png` (e cenno a `confusion_matrices_title.png`).
- **Punti da esporre**:
  - Classe più facile: `Sports` (F1 = 0.9694 su `full_text`).
  - Errore dominante in tutte le condizioni: confusione bidirezionale **`Business` ↔ `Sci/Tech`** (134 + 109 errori con `LinearSVC` su `full_text`, contro 161 + 141 con solo titolo).
  - Effetto netto della descrizione su `LinearSVC`: 457 errori del titolo corretti, 150 regressioni, 419 errori persistenti su 7.600 test.

### 6. Limiti, riproducibilità e possibili sviluppi (5:45 – 7:00)
- **Slide suggerita**: Punti chiave e link al repository GitHub.
- **Punti da esporre**:
  - Limiti: dataset del 2004–2005 solo inglese, presenza di tag agenzie stampa (`(Reuters)`, `(AP)`, `(SPACE.com)`), rappresentazione TF-IDF solo lessicale, etichette singole anche su articoli ibridi.
  - Sviluppi futuri: test senza tag agenzie, dataset più recenti/multilingue, confronto con embeddings o Transformer (es. DistilBERT).
  - Riproducibilità: codice modulare su GitHub, `requirements.txt`, `RANDOM_SEED=42`, 3 comandi (`download_data` → `inspect_data` → `run_experiments`).
