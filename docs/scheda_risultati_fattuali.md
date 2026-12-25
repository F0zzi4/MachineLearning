# Scheda di risultati fattuali

> Appunti strutturati e numeri verificati dagli esperimenti eseguiti. Da usare come base fattuale per scrivere personalmente la relazione.

## 1. Domanda sperimentale
- Quanto cambia la classificazione automatica per argomento usando **solo il titolo** (`title`) rispetto al **testo completo** (`title + " " + description`)?

## 2. Dataset
- **Nome**: AG News (versione CSV a 4 classi di Xiang Zhang, Junbo Zhao, Yann LeCun, NIPS 2015).
- **Fonte originaria**: *AG's corpus of news articles* (ComeToMyHead, Antonio Gulli, 2004–2005).
- **URL mirror usato per il download**: `https://raw.githubusercontent.com/mhjabreel/CharCnn_Keras/master/data/ag_news_csv/{train,test}.csv`
- **SHA-256 verificati al download**:
  - `train.csv` (29.470.338 byte): `76a0a2d2f92b286371fe4d4044640910a04a803fdd2538e0f3f29a5c6f6b672e`
  - `test.csv` (1.857.427 byte): `521465c2428ed7f02f8d6db6ffdd4b5447c1c701962353eb2c40d548c3c85699`
- **Licenza / condizioni d'uso**: uso accademico/ricerca non commerciale (il corpus originale AG è distribuito per scopi di ricerca; su alcuni repository pubblici la licenza è taggata come "Unknown"/non commerciale).
- **Campi disponibili**: `class_index` (1–4), `title`, `description`.
- **Classi (perfettamente bilanciate)**:
  - `1`: World — train: 30.000, test: 1.900
  - `2`: Sports — train: 30.000, test: 1.900
  - `3`: Business — train: 30.000, test: 1.900
  - `4`: Sci/Tech — train: 30.000, test: 1.900
- **Totale**: 120.000 train, 7.600 test.
- **Controlli di qualità (`results/dataset_summary.json`)**:
  - Valori vuoti (`title` o `description`): 0 nel train, 0 nel test.
  - Duplicati esatti `full_text`: 83 nel train, 0 nel test.
  - Overlap `full_text` unici tra train e test: 4 articoli (~0,05% del test set).
  - Overlap `title` unici tra train e test: 664 titoli (es. titoli generici o aggiornamenti della stessa notizia).
  - Artefatti di formattazione nei raw: 5.243 righe con entità HTML nel train; 13.146 righe con backslash `\` usati come separatori di riga nel train (puliti con `html.unescape` + sostituzione `\` → spazio).
- **Lunghezze medie (parole)**:
  - `title` (train): min 1, mediana 7, media 6,79, 95° pct 10, max 19 (41,76 caratteri medi).
  - `description` (train): min 3, mediana 31, media 31,18, 95° pct 45, max 173 (192,38 caratteri medi).
  - `full_text` (train): min 8, mediana 37, media 37,97, 95° pct 53, max 177 (235,15 caratteri medi).

## 3. Protocollo sperimentale e prevenzione del leakage
- Split ufficiale preservato (`train.csv` / `test.csv`).
- Pulizia testo stateless (indipendente riga per riga).
- `TfidfVectorizer` inserito dentro `sklearn.pipeline.Pipeline` (fit solo sui fold di training).
- **Parametri TF-IDF**:
  - `lowercase=True`, `strip_accents="unicode"`, `sublinear_tf=True`
  - `ngram_range=(1, 2)` (unigrammi + bigrammi)
  - `min_df=2` (esclusione token unici/refusi)
  - `max_features=50000` (vocabolario effettivo: 50.000 in entrambe le condizioni)
- **Validazione e tuning**: `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` eseguito **solo** sul training set.
- **Metrica di selezione**: `f1_macro` (refit finale sull'intero training set con il miglior iperparametro). Il test set non è mai stato usato per scegliere modelli o iperparametri.
- **Seed casuale**: `42`.
- **Ambiente registrato (`results/environment_info.json`)**:
  - Python `3.14.8`, `numpy 2.5.5`, `pandas 3.1.2`, `scikit-learn 1.10.0`, `matplotlib 3.11.2`, `seaborn 0.13.2`.

## 4. Modelli confrontati e griglie iperparametri
1. `MultinomialNB` (baseline): `alpha ∈ {0.1, 0.5, 1.0}`
2. `LogisticRegression` (`solver="lbfgs"`, `max_iter=1000`): `C ∈ {0.5, 1.0, 2.0, 4.0}`
3. `LinearSVC` (`max_iter=2000`): `C ∈ {0.1, 0.25, 0.5, 1.0}`

## 5. Risultati principali (Test set, n = 7.600)

| Condizione | Modello | Migliori iperparametri | CV F1 Macro (media 5-fold) | Test Accuracy | Test Precision Macro | Test Recall Macro | Test F1 Macro | Tempo tuning (s) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `title` | `MultinomialNB` | `alpha=0.5` | 0.8627 | 0.8613 | 0.8607 | 0.8613 | 0.8608 | 5.00 |
| `title` | `LogisticRegression` | `C=2.0` | 0.8728 | 0.8789 | 0.8787 | 0.8789 | 0.8786 | 67.27 |
| `title` | `LinearSVC` | `C=0.25` | 0.8769 | 0.8847 | 0.8845 | 0.8847 | 0.8844 | 10.16 |
| `full_text` | `MultinomialNB` | `alpha=0.1` | 0.9049 | 0.9012 | 0.9011 | 0.9012 | 0.9009 | 15.56 |
| `full_text` | `LogisticRegression` | `C=2.0` | 0.9200 | 0.9217 | 0.9216 | 0.9217 | 0.9216 | 60.74 |
| `full_text` | `LinearSVC` | `C=0.5` | 0.9224 | 0.9251 | 0.9250 | 0.9251 | 0.9250 | 29.59 |

### Guadagno da `title` a `full_text`
- `MultinomialNB`: Accuracy **+3,99 pp**, F1 Macro **+4,01 pp**
- `LogisticRegression`: Accuracy **+4,28 pp**, F1 Macro **+4,30 pp**
- `LinearSVC`: Accuracy **+4,04 pp**, F1 Macro **+4,06 pp**
- Modello migliore in entrambe le condizioni (anche per `cv_f1_macro_mean`): **`LinearSVC`**.

### F1 per classe (Test set, support = 1.900 per classe)

| Classe | NB (title) | NB (full) | LR (title) | LR (full) | SVC (title) | SVC (full) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| World | 0.8639 | 0.9034 | 0.8871 | 0.9230 | 0.8923 | 0.9268 |
| Sports | 0.9133 | 0.9634 | 0.9195 | 0.9687 | 0.9260 | 0.9694 |
| Business | 0.8246 | 0.8606 | 0.8462 | 0.8919 | 0.8533 | 0.8954 |
| Sci/Tech | 0.8415 | 0.8761 | 0.8618 | 0.9028 | 0.8660 | 0.9083 |

### Perché `accuracy` da sola può essere insufficiente se le classi sono sbilanciate
- In AG News le classi sono perfettamente bilanciate (25% ciascuna), quindi `accuracy` e `F1 macro` risultano quasi identiche (differenza ≤ 0,0005).
- In uno scenario reale sbilanciato (es. 90% di articoli `World` e 10% `Sci/Tech`), un classificatore banale che predice sempre la classe maggioritaria ottiene il 90% di accuracy ma F1 = 0 sulle classi rare.
- `Precision`, `Recall` e `F1 macro` pesano equamente ogni classe e rivelano errori sistematici sulle classi meno frequenti.

## 6. Analisi degli errori (`LinearSVC`, modello selezionato via CV)
- **Transizioni titolo → testo completo su 7.600 articoli di test** (`results/error_transitions.json`):
  - Corretti in entrambe le condizioni: **6.574** (86,5%)
  - Corretti solo con `full_text` (errori del titolo risolti): **457** (6,0%)
  - Corretti solo con `title` (regressioni aggiungendo descrizione): **150** (2,0%)
  - Errati in entrambe le condizioni: **419** (5,5%)
- **Coppie più confuse** (`results/top_confusions.csv`):
  - `LinearSVC` (`title`): `Business → Sci/Tech` (161), `Sci/Tech → Business` (141), `World → Business` (90), `World → Sports` (83).
  - `LinearSVC` (`full_text`): `Business → Sci/Tech` (134), `Sci/Tech → Business` (109), `World → Business` (69), `World → Sports` (52).
- La confusione principale in tutti i modelli e condizioni resta **`Business` ↔ `Sci/Tech`** (es. aziende tecnologiche, acquisizioni tech, prodotti IT).
- La classe più separabile è **`Sports`** (F1 = 0,9694 con `LinearSVC` su `full_text`).

## 7. Limiti e possibili sviluppi
- **Limiti del dataset**:
  - Corpus datato (2004–2005), solo in lingua inglese.
  - Presenza di tag di agenzie/fonti nei testi (es. `(Reuters)`, `(AP)`, `(SPACE.com)`) che possono fungere da scorciatoie lessicali per alcune categorie.
  - Presenza di 83 duplicati interni nel train, 4 `full_text` condivisi tra train e test e 664 titoli uguali tra train e test.
  - Entità HTML/artefatti parziali non sempre preceduti da `&` (es. `#36;`).
  - Etichetta singola mutuamente esclusiva anche per notizie naturalmente multi-tema (es. finanza di aziende tech).
- **Limiti dell'approccio**:
  - TF-IDF è una rappresentazione *bag-of-n-grams* priva di comprensione semantica profonda e di ordine globale della frase.
  - Non è stata testata la rimozione delle agenzie stampa né una valutazione su dati temporali più recenti.
- **Possibili sviluppi**:
  - Ablazione rimuovendo i prefissi/suffissi delle agenzie stampa (es. `(Reuters)`).
  - Classificazione multi-etichetta o dataset più recenti/multilingue.
  - Confronto con rappresentazioni dense/contestuali (es. sentence embeddings o fine-tuning di modelli Transformer come DistilBERT) a parità di split.
  - Calibrazione/ispezione dei coefficienti più pesanti per classe per l'interpretabilità.

## 8. File grafici disponibili (`results/figures/`)
- `class_distribution.png` — bilanciamento classi train/test.
- `text_length_distribution.png` — distribuzione parole di titolo vs testo completo.
- `metrics_comparison.png` — accuracy e F1 macro per modello e condizione.
- `per_class_f1_comparison.png` — F1 per classe nelle due condizioni.
- `delta_f1_title_to_full.png` — guadagno Δ F1 (punti percentuali) da titolo a testo completo.
- `confusion_matrices_title.png` — matrici di confusione (solo titolo).
- `confusion_matrices_full_text.png` — matrici di confusione (testo completo).
