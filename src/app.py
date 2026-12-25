"""Simple local web interface for the AG News Topic Classification project.

Run with:
    python -m src.app

No extra dependencies required beyond requirements.txt (uses Python's stdlib
ThreadingHTTPServer).
"""

from __future__ import annotations

import argparse
import csv
import json
import mimetypes
import sys
import threading
import time
import webbrowser
from datetime import datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src.config import (
    AG_NEWS_URLS,
    CLASS_NAMES,
    FIGURES_DIR,
    LABEL_NAMES,
    LABEL_ORDER,
    PROJECT_ROOT,
    RANDOM_SEED,
    RESULTS_DIR,
    TEST_CSV,
    TFIDF_PARAMS,
    TRAIN_CSV,
)
from src.data_utils import clean_text, load_dataset
from src.download_data import download_file

STATIC_DIR = Path(__file__).resolve().parent / "static"
MODELS_DIR = PROJECT_ROOT / "models"

MODEL_NAMES = ["LinearSVC", "LogisticRegression", "MultinomialNB"]
CONDITIONS = ["title", "full_text"]

# Default fast hyperparameters (from prior 5-fold CV results in results/metrics_summary.csv)
FAST_PARAMS = {
    ("title", "MultinomialNB"): {"alpha": 0.5},
    ("title", "LogisticRegression"): {"C": 2.0},
    ("title", "LinearSVC"): {"C": 0.25},
    ("full_text", "MultinomialNB"): {"alpha": 0.1},
    ("full_text", "LogisticRegression"): {"C": 2.0},
    ("full_text", "LinearSVC"): {"C": 0.5},
}

_STATE_LOCK = threading.Lock()
_MODEL_CACHE: dict[tuple[str, str], object] = {}
_JOB_STATE: dict = {
    "status": "idle",  # idle | running | done | error
    "task": None,      # download | train_fast | train_full
    "progress": 0,
    "step": "Pronto",
    "logs": [],
    "error": None,
    "updated_at": None,
}


def _now_str() -> str:
    return datetime.now().strftime("%H:%M:%S")


def _update_job(**kwargs) -> None:
    with _STATE_LOCK:
        if "log" in kwargs:
            msg = kwargs.pop("log")
            _JOB_STATE["logs"].append(f"[{_now_str()}] {msg}")
            if len(_JOB_STATE["logs"]) > 80:
                _JOB_STATE["logs"] = _JOB_STATE["logs"][-80:]
        _JOB_STATE.update(kwargs)
        _JOB_STATE["updated_at"] = _now_str()


def _job_snapshot() -> dict:
    with _STATE_LOCK:
        return {
            **_JOB_STATE,
            "logs": list(_JOB_STATE["logs"]),
        }


def _model_path(condition: str, model_name: str) -> Path:
    return MODELS_DIR / f"{condition}_{model_name}.joblib"


def _models_ready() -> dict[str, bool]:
    out = {}
    for cond in CONDITIONS:
        for name in MODEL_NAMES:
            out[f"{cond}_{name}"] = _model_path(cond, name).exists()
    return out


def _all_models_ready() -> bool:
    return all(_models_ready().values())


def _dataset_status() -> dict:
    train_ok = TRAIN_CSV.exists() and TRAIN_CSV.stat().st_size > 0
    test_ok = TEST_CSV.exists() and TEST_CSV.stat().st_size > 0
    return {
        "ready": train_ok and test_ok,
        "train_exists": train_ok,
        "train_bytes": TRAIN_CSV.stat().st_size if train_ok else 0,
        "test_exists": test_ok,
        "test_bytes": TEST_CSV.stat().st_size if test_ok else 0,
    }


def _packages_status() -> list[dict]:
    specs = ["numpy", "pandas", "sklearn", "matplotlib", "seaborn", "requests", "joblib"]
    result = []
    for mod in specs:
        try:
            m = __import__(mod)
            result.append({"name": mod, "installed": True, "version": getattr(m, "__version__", "ok")})
        except ImportError:
            result.append({"name": mod, "installed": False, "version": None})
    return result


def _read_csv_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _read_json(path: Path) -> dict | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _get_results_payload() -> dict:
    figures = []
    if FIGURES_DIR.exists():
        for p in sorted(FIGURES_DIR.glob("*.png")):
            figures.append(p.name)
    return {
        "metrics_summary": _read_csv_rows(RESULTS_DIR / "metrics_summary.csv"),
        "comparison": _read_csv_rows(RESULTS_DIR / "comparison_title_vs_full.csv"),
        "per_class": _read_csv_rows(RESULTS_DIR / "per_class_metrics.csv"),
        "dataset_summary": _read_json(RESULTS_DIR / "dataset_summary.json"),
        "error_transitions": _read_json(RESULTS_DIR / "error_transitions.json"),
        "figures": figures,
    }


def _start_download_job() -> tuple[bool, str]:
    with _STATE_LOCK:
        if _JOB_STATE["status"] == "running":
            return False, "Un'altra operazione è già in corso."
        _JOB_STATE["status"] = "running"
        _JOB_STATE["task"] = "download"
        _JOB_STATE["progress"] = 5
        _JOB_STATE["step"] = "Avvio download dataset AG News..."
        _JOB_STATE["logs"] = [f"[{_now_str()}] Avvio download AG News"]
        _JOB_STATE["error"] = None

    def worker() -> None:
        try:
            items = list(AG_NEWS_URLS.items())
            for idx, (split, (url, dest)) in enumerate(items, start=1):
                _update_job(
                    progress=int(idx / (len(items) + 1) * 100),
                    step=f"Download {dest.name}...",
                    log=f"Controllo/download {split}: {dest.name}",
                )
                download_file(url, dest, force=False)
                _update_job(log=f"{dest.name} pronto ({dest.stat().st_size:,} byte).")

            _update_job(
                progress=85,
                step="Ispezione rapida del dataset...",
                log="Avvio ispezione dataset (src.inspect_data).",
            )
            from src.inspect_data import inspect_dataset

            inspect_dataset()
            _update_job(
                status="done",
                progress=100,
                step="Dataset AG News scaricato e pronto.",
                log="Download e ispezione completati.",
            )
        except Exception as exc:
            _update_job(
                status="error",
                step=f"Errore durante il download: {exc}",
                error=str(exc),
                log=f"ERRORE: {exc}",
            )

    threading.Thread(target=worker, daemon=True).start()
    return True, "Download avviato."


def _build_fast_estimator(condition: str, model_name: str):
    params = FAST_PARAMS[(condition, model_name)]
    if model_name == "MultinomialNB":
        return MultinomialNB(alpha=params["alpha"])
    if model_name == "LogisticRegression":
        return LogisticRegression(
            C=params["C"],
            solver="lbfgs",
            max_iter=1000,
            random_state=RANDOM_SEED,
        )
    if model_name == "LinearSVC":
        return LinearSVC(
            C=params["C"],
            max_iter=2000,
            random_state=RANDOM_SEED,
        )
    raise ValueError(f"Unknown model: {model_name}")


def _save_fast_results(metrics_rows: list[dict], comp_rows: list[dict]) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    # Write metrics_summary.csv only if missing, or update with live fast run metrics
    fieldnames = [
        "condition",
        "model",
        "best_params",
        "vocab_size",
        "cv_f1_macro_mean",
        "test_accuracy",
        "test_precision_macro",
        "test_recall_macro",
        "test_f1_macro",
        "fit_tune_seconds",
    ]
    with (RESULTS_DIR / "metrics_summary.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(metrics_rows)

    comp_fields = [
        "model",
        "title_accuracy",
        "full_text_accuracy",
        "delta_accuracy",
        "title_f1_macro",
        "full_text_f1_macro",
        "delta_f1_macro",
        "title_best_params",
        "full_text_best_params",
    ]
    with (RESULTS_DIR / "comparison_title_vs_full.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=comp_fields)
        writer.writeheader()
        writer.writerows(comp_rows)


def _start_train_job(mode: str) -> tuple[bool, str]:
    if mode not in ("fast", "full"):
        return False, "Modalità di allenamento non valida."
    if not _dataset_status()["ready"]:
        return False, "Dataset non presente. Scarica prima AG News."

    with _STATE_LOCK:
        if _JOB_STATE["status"] == "running":
            return False, "Un'altra operazione è già in corso."
        _JOB_STATE["status"] = "running"
        _JOB_STATE["task"] = f"train_{mode}"
        _JOB_STATE["progress"] = 5
        _JOB_STATE["step"] = "Avvio allenamento modelli..."
        _JOB_STATE["logs"] = [f"[{_now_str()}] Avvio allenamento in modalità: {mode}"]
        _JOB_STATE["error"] = None

    def worker() -> None:
        try:
            MODELS_DIR.mkdir(parents=True, exist_ok=True)
            _update_job(progress=10, step="Caricamento AG News (120.000 train / 7.600 test)...", log="Caricamento CSV...")
            train_df, test_df = load_dataset()
            y_train = train_df["class_index"].to_numpy()
            y_test = test_df["class_index"].to_numpy()

            # Read any existing CV scores so fast mode preserves them if available
            existing_cv = {}
            for row in _read_csv_rows(RESULTS_DIR / "metrics_summary.csv"):
                existing_cv[(row["condition"], row["model"])] = row.get("cv_f1_macro_mean", "")

            total_steps = len(CONDITIONS) * len(MODEL_NAMES)
            done = 0
            metrics_rows = []
            lookup = {}

            if mode == "full":
                from sklearn.model_selection import GridSearchCV, StratifiedKFold
                from src.config import CV_SPLITS, PARAM_GRIDS

                cv = StratifiedKFold(n_splits=CV_SPLITS, shuffle=True, random_state=RANDOM_SEED)

            for cond in CONDITIONS:
                cond_label = "solo titolo" if cond == "title" else "testo completo"
                X_train = train_df[cond].to_numpy()
                X_test = test_df[cond].to_numpy()

                for model_name in MODEL_NAMES:
                    pct = 12 + int((done / total_steps) * 82)
                    _update_job(
                        progress=pct,
                        step=f"Addestramento {model_name} ({cond_label})...",
                        log=f"Training {model_name} su '{cond}' ({mode})...",
                    )
                    t0 = time.perf_counter()

                    if mode == "fast":
                        est = _build_fast_estimator(cond, model_name)
                        pipe = Pipeline([("tfidf", TfidfVectorizer(**TFIDF_PARAMS)), ("clf", est)])
                        pipe.fit(X_train, y_train)
                        best_params = {f"clf__{k}": v for k, v in FAST_PARAMS[(cond, model_name)].items()}
                        cv_score = existing_cv.get((cond, model_name), "")
                    else:
                        est_map = {
                            "MultinomialNB": MultinomialNB(),
                            "LogisticRegression": LogisticRegression(
                                solver="lbfgs", max_iter=1000, random_state=RANDOM_SEED
                            ),
                            "LinearSVC": LinearSVC(max_iter=2000, random_state=RANDOM_SEED),
                        }
                        base_pipe = Pipeline(
                            [("tfidf", TfidfVectorizer(**TFIDF_PARAMS)), ("clf", est_map[model_name])]
                        )
                        search = GridSearchCV(
                            estimator=base_pipe,
                            param_grid=PARAM_GRIDS[model_name],
                            scoring="f1_macro",
                            cv=cv,
                            n_jobs=-1,
                            refit=True,
                        )
                        search.fit(X_train, y_train)
                        pipe = search.best_estimator_
                        best_params = search.best_params_
                        cv_score = round(float(search.best_score_), 6)

                    elapsed = time.perf_counter() - t0
                    y_pred = pipe.predict(X_test)
                    acc = float(accuracy_score(y_test, y_pred))
                    prec_m = float(precision_score(y_test, y_pred, average="macro"))
                    rec_m = float(recall_score(y_test, y_pred, average="macro"))
                    f1_m = float(f1_score(y_test, y_pred, average="macro"))
                    vocab_size = len(pipe.named_steps["tfidf"].vocabulary_)

                    joblib.dump(pipe, _model_path(cond, model_name))
                    with _STATE_LOCK:
                        _MODEL_CACHE[(cond, model_name)] = pipe

                    row = {
                        "condition": cond,
                        "model": model_name,
                        "best_params": json.dumps(best_params),
                        "vocab_size": int(vocab_size),
                        "cv_f1_macro_mean": cv_score,
                        "test_accuracy": round(acc, 6),
                        "test_precision_macro": round(prec_m, 6),
                        "test_recall_macro": round(rec_m, 6),
                        "test_f1_macro": round(f1_m, 6),
                        "fit_tune_seconds": round(elapsed, 2),
                    }
                    metrics_rows.append(row)
                    lookup[(cond, model_name)] = row
                    done += 1
                    _update_job(
                        log=f"Completato {model_name} ({cond}): Acc={acc:.4f}, F1m={f1_m:.4f} in {elapsed:.1f}s"
                    )

            comp_rows = []
            for model_name in MODEL_NAMES:
                t_row = lookup[("title", model_name)]
                f_row = lookup[("full_text", model_name)]
                comp_rows.append(
                    {
                        "model": model_name,
                        "title_accuracy": t_row["test_accuracy"],
                        "full_text_accuracy": f_row["test_accuracy"],
                        "delta_accuracy": round(float(f_row["test_accuracy"] - t_row["test_accuracy"]), 6),
                        "title_f1_macro": t_row["test_f1_macro"],
                        "full_text_f1_macro": f_row["test_f1_macro"],
                        "delta_f1_macro": round(float(f_row["test_f1_macro"] - t_row["test_f1_macro"]), 6),
                        "title_best_params": t_row["best_params"],
                        "full_text_best_params": f_row["best_params"],
                    }
                )
            _save_fast_results(metrics_rows, comp_rows)

            if mode == "full":
                _update_job(progress=96, step="Aggiornamento grafici e metriche per classe...", log="Rigenero grafici completi...")
                # Re-run run_experiments figures helper? Simply inform user full CSVs & models are updated.
                from src.run_experiments import (
                    analyze_errors,
                    plot_confusion_matrices,
                    plot_delta_f1,
                    plot_metrics_comparison,
                    plot_per_class_f1,
                )
                import pandas as pd
                from sklearn.metrics import classification_report, confusion_matrix

                cms = {c: {} for c in CONDITIONS}
                preds = {}
                per_class_rows = []
                for cond in CONDITIONS:
                    X_test = test_df[cond].to_numpy()
                    for model_name in MODEL_NAMES:
                        p = _MODEL_CACHE[(cond, model_name)]
                        yp = p.predict(X_test)
                        preds[(cond, model_name)] = yp
                        cms[cond][model_name] = confusion_matrix(y_test, yp, labels=LABEL_ORDER)
                        rep = classification_report(
                            y_test, yp, labels=LABEL_ORDER, target_names=LABEL_NAMES, output_dict=True, zero_division=0
                        )
                        for lname in LABEL_NAMES:
                            r = rep[lname]
                            per_class_rows.append(
                                {
                                    "condition": cond,
                                    "model": model_name,
                                    "label_name": lname,
                                    "precision": round(float(r["precision"]), 6),
                                    "recall": round(float(r["recall"]), 6),
                                    "f1": round(float(r["f1-score"]), 6),
                                    "support": int(r["support"]),
                                }
                            )
                metrics_df = pd.DataFrame(metrics_rows)
                per_class_df = pd.DataFrame(per_class_rows)
                per_class_df.to_csv(RESULTS_DIR / "per_class_metrics.csv", index=False)
                analyze_errors(test_df, preds, "LinearSVC")
                plot_confusion_matrices(cms["title"], "Solo titolo", "confusion_matrices_title.png")
                plot_confusion_matrices(cms["full_text"], "Testo completo (titolo + descrizione)", "confusion_matrices_full_text.png")
                plot_metrics_comparison(metrics_df)
                plot_per_class_f1(per_class_df)
                plot_delta_f1(per_class_df, metrics_df)

            _update_job(
                status="done",
                progress=100,
                step="Allenamento completato! Ora puoi classificare nuovi articoli.",
                log="Tutti e 6 i modelli sono stati salvati in models/ e sono pronti all'uso.",
            )
        except Exception as exc:
            _update_job(
                status="error",
                step=f"Errore durante l'allenamento: {exc}",
                error=str(exc),
                log=f"ERRORE: {exc}",
            )

    threading.Thread(target=worker, daemon=True).start()
    return True, "Allenamento avviato."


def _load_model(condition: str, model_name: str):
    key = (condition, model_name)
    with _STATE_LOCK:
        if key in _MODEL_CACHE:
            return _MODEL_CACHE[key]
    path = _model_path(condition, model_name)
    if not path.exists():
        raise FileNotFoundError(
            f"Modello non ancora allenato ({condition}/{model_name}). Premi 'Allena modelli'."
        )
    pipe = joblib.load(path)
    with _STATE_LOCK:
        _MODEL_CACHE[key] = pipe
    return pipe


def _predict_single(pipe, text: str) -> dict:
    import pandas as pd

    cleaned = clean_text(pd.Series([text])).iloc[0]
    pred_idx = int(pipe.predict([cleaned])[0])
    pred_label = CLASS_NAMES[pred_idx]

    clf = pipe.named_steps["clf"]
    score_type = "probability"
    if hasattr(clf, "predict_proba"):
        probs = pipe.predict_proba([cleaned])[0]
        scores = {CLASS_NAMES[int(c)]: float(p) for c, p in zip(clf.classes_, probs)}
    else:
        raw = pipe.decision_function([cleaned])[0]
        # Softmax over LinearSVC margins for intuitive visual comparison (not calibrated probability)
        exps = np.exp(raw - np.max(raw))
        soft = exps / exps.sum()
        scores = {CLASS_NAMES[int(c)]: float(p) for c, p in zip(clf.classes_, soft)}
        score_type = "softmax_margin"

    ordered = [
        {"label": name, "score": round(scores.get(name, 0.0), 4)}
        for name in LABEL_NAMES
    ]
    ordered.sort(key=lambda x: x["score"], reverse=True)
    return {
        "predicted_class": pred_label,
        "cleaned_text": cleaned,
        "score_type": score_type,
        "scores": ordered,
    }


class AppHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args) -> None:
        # Keep console clean
        pass

    def _send_json(self, payload: dict, status: int = HTTPStatus.OK) -> None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _send_file(self, path: Path) -> None:
        if not path.exists() or not path.is_file():
            self.send_error(HTTPStatus.NOT_FOUND, "File non trovato")
            return
        mime, _ = mimetypes.guess_type(str(path))
        content = path.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", f"{mime or 'application/octet-stream'}")
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(content)

    def _read_json_body(self) -> dict:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0:
            return {}
        raw = self.rfile.read(length).decode("utf-8")
        return json.loads(raw)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path

        if path == "/":
            return self._send_file(STATIC_DIR / "index.html")
        if path.startswith("/static/"):
            rel = path.removeprefix("/static/")
            target = (STATIC_DIR / rel).resolve()
            if STATIC_DIR.resolve() not in target.parents:
                self.send_error(HTTPStatus.FORBIDDEN)
                return
            return self._send_file(target)
        if path.startswith("/figures/"):
            rel = path.removeprefix("/figures/")
            target = (FIGURES_DIR / rel).resolve()
            if FIGURES_DIR.resolve() not in target.parents:
                self.send_error(HTTPStatus.FORBIDDEN)
                return
            return self._send_file(target)
        if path == "/api/status":
            return self._send_json(
                {
                    "packages": _packages_status(),
                    "dataset": _dataset_status(),
                    "models": _models_ready(),
                    "models_all_ready": _all_models_ready(),
                    "available_models": MODEL_NAMES,
                    "job": _job_snapshot(),
                }
            )
        if path == "/api/results":
            return self._send_json(_get_results_payload())

        self.send_error(HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path

        if path == "/api/download":
            ok, msg = _start_download_job()
            return self._send_json(
                {"ok": ok, "message": msg, "job": _job_snapshot()},
                status=HTTPStatus.ACCEPTED if ok else HTTPStatus.CONFLICT,
            )

        if path == "/api/train":
            try:
                body = self._read_json_body()
            except json.JSONDecodeError:
                return self._send_json({"ok": False, "message": "JSON non valido."}, HTTPStatus.BAD_REQUEST)
            mode = str(body.get("mode", "fast"))
            ok, msg = _start_train_job(mode)
            return self._send_json(
                {"ok": ok, "message": msg, "job": _job_snapshot()},
                status=HTTPStatus.ACCEPTED if ok else HTTPStatus.CONFLICT,
            )

        if path == "/api/predict":
            try:
                body = self._read_json_body()
            except json.JSONDecodeError:
                return self._send_json({"ok": False, "message": "JSON non valido."}, HTTPStatus.BAD_REQUEST)

            title = str(body.get("title", "")).strip()
            description = str(body.get("description", "")).strip()
            model_name = str(body.get("model", "LinearSVC"))

            if not title:
                return self._send_json(
                    {"ok": False, "message": "Inserisci almeno un titolo da classificare."},
                    HTTPStatus.BAD_REQUEST,
                )
            if model_name not in MODEL_NAMES:
                return self._send_json(
                    {"ok": False, "message": f"Modello non valido: {model_name}."},
                    HTTPStatus.BAD_REQUEST,
                )
            try:
                pipe_title = _load_model("title", model_name)
                pred_title = _predict_single(pipe_title, title)
                pred_full = None
                changed = False
                if description:
                    pipe_full = _load_model("full_text", model_name)
                    pred_full = _predict_single(pipe_full, f"{title} {description}")
                    changed = pred_full["predicted_class"] != pred_title["predicted_class"]
                return self._send_json(
                    {
                        "ok": True,
                        "model": model_name,
                        "title_prediction": pred_title,
                        "full_text_prediction": pred_full,
                        "prediction_changed": changed,
                    }
                )
            except FileNotFoundError as exc:
                return self._send_json({"ok": False, "message": str(exc)}, HTTPStatus.BAD_REQUEST)
            except Exception as exc:
                return self._send_json({"ok": False, "message": f"Errore predizione: {exc}"}, HTTPStatus.INTERNAL_SERVER_ERROR)

        self.send_error(HTTPStatus.NOT_FOUND)


def main() -> int:
    parser = argparse.ArgumentParser(description="Launch the AG News ML demo web app.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true", help="Do not auto-open browser.")
    args = parser.parse_args()

    url = f"http://{args.host}:{args.port}"
    server = ThreadingHTTPServer((args.host, args.port), AppHandler)
    print(f"AG News Demo App in esecuzione su: {url}")
    print("Premi Ctrl+C per chiudere il server.")

    if not args.no_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nServer fermato.")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
