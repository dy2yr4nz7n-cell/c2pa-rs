# Training-Evaluation

Vergleicht Messdaten vor und nach einem Training (LoRA-Adapter) und schreibt einen Markdown-Bericht ins Google Drive.

## Ablauf
1. Sucht im Drive-Zielordner die Dateipaare `vorher.json`/`nachher.json` und `control_pre.json`/`control_post.json`.
2. Laedt die JSON-Listen und parst die Testfaelle (`id`, `gruppe`, `lang`, `frage`, `ziel`, `antwort`, `exakt`).
3. Vergleicht je Gruppe: exakte Treffer vorher/nachher, neu richtig, neu falsch, geaenderte Antworten, Programmierfaelle nach Sprache.
4. Laedt den Bericht `Vorher-Nachher-Auswertung.md_<Zeitstempel>.md` in den Zielordner hoch.

## Architektur
- `DriveFileSearcher`: findet Dateipaare im Ordner.
- `DataLoader`: laedt und parst JSON.
- `Evaluator`: berechnet die Vorher-Nachher-Kennzahlen; bricht bei ID-Abweichungen ab.
- `OutputWriter`: erzeugt den Bericht und laedt ihn hoch.
- `retry_on_rate_limit`: Retry mit exponentiellem Backoff und Jitter bei HTTP 429 und Quota-Fehlern (403).
- Logging: Konsole (INFO) und `logs/training_eval.log` (DEBUG, rotierend, 5 MB, 3 Backups).

## Voraussetzungen
- Python 3.10+
- `pip install google-api-python-client google-auth`
- Google-Anmeldung per Application Default Credentials (in CI: Secret `GCP_SA_KEY`).

## Ausfuehren
```bash
python scripts/training_eval/training_eval.py
```

## Tests
```bash
python -m unittest discover -s scripts/training_eval -p "test_*.py"
```

## CI
- `.github/workflows/training-eval-ci.yml`: Tests bei Aenderungen an den Skripten.
- `.github/workflows/training-eval-run.yml`: manuell (Run workflow) oder taeglich per Cron; sichert Logs als Artifact.
