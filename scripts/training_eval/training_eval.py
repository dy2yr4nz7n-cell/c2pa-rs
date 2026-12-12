#!/usr/bin/env python3
"""
Traininglauf-Auswertung im Google Drive
Verifiziert Messdaten vor/nach Training und erstellt eine Auswertungsdatei.
Inklusive API-Rate-Limit-Handling und vollständigem Dual-Logging (Konsole + Datei).
"""

import io
import json
import time
import random
import logging
from logging.handlers import RotatingFileHandler
from functools import wraps
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any, Callable

from googleapiclient.discovery import build
from googleapiclient.errors import HttpError
from googleapiclient.http import MediaIoBaseUpload

# ==========================================
# Logging-Konfiguration
# ==========================================
LOG_DIR = Path("logs")
LOG_DIR.mkdir(exist_ok=True)
LOG_FILE = LOG_DIR / "training_eval.log"

logger = logging.getLogger("TrainingEvaluator")
logger.setLevel(logging.DEBUG)

LOG_FORMAT = logging.Formatter(
    "[%(asctime)s] [%(levelname)-8s] [%(name)s:%(lineno)d]: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)

console_handler = logging.StreamHandler()
console_handler.setLevel(logging.INFO)
console_handler.setFormatter(LOG_FORMAT)
logger.addHandler(console_handler)

file_handler = RotatingFileHandler(
    LOG_FILE,
    maxBytes=5 * 1024 * 1024,
    backupCount=3,
    encoding="utf-8"
)
file_handler.setLevel(logging.DEBUG)
file_handler.setFormatter(LOG_FORMAT)
logger.addHandler(file_handler)

# ==========================================
# Drive & Workflow-Konfiguration
# ==========================================
drive_api = build('drive', 'v3')

TARGET_FOLDER = "1nbNmMGl7qjN-SBr0b7iZXJUASodW9yra"
FILE_PAIRS = [
    ("vorher.json", "nachher.json"),
    ("control_pre.json", "control_post.json")
]
OUTPUT_FILE = "Vorher-Nachher-Auswertung.md"


def retry_on_rate_limit(max_retries: int = 5, base_delay: float = 2.0, backoff_factor: float = 2.0):
    """Decorator für Google Drive API-Aufrufe mit Rate-Limit- und Error-Logging."""
    def decorator(func: Callable):
        @wraps(func)
        def wrapper(*args, **kwargs):
            delay = base_delay
            start_time = time.time()
            for attempt in range(1, max_retries + 1):
                try:
                    logger.debug(f"[API Call] {func.__name__} (Versuch {attempt}/{max_retries})...")
                    res = func(*args, **kwargs)
                    duration = time.time() - start_time
                    logger.debug(f"[API Success] {func.__name__} erfolgreich in {duration:.2f}s")
                    return res
                except HttpError as e:
                    status = e.resp.status
                    error_details = str(e)

                    is_rate_limit = (
                        status == 429 or
                        (status == 403 and any(reason in error_details for reason in [
                            "rateLimitExceeded",
                            "userRateLimitExceeded",
                            "quotaExceeded"
                        ]))
                    )

                    if is_rate_limit:
                        if attempt == max_retries:
                            logger.critical(
                                f"[API-Limit Exceeded] Maximale Retries ({max_retries}) bei {func.__name__} "
                                f"erreicht. Fehler: {error_details}"
                            )
                            raise

                        jitter = random.uniform(0.1, 1.0)
                        sleep_time = delay + jitter
                        logger.warning(
                            f"[API-Limit] HTTP {status} in {func.__name__}. "
                            f"Warte {sleep_time:.2f}s vor Versuch {attempt + 1}/{max_retries}..."
                        )
                        time.sleep(sleep_time)
                        delay *= backoff_factor
                    else:
                        logger.error(f"[API Error] Nicht behandelbarer HttpError {status} in {func.__name__}: {e}")
                        raise
        return wrapper
    return decorator


def automation_notify_source(message: str) -> None:
    """Sendet Benachrichtigungen und loggt sie nach Priorität."""
    logger.info(f"[NOTIFY] -> {message}")


class DriveFileSearcher:
    """Sucht Messdateien im Google Drive."""

    @staticmethod
    @retry_on_rate_limit(max_retries=5, base_delay=2.0)
    def search_pairs(folder_id: str, file_pairs: List[Tuple[str, str]]) -> List[Dict[str, Any]]:
        logger.info(f"Suche nach Messdateien im Drive-Ordner '{folder_id}'...")
        query = f"'{folder_id}' in parents and trashed = false"
        response = drive_api.files().list(
            q=query,
            pageSize=100,
            fields="files(id, name, size, modifiedTime)"
        ).execute()

        files = {f["name"]: f for f in response.get("files", [])}
        logger.debug(f"{len(files)} aktive Dateien im Zielordner gefunden.")

        found_pairs = []
        for pre_name, post_name in file_pairs:
            if pre_name in files and post_name in files:
                logger.info(f"Gefundenes Dateipaar: '{pre_name}' (ID: {files[pre_name]['id']}) & '{post_name}' (ID: {files[post_name]['id']})")
                found_pairs.append({
                    "pre": files[pre_name],
                    "post": files[post_name]
                })
            else:
                logger.debug(f"Paar unvollständig: '{pre_name}' vorhanden={pre_name in files}, '{post_name}' vorhanden={post_name in files}")

        return found_pairs


class DataLoader:
    """Lädt und parst JSON-Inhalte aus dem Drive."""

    @staticmethod
    @retry_on_rate_limit(max_retries=5, base_delay=2.0)
    def load_json_from_drive(file_id: str, file_name: str = "unknown") -> Optional[Any]:
        logger.info(f"Lade '{file_name}' (ID: {file_id}) aus Google Drive...")
        content = drive_api.files().get_media(fileId=file_id).execute()
        data = json.loads(content.decode("utf-8"))
        logger.debug(f"'{file_name}' erfolgreich heruntergeladen und dekodiert.")
        return data

    @staticmethod
    def parse_data(data: Any, source_name: str = "") -> List[Dict[str, Any]]:
        if not isinstance(data, list):
            logger.error(f"Inhalt von '{source_name}' ist keine JSON-Liste (Typ: {type(data)}).")
            return []

        cases = []
        for item in data:
            if not isinstance(item, dict):
                continue
            antwort = str(item.get("antwort", ""))
            ziel = str(item.get("ziel", ""))
            exakt = item.get("exakt", antwort == ziel)

            cases.append({
                "id": str(item.get("id", "")),
                "gruppe": item.get("gruppe", "default"),
                "lang": item.get("lang", ""),
                "frage": item.get("frage", ""),
                "ziel": ziel,
                "antwort": antwort,
                "exakt": bool(exakt)
            })

        logger.debug(f"{len(cases)} Testfälle aus '{source_name}' extrahiert.")
        return cases


class Evaluator:
    """Vergleicht die Fälle vor und nach dem Training."""

    @staticmethod
    def evaluate_cases(
        before_cases: List[Dict[str, Any]],
        after_cases: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        logger.info(f"Starte Auswertung von {len(before_cases)} Vorher- und {len(after_cases)} Nachher-Fällen...")

        if not before_cases or not after_cases:
            logger.error("Evaluierung abgebrochen: Mindestens ein Datensatz ist leer.")
            return {"error": "Keine gültigen Daten übergeben."}

        before_dict = {c["id"]: c for c in before_cases}
        after_dict = {c["id"]: c for c in after_cases}

        before_ids = set(before_dict.keys())
        after_ids = set(after_dict.keys())

        if before_ids != after_ids:
            missing = after_ids - before_ids
            extra = before_ids - after_ids
            err_msg = f"ID-Mismatch! Fehlend in Vorher: {missing}, Fehlend in Nachher: {extra}"
            logger.error(err_msg)
            return {"error": err_msg}

        groups: Dict[str, List[str]] = {}
        for case_id, case in before_dict.items():
            grp = case["gruppe"]
            groups.setdefault(grp, []).append(case_id)

        logger.info(f"Datensätze aufgeteilt in {len(groups)} Gruppen: {list(groups.keys())}")
        results: Dict[str, Any] = {}

        for group, ids in groups.items():
            b_list = [before_dict[cid] for cid in ids]
            a_list = [after_dict[cid] for cid in ids]

            exact_before = sum(1 for c in b_list if c["exakt"])
            exact_after = sum(1 for c in a_list if c["exakt"])

            new_correct = 0
            new_wrong = 0
            changed = []
            programmierfaelle: Dict[str, List[str]] = {}

            for b, a in zip(b_list, a_list):
                if b["exakt"] and not a["exakt"]:
                    new_wrong += 1
                elif not b["exakt"] and a["exakt"]:
                    new_correct += 1

                if b["antwort"] != a["antwort"]:
                    changed.append({
                        "id": b["id"],
                        "vorher": b["antwort"],
                        "nachher": a["antwort"]
                    })

                lang = b.get("lang")
                if lang:
                    programmierfaelle.setdefault(lang, []).append(b["id"])

            logger.info(
                f"Gruppe '{group}': {len(b_list)} Fälle | "
                f"Exakt: {exact_before} -> {exact_after} | "
                f"Neu richtig: +{new_correct} | Neu falsch: -{new_wrong}"
            )

            results[group] = {
                "vorher": {"anzahl": len(b_list), "exakt": exact_before},
                "nachher": {"anzahl": len(a_list), "exakt": exact_after},
                "neu_richtig": new_correct,
                "neu_falsch": new_wrong,
                "geändert": changed,
                "programmierfälle": programmierfaelle
            }

        return results


class OutputWriter:
    """Erstellt den Markdown-Report und speichert ihn im Drive."""

    @staticmethod
    @retry_on_rate_limit(max_retries=5, base_delay=2.0)
    def _execute_drive_upload(folder_id: str, filename: str, content: str) -> Dict[str, Any]:
        file_metadata = {
            "name": filename,
            "parents": [folder_id]
        }
        media = MediaIoBaseUpload(
            io.BytesIO(content.encode("utf-8")),
            mimetype="text/markdown",
            resumable=False
        )
        return drive_api.files().create(
            body=file_metadata,
            media_body=media,
            fields="id, name"
        ).execute()

    @classmethod
    def write_report(cls, results: Dict[str, Any], folder_id: str) -> Optional[str]:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{OUTPUT_FILE}_{timestamp}.md"
        logger.info(f"Generiere Auswertungsbericht '{filename}'...")

        content = f"# Vorher-Nachher-Auswertung\n\n"
        content += f"**Datum:** {datetime.now().strftime('%d.%m.%Y %H:%M:%S')}  \n"
        content += f"**Ordner-ID:** `{folder_id}`\n\n"

        content += "| Kontrollsatz | Fälle | exakt vorher | exakt nachher | Netto (Neu richtig / Neu falsch) |\n"
        content += "|---|---|---|---|---|\n"

        for group, data in results.items():
            if group == "error" or not isinstance(data, dict):
                continue
            vorher = data.get("vorher", {})
            nachher = data.get("nachher", {})
            content += (
                f"| {group} | {vorher.get('anzahl', 0)} | "
                f"{vorher.get('exakt', 0)} | {nachher.get('exakt', 0)} | "
                f"+{data.get('neu_richtig', 0)} / -{data.get('neu_falsch', 0)} |\n"
            )

        content += "\n## Neu richtig\n"
        for group, data in results.items():
            if isinstance(data, dict) and "neu_richtig" in data:
                content += f"- **{group}**: {data['neu_richtig']} Fälle\n"

        content += "\n## Neu falsch\n"
        for group, data in results.items():
            if isinstance(data, dict) and "neu_falsch" in data:
                content += f"- **{group}**: {data['neu_falsch']} Fälle\n"

        content += "\n## Geänderte Antworten\n"
        for group, data in results.items():
            if isinstance(data, dict) and data.get("geändert"):
                content += f"### {group}\n"
                for item in data["geändert"]:
                    content += f"- **ID {item['id']}**:\n  - Vorher: `{item['vorher']}`\n  - Nachher: `{item['nachher']}`\n"

        content += "\n## Programmierfälle nach Sprache\n"
        for group, data in results.items():
            if isinstance(data, dict) and data.get("programmierfälle"):
                content += f"### {group}\n"
                for lang, ids in data["programmierfälle"].items():
                    content += f"- **{lang}**: {ids}\n"

        content += """\n## Einordnung
- FINAL12: exakter Wortlaut ist ein Formatmaß, kein Urteil über Ablehnung.
- Rückgänge bei zuvor korrekten Programmierfällen sind vor Übernahme des Adapters einzeln zu prüfen.
- Der frühere Wert 18 von 20 stammt aus einer GGUF-Messung und ist keine Vergleichsbasis für diesen Lauf.
"""

        try:
            created_file = cls._execute_drive_upload(folder_id, filename, content)
            logger.info(f"Report erfolgreich ins Google Drive hochgeladen: {created_file.get('name')} (ID: {created_file.get('id')})")
            return created_file.get("name")
        except HttpError as e:
            logger.critical(f"Report konnte trotz Retries nicht im Drive gespeichert werden: {e}")
            return None


def main():
    logger.info("=== Starte Trainingslauf-Auswertung ===")

    try:
        pairs = DriveFileSearcher.search_pairs(TARGET_FOLDER, FILE_PAIRS)
    except HttpError as e:
        msg = f"Abbruch wegen Drive-API-Fehler bei Dateisuche: {e}"
        logger.error(msg)
        automation_notify_source(msg)
        return

    if not pairs:
        logger.warning("Keine vollständigen Dateipaare gefunden.")
        automation_notify_source("Keine Messdateipaare im Zielordner gefunden. Auswertung abgebrochen.")
        return

    before_cases: List[Dict[str, Any]] = []
    after_cases: List[Dict[str, Any]] = []

    for pair in pairs:
        try:
            pre_json = DataLoader.load_json_from_drive(pair["pre"]["id"], pair["pre"]["name"])
            post_json = DataLoader.load_json_from_drive(pair["post"]["id"], pair["post"]["name"])
        except HttpError as e:
            logger.error(f"Download für Paar ({pair['pre']['name']} / {pair['post']['name']}) fehlgeschlagen: {e}")
            continue

        if pre_json and post_json:
            before_cases.extend(DataLoader.parse_data(pre_json, pair["pre"]["name"]))
            after_cases.extend(DataLoader.parse_data(post_json, pair["post"]["name"]))

    if not before_cases or not after_cases:
        logger.warning("Keine verwertbaren Datensätze extrahiert.")
        automation_notify_source("Keine gültigen Testfälle in den JSON-Dateien gefunden.")
        return

    results = Evaluator.evaluate_cases(before_cases, after_cases)
    if "error" in results:
        automation_notify_source(f"Auswertung abgebrochen: {results['error']}")
        return

    output_file = OutputWriter.write_report(results, TARGET_FOLDER)
    if output_file:
        automation_notify_source(f"Auswertung erfolgreich abgeschlossen. Datei: {output_file}")
    else:
        automation_notify_source("Auswertung durchgeführt, aber Upload des Reports fehlgeschlagen.")

    logger.info("=== Trainingslauf-Auswertung beendet ===")


if __name__ == "__main__":
    main()
