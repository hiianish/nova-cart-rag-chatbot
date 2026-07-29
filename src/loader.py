import csv
import json
from pathlib import Path
from typing import Callable, Dict, Iterator, List, Optional

from . import config


class Record(dict):
    """A normalized record prior to chunking: id, text, metadata."""


def _template_orders(row: Dict) -> str:
    return (
        f"Order {row.get('order_id', 'unknown')} placed by "
        f"{row.get('customer_name', row.get('customer', 'a customer'))} "
        f"on {row.get('order_date', row.get('date', 'an unknown date'))}. "
        f"Status: {row.get('status', 'unknown')}. "
        f"Warehouse: {row.get('warehouse_id', 'unknown')}."
    )


def _template_refunds(row: Dict) -> str:
    return (
        f"Refund {row.get('refund_id', 'unknown')} for order "
        f"{row.get('order_id', 'unknown')}: reason "
        f"'{row.get('reason', 'not specified')}', amount "
        f"{row.get('amount', 'unknown')}, issued on "
        f"{row.get('date', row.get('refund_date', 'an unknown date'))}."
    )


def _template_shipment_logs(row: Dict) -> str:
    return (
        f"Shipment {row.get('shipment_id', 'unknown')} for order "
        f"{row.get('order_id', 'unknown')} from warehouse "
        f"{row.get('warehouse_id', 'unknown')}: status "
        f"{row.get('status', 'unknown')} as of "
        f"{row.get('timestamp', row.get('date', 'an unknown time'))}. "
        f"Carrier: {row.get('carrier', 'unknown')}."
    )


def _template_marketing_campaigns(row: Dict) -> str:
    return (
        f"Marketing campaign '{row.get('campaign_name', row.get('name', 'unnamed'))}' "
        f"({row.get('campaign_id', 'unknown')}) ran from "
        f"{row.get('start_date', 'an unknown date')} to "
        f"{row.get('end_date', 'an unknown date')}, targeting "
        f"{row.get('target_segment', row.get('audience', 'a general audience'))}. "
        f"Channel: {row.get('channel', 'unknown')}. "
        f"Result: {row.get('result', row.get('outcome', 'not recorded'))}."
    )


def _template_supplier_quality_reports(row: Dict) -> str:
    return (
        f"Supplier quality report for {row.get('supplier_name', row.get('supplier_id', 'unknown supplier'))}: "
        f"defect rate {row.get('defect_rate', 'unknown')}, "
        f"inspection date {row.get('inspection_date', row.get('date', 'unknown'))}. "
        f"Notes: {row.get('notes', row.get('comments', 'none'))}."
    )


def _template_support_tickets(row: Dict) -> str:
    return (
        f"Support ticket {row.get('ticket_id', 'unknown')} from customer "
        f"{row.get('customer_name', row.get('customer', 'unknown'))}: "
        f"'{row.get('subject', row.get('issue', 'no subject'))}'. "
        f"Details: {row.get('description', row.get('body', 'none'))}. "
        f"Status: {row.get('status', 'unknown')}."
    )


def _template_generic(row: Dict) -> str:
    parts = []

    for k, v in row.items():
        if k is None or v in (None, ""):
            continue

        parts.append(f"{str(k).replace('_', ' ')}: {v}")

    return ". ".join(parts)


_TEMPLATERS = {
    "orders": _template_orders,
    "refunds": _template_refunds,
    "shipment_logs": _template_shipment_logs,
    "marketing_campaigns": _template_marketing_campaigns,
    "supplier_quality_reports": _template_supplier_quality_reports,
    "support_tickets": _template_support_tickets,
}


def _get_templater(path: Path):
    return _TEMPLATERS.get(path.stem.lower(), _template_generic)



def _load_jsonl(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def _load_json(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if isinstance(data, dict):
        data = data.get("records", data.get("data", [data]))

    for row in data:
        yield row


def _load_csv(path: Path):
    with open(path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            yield row


def _load_plaintext(path: Path):
    text = path.read_text(encoding="utf-8").strip()
    if text:
        yield {"text": text}


_STRUCTURED_LOADERS = {
    ".csv": _load_csv,
    ".json": _load_json,
    ".jsonl": _load_jsonl,
}

_PLAINTEXT_LOADERS = {
    ".txt": _load_plaintext,
    ".md": _load_plaintext,
}

_ALL_LOADERS = {**_STRUCTURED_LOADERS, **_PLAINTEXT_LOADERS}


def _extract_metadata(row: Dict, path: Path, is_plaintext: bool) -> Dict:
    meta = {}

    if is_plaintext:
        meta["source_type"] = "document"

    else:
        for k, v in row.items():

            # Ignore invalid keys (fixes Chroma error)
            if k is None:
                continue

            k = str(k).strip()

            if not k:
                continue

            if isinstance(v, str):
                v = v.strip()

            if v in (None, ""):
                continue

            meta[k] = v

        meta["source_type"] = path.stem.lower()

    meta["source_file"] = path.name

    return meta



def load_documents(data_dir: Optional[str] = None) -> List[Record]:

    data_dir = Path(data_dir or config.DATA_DIR)

    if not data_dir.exists():
        raise FileNotFoundError(f"Data directory '{data_dir}' does not exist.")

    files = sorted(
        p
        for p in data_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in _ALL_LOADERS
    )

    if not files:
        raise FileNotFoundError(
            f"No supported files found inside '{data_dir}'."
        )

    records: List[Record] = []

    for path in files:

        suffix = path.suffix.lower()
        is_plaintext = suffix in _PLAINTEXT_LOADERS

        reader = _ALL_LOADERS[suffix]
        templater = None if is_plaintext else _get_templater(path)

        for i, row in enumerate(reader(path)):

            if is_plaintext:
                text = row["text"]
            else:
                text = row.get(config.TEXT_FIELD) or templater(row)

            if not text or not str(text).strip():
                continue

            metadata = _extract_metadata(row, path, is_plaintext)

            records.append(
                Record(
                    id=f"{path.stem}::{i}",
                    text=str(text).strip(),
                    metadata=metadata,
                )
            )

    return records


if __name__ == "__main__":

    docs = load_documents()

    print(f"\nLoaded {len(docs)} records\n")

    for doc in docs:

        for key in doc["metadata"]:

            if not isinstance(key, str):
                print("❌ Invalid metadata key:", repr(key))

        print(doc["metadata"])