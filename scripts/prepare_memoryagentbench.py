"""Prepare primary MemoryAgentBench contexts as ordered, local chunk groups.

This reproduces the upstream sentence-boundary chunking algorithm for EventQA
and FactConsolidation. Output contains benchmark text and must stay local under
the git-ignored data/ directory; never upload or commit it.
"""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.ltm.secure_io import (
    open_private_read, read_private_bytes, sha256_private_file,
    validate_distinct_output_paths,
    write_private_text, write_private_text_chunks,
)

PRIMARY_PREFIXES = ("eventqa_", "factconsolidation_")
QUESTION_METADATA_FIELDS = (
    "qa_pair_ids", "question_ids", "question_dates",
    "question_types", "previous_events",
)
def sha256_file(path):
    return sha256_private_file(path, "prepared dataset input")[0]


def load_export_manifest(path, source_path, split, source_digest=None, manifest_payload=None):
    manifest_path = Path(path)
    try:
        payload = (
            read_private_bytes(manifest_path, "export manifest")
            if manifest_payload is None else manifest_payload
        )
        manifest = json.loads(payload.decode("utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"export manifest is unreadable: {manifest_path}") from exc
    if (not isinstance(manifest, dict)
            or isinstance(manifest.get("schema_version"), bool)
            or not isinstance(manifest.get("schema_version"), int)
            or manifest.get("schema_version") != 1):
        raise ValueError("export manifest has an unsupported schema")
    if manifest.get("artifact_type") != "memoryagentbench-export":
        raise ValueError("export manifest has an invalid artifact type")
    if manifest.get("split") != split:
        raise ValueError("export manifest split does not match preparation split")
    digest = manifest.get("export_jsonl_sha256")
    if (not isinstance(digest, str) or len(digest) != 64
            or any(char not in "0123456789abcdef" for char in digest)):
        raise ValueError("export manifest JSONL digest is invalid")
    if source_digest is None:
        try:
            source_digest = sha256_file(source_path)
        except OSError as exc:
            raise ValueError(f"cannot read source JSONL: {source_path}") from exc
    if digest != source_digest:
        raise ValueError("export manifest hash does not match source JSONL")
    for field, label in (
        ("dataset_id", "dataset ID"), ("dataset_revision", "dataset revision"),
    ):
        value = manifest.get(field)
        if not isinstance(value, str) or not value.strip() or value != value.strip():
            raise ValueError(f"export manifest {label} is invalid")
    row_count = manifest.get("exported_rows")
    if (isinstance(row_count, bool) or not isinstance(row_count, int)
            or row_count < 0):
        raise ValueError("export manifest row count is invalid")
    exporter_digest = manifest.get("exporter_script_sha256")
    if (not isinstance(exporter_digest, str) or len(exporter_digest) != 64
            or any(char not in "0123456789abcdef" for char in exporter_digest)):
        raise ValueError("export manifest exporter script digest is invalid")
    runtime = manifest.get("runtime_versions")
    if (
        not isinstance(runtime, dict)
        or not isinstance(runtime.get("python"), str) or not runtime["python"].strip()
        or not isinstance(runtime.get("python_implementation"), str)
        or not runtime["python_implementation"].strip()
        or any(
            key not in runtime or (
                runtime[key] is not None and (
                    not isinstance(runtime[key], str) or not runtime[key].strip()
                )
            )
            for key in ("datasets", "huggingface_hub", "pyarrow")
        )
    ):
        raise ValueError("export manifest runtime provenance is invalid")
    return manifest


QUESTION_METADATA_OUTPUT_NAMES = {
    "qa_pair_ids": "qa_pair_id",
    "question_ids": "question_id",
    "question_dates": "question_date",
    "question_types": "question_type",
    "previous_events": "previous_event",
}


def _official_tokenizer():
    try:
        import nltk
        import tiktoken
    except ImportError as exc:
        raise SystemExit(
            "Install optional chunking dependencies: pip install nltk tiktoken"
        ) from exc
    # NLTK >=3.9 uses the plain-text punkt_tab resource. Do not download
    # the legacy punkt pickle: it is unused by this supported version range.
    try:
        nltk.data.find("tokenizers/punkt_tab")
    except LookupError:
        if not nltk.download("punkt_tab", quiet=True):
            raise RuntimeError("could not download the NLTK punkt_tab tokenizer resource")
    encoding = tiktoken.encoding_for_model("gpt-4o-mini")
    return nltk.sent_tokenize, lambda sentence: len(
        encoding.encode(sentence, allowed_special={"<|endoftext|>"})
    )


def _nltk_resource_sha256(nltk, resource):
    """Fingerprint a Punkt resource file or directory without copying its contents."""
    pointer = nltk.data.find(resource)
    resource_path = Path(getattr(pointer, "path", str(pointer)))
    if resource_path.is_dir():
        digest = hashlib.sha256()
        for child in sorted(path for path in resource_path.rglob("*") if path.is_file()):
            digest.update(child.relative_to(resource_path).as_posix().encode("utf-8"))
            digest.update(b"\\0")
            with child.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(chunk)
        return digest.hexdigest()
    if resource_path.is_file():
        return sha256_file(resource_path)
    archive = getattr(pointer, "zipfile", None)
    archive_name = getattr(archive, "filename", None)
    if archive_name and Path(archive_name).is_file():
        return sha256_file(archive_name)
    raise ValueError(f"cannot fingerprint NLTK tokenizer resource: {resource}")


def chunking_provenance(chunk_size):
    """Describe the exact chunking algorithm and optional tokenizer package versions."""
    try:
        import nltk
        import tiktoken
    except ImportError as exc:
        raise SystemExit(
            "Install optional chunking dependencies: pip install nltk tiktoken"
        ) from exc
    encoding = tiktoken.encoding_for_model("gpt-4o-mini")
    return {
        "algorithm": "memoryagentbench-sentence-boundary-v1",
        "chunk_size_tokens": chunk_size,
        "sentence_splitter": "nltk.sent_tokenize",
        "nltk_version": importlib.metadata.version("nltk"),
        "sentence_tokenizer_resource": "punkt_tab/english",
        "punkt_tab_english_sha256": _nltk_resource_sha256(nltk, "tokenizers/punkt_tab/english/"),
        "token_counter": "tiktoken.encoding_for_model",
        "tokenizer_model_alias": "gpt-4o-mini",
        "tokenizer_encoding_name": encoding.name,
        "tiktoken_version": importlib.metadata.version("tiktoken"),
        "joiner": "single ASCII space",
        "inter_sentence_spaces_counted": False,
        "oversize_sentence_policy": "keep sentence intact",
    }


def chunk_text_into_sentences(text, chunk_size=4096, sentence_splitter=None,
                              token_counter=None):
    """Match upstream chunk_text_into_sentences (sentence boundaries, token cap).

    The upstream implementation does not count inter-sentence spaces. We retain
    that behavior for parity. A single sentence longer than chunk_size remains
    intact, also matching upstream behavior.
    """
    if not isinstance(text, str) or not text.strip():
        raise ValueError("text must be non-empty text")
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size < 1:
        raise ValueError("chunk_size must be a positive integer")
    if sentence_splitter is None or token_counter is None:
        default_splitter, default_counter = _official_tokenizer()
        sentence_splitter = sentence_splitter or default_splitter
        token_counter = token_counter or default_counter

    chunks = []
    current_sentences = []
    current_tokens = 0
    for sentence_index, sentence in enumerate(sentence_splitter(text)):
        if not isinstance(sentence, str) or not sentence.strip():
            raise ValueError(
                f"sentence splitter returned an empty or non-text sentence at index {sentence_index}"
            )
        sentence_tokens = token_counter(sentence)
        if (
            isinstance(sentence_tokens, bool)
            or not isinstance(sentence_tokens, int)
            or sentence_tokens < 1
        ):
            raise ValueError(
                f"token counter returned a non-positive or invalid count at sentence index {sentence_index}"
            )
        if current_tokens + sentence_tokens > chunk_size:
            if current_sentences:
                chunks.append(" ".join(current_sentences))
            current_sentences = [sentence]
            current_tokens = sentence_tokens
        else:
            current_sentences.append(sentence)
            current_tokens += sentence_tokens
    if current_sentences:
        chunks.append(" ".join(current_sentences))
    if not chunks:
        raise ValueError("sentence splitter returned no sentences for non-empty text")
    return chunks


def _metadata_value(metadata, field, index):
    value = metadata.get(field)
    if isinstance(value, list) and index < len(value):
        return value[index]
    return value


def prepare_rows(rows, split, chunk_size=4096, sentence_splitter=None,
                 token_counter=None):
    """Return one ordered record per primary source context row."""
    if not isinstance(rows, list):
        raise ValueError("MemoryAgentBench export rows must be a JSON array")
    prepared = []
    for row_index, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(f"row {row_index + 1}: expected an object")
        metadata = row.get("metadata")
        if metadata is None:
            metadata = {}
        if not isinstance(metadata, dict):
            raise ValueError(f"row {row_index + 1}: metadata must be an object")
        source_value = metadata.get("source")
        if not isinstance(source_value, str) or not source_value.strip():
            raise ValueError(f"row {row_index + 1}: metadata.source must be non-empty text")
        source = source_value.strip().lower()
        if not source.startswith(PRIMARY_PREFIXES):
            continue
        context = row.get("context")
        questions = row.get("questions")
        answers = row.get("answers")
        if not isinstance(context, str) or not context.strip():
            raise ValueError(f"row {row_index + 1}: missing context")
        if not isinstance(questions, list) or not questions:
            raise ValueError(f"row {row_index + 1}: missing questions")
        if not isinstance(answers, list) or len(answers) != len(questions):
            raise ValueError(f"row {row_index + 1}: questions/answers misaligned")

        chunks = chunk_text_into_sentences(
            context, chunk_size, sentence_splitter, token_counter
        )
        if not chunks:
            raise ValueError(f"row {row_index + 1}: chunker returned no chunks")
        qa_pair_ids = metadata.get("qa_pair_ids")
        if qa_pair_ids is not None:
            if not isinstance(qa_pair_ids, list) or len(qa_pair_ids) != len(questions):
                raise ValueError(
                    f"row {row_index + 1}: metadata.qa_pair_ids must align with questions"
                )
            if any(
                isinstance(value, bool)
                or not isinstance(value, (str, int))
                or (isinstance(value, str) and not value.strip())
                for value in qa_pair_ids
            ):
                raise ValueError(
                    f"row {row_index + 1}: qa_pair_ids must be non-empty strings or integers (booleans are not allowed)"
                )
            normalized_ids = [str(value) for value in qa_pair_ids]
            if len(set(normalized_ids)) != len(normalized_ids):
                raise ValueError(f"row {row_index + 1}: qa_pair_ids must be unique")
        qa_pairs = []
        for index, (question, aliases) in enumerate(zip(questions, answers)):
            if not isinstance(question, str) or not question.strip():
                raise ValueError(
                    f"row {row_index + 1}: question at index {index} must be non-empty text"
                )
            if (
                not isinstance(aliases, list) or not aliases
                or any(not isinstance(alias, str) or not alias.strip() for alias in aliases)
            ):
                raise ValueError(
                    f"row {row_index + 1}: answer aliases at index {index} "
                    "must be a non-empty list of non-empty strings"
                )
            pair = {"question": question, "answers": aliases}
            for field in QUESTION_METADATA_FIELDS:
                values = metadata.get(field)
                if values is None:
                    continue
                if not isinstance(values, list) or len(values) != len(questions):
                    raise ValueError(
                        f"row {row_index + 1}: metadata.{field} must align with questions"
                    )
                value = values[index]
                if value is not None:
                    if field in ("question_ids", "question_dates", "question_types"):
                        if not isinstance(value, str) or not value.strip():
                            raise ValueError(
                                f"row {row_index + 1}: metadata.{field} at index {index} "
                                "must be non-empty text or null"
                            )
                    elif field == "previous_events":
                        if (
                            not isinstance(value, list)
                            or any(
                                not isinstance(event, str) or not event.strip()
                                for event in value
                            )
                        ):
                            raise ValueError(
                                f"row {row_index + 1}: metadata.previous_events "
                                f"at index {index} must be a list of non-empty strings or null"
                            )
                    pair[QUESTION_METADATA_OUTPUT_NAMES.get(field, field)] = value
            qa_pairs.append(pair)
        prepared.append({
            "split": split,
            "source": source,
            "context_index": row_index,
            "chunk_size": chunk_size,
            "chunks": chunks,
            "qa_pairs": qa_pairs,
        })
    return prepared


def read_jsonl_with_sha256(path):
    """Parse JSONL and hash the exact bytes consumed from one open file."""
    rows = []
    digest = hashlib.sha256()
    with open_private_read(path, "exported dataset") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            digest.update(raw_line)
            try:
                line = raw_line.decode("utf-8")
            except UnicodeDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid UTF-8") from exc
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
    return rows, digest.hexdigest()


def read_jsonl(path):
    return read_jsonl_with_sha256(path)[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jsonl", help="local JSONL from export_memoryagentbench.py")
    parser.add_argument("--split", required=True)
    parser.add_argument("--output", required=True, help="local output JSONL under data/")
    parser.add_argument("--chunk-size", type=int, default=4096)
    parser.add_argument("--export-manifest", help="source export manifest; defaults to <jsonl>.manifest.json")
    parser.add_argument("--manifest-output", help="prepared manifest; defaults to <output>.manifest.json")
    parser.add_argument(
        "--overwrite", action="store_true",
        help="explicitly replace existing prepared JSONL and manifest files",
    )
    args = parser.parse_args()
    source_path = Path(args.jsonl)
    export_manifest_path = Path(args.export_manifest) if args.export_manifest else Path(str(source_path) + ".manifest.json")
    destination = Path(args.output)
    manifest_output = Path(args.manifest_output) if args.manifest_output else Path(str(destination) + ".manifest.json")
    try:
        validate_distinct_output_paths(
            {"source JSONL": source_path, "export manifest": export_manifest_path},
            {"prepared output": destination, "prepared manifest output": manifest_output},
            overwrite=args.overwrite,
        )
    except (ValueError, FileExistsError) as exc:
        parser.error(str(exc))
    source_rows, source_digest = read_jsonl_with_sha256(source_path)
    try:
        export_manifest_payload = read_private_bytes(
            export_manifest_path, "export manifest"
        )
    except OSError as exc:
        raise ValueError(
            f"export manifest is unreadable: {export_manifest_path}"
        ) from exc
    export_manifest = load_export_manifest(
        export_manifest_path, source_path, args.split,
        source_digest=source_digest, manifest_payload=export_manifest_payload,
    )
    if len(source_rows) != export_manifest["exported_rows"]:
        raise ValueError("export manifest row count does not match source JSONL")
    records = prepare_rows(source_rows, args.split, args.chunk_size)
    # Resolve tokenizer/resource provenance before publishing either artifact.
    # Otherwise a missing package or unavailable NLTK resource could leave a
    # prepared JSONL without the manifest required to trust it.
    chunking = chunking_provenance(args.chunk_size)
    write_private_text_chunks(
        destination,
        (json.dumps(record, ensure_ascii=False) + "\n" for record in records),
        overwrite=args.overwrite,
    )
    prepared_manifest = {
        "schema_version": 1,
        "artifact_type": "memoryagentbench-prepared",
        "dataset_id": export_manifest["dataset_id"],
        "dataset_revision": export_manifest["dataset_revision"],
        "split": args.split,
        "source_export_manifest_sha256": hashlib.sha256(
            export_manifest_payload
        ).hexdigest(),
        "source_export_jsonl_sha256": source_digest,
        "preparation_script_sha256": sha256_file(__file__),
        "prepared_jsonl_sha256": sha256_file(destination),
        "chunk_size": args.chunk_size,
        "chunking": chunking,
        "exported_rows": len(source_rows),
        "prepared_contexts": len(records),
        "prepared_questions": sum(len(record["qa_pairs"]) for record in records),
    }
    write_private_text(
        manifest_output, json.dumps(prepared_manifest, indent=2, sort_keys=True) + "\n",
        overwrite=args.overwrite,
    )
    print(json.dumps({
        "split": args.split,
        "primary_contexts": len(records),
        "chunks": sum(len(record["chunks"]) for record in records),
        "questions": sum(len(record["qa_pairs"]) for record in records),
        "output": str(destination),
        "contains_benchmark_text": True,
        "manifest": str(manifest_output),
    }, indent=2))


if __name__ == "__main__":
    main()
