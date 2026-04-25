import os
import sys
import json
import pandas as pd
from pathlib import Path
from datetime import datetime
from dotenv import load_dotenv

# ── Path setup ───────────────────────────────────────────────────────────────
# settings.py and log_setup.py live at the project root (one level up).
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
# ─────────────────────────────────────────────────────────────────────────────

from create_hybrid_embeddings import SchemaProcessor, SchemaProcessingError
from pinecone_utils import ingest_to_pinecone, move_files
from ingest_to_pinecone_index import concatenate_csv_files
from log_setup import setup_logger
from settings import (
    PINECONE_API_KEY,
    INDEX_NAME,
    NAMESPACE,
    DATA_FOLDER,
    EMBEDDINGS_OUTPUT_DIR,
    PROCESSED_OUTPUT_PATH,
    BATCH_SIZE,
    DDL_STORE_PATH,
    DOC_STORE_PATH,
)

load_dotenv()

logger = setup_logger(__name__)

# Ensure the data folder exists
os.makedirs(DATA_FOLDER, exist_ok=True)


def create_schema_data() -> pd.DataFrame:
    """
    Load MongoDB collection knowledge from ddl_store.json and doc_store.json
    and return a combined DataFrame ready for embedding.

    DDL rows  — one row per collection; Text_Content is the full schema description.
    Doc rows  — one row per business-logic entry; Text_Content is the guidance text.
    Both are embedded identically by SchemaProcessor; knowledge_type distinguishes them.
    """
    rows = []

    # ── DDL store ──────────────────────────────────────────────────────────
    with open(DDL_STORE_PATH, 'r') as f:
        ddl_entries = json.load(f)

    for entry in ddl_entries:
        meta = entry.get('metadata', {})
        full_schema = meta.get('full_schema', {})
        text = entry['text']
        rows.append({
            'source_id': entry['id'],
            'collection_name': meta.get('collection_name', ''),
            'db_name': '',
            'knowledge_type': 'ddl',
            'fields': json.dumps(list(full_schema.keys())),
            'field_types': json.dumps(full_schema),
            'synonyms': json.dumps(meta.get('synonyms', [])),
            'target_fields': json.dumps([]),
            'description': '',
            'Text_Content': text,
            'Content_Length': len(text),
        })

    # ── Doc store ───────────────────────────────────────────────────────────
    with open(DOC_STORE_PATH, 'r') as f:
        doc_entries = json.load(f)

    for entry in doc_entries:
        meta = entry.get('metadata', {})
        text = entry['text']
        rows.append({
            'source_id': entry['id'],
            'collection_name': meta.get('collection_name', ''),
            'db_name': '',
            'knowledge_type': 'doc',
            'fields': json.dumps([]),
            'field_types': json.dumps({}),
            'synonyms': json.dumps([]),
            'target_fields': json.dumps(meta.get('target_fields', [])),
            'description': meta.get('knowledge_type', ''),  # sub-type e.g. "value_mapping"
            'Text_Content': text,
            'Content_Length': len(text),
        })

    df = pd.DataFrame(rows)
    logger.info(
        f'Loaded {len(ddl_entries)} DDL entries and {len(doc_entries)} doc entries '
        f'({len(df)} total rows).'
    )
    return df


async def process_and_ingest_task(db_identifier: str):
    """Run the full schema ingestion pipeline for a given db_identifier."""

    # Step 1: Create schema data
    # [DB DISABLED] ingestion_record.status = 'DATA_CREATION'; ingestion_record.save()
    try:
        df = create_schema_data()
        df['db_identifier'] = db_identifier
        logger.info(f'Schema data created: {len(df)} rows for db_identifier={db_identifier}')
    except Exception as e:
        logger.error(f'Error during schema data creation. Error: {e}')
        return

    # Step 2: Generate hybrid embeddings
    start_time = datetime.now()
    try:
        # [DB DISABLED] ingestion_record.status = 'EMBEDDINGS_GENERATION'; ingestion_record.save()
        processor = SchemaProcessor(output_dir=EMBEDDINGS_OUTPUT_DIR)
        df = processor.process(df)
        processor.save_output(df, db_identifier)
        logger.info('Hybrid embeddings generated and saved successfully.')
    except SchemaProcessingError as e:
        logger.error(f'Schema processing error during embeddings generation. Error: {e}')
        return
    except Exception as e:
        logger.error(f'Unexpected error during embeddings generation. Error: {e}')
        return

    # Step 3: Ingest embeddings to Pinecone
    try:
        # [DB DISABLED] ingestion_record.status = 'INGESTION'; ingestion_record.save()
        combined_df = concatenate_csv_files(EMBEDDINGS_OUTPUT_DIR)
        stats = ingest_to_pinecone(
            df=combined_df,
            api_key=PINECONE_API_KEY,
            index_name=INDEX_NAME,
            namespace=NAMESPACE,
            batch_size=BATCH_SIZE,
        )
        ingestion_time_seconds = (datetime.now() - start_time).total_seconds()
        logger.info(
            f'Pinecone ingestion completed in {ingestion_time_seconds}s. Stats: {stats}'
        )
        # [DB DISABLED] ingestion_record.status = 'COMPLETED'; ingestion_record.save()
    except Exception as e:
        logger.error(f'Error during Pinecone ingestion. Error: {e}')
        return

    # Step 4: Move processed embedding files
    try:
        move_files(EMBEDDINGS_OUTPUT_DIR, PROCESSED_OUTPUT_PATH)
        logger.info(f'Embedding files moved from {EMBEDDINGS_OUTPUT_DIR} to {PROCESSED_OUTPUT_PATH}.')
    except Exception as e:
        logger.error(f'Error moving embedding files after ingestion. Error: {e}')
        return

    return {
        'message': 'Schema ingestion completed successfully',
        'db_identifier': db_identifier,
    }
