import os
import uuid
import logging
import pandas as pd

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from functools import partial
from pathlib import Path
from typing import Optional
from tqdm import tqdm

from create_sparse_metrics import create_sparse_metric_with_pinecone
from generate_embeddings import generate_embeddings

logger = logging.getLogger(__name__)


class SchemaProcessingError(Exception):
    """Base exception for schema processing errors."""
    pass


class SchemaProcessor:
    """Process a DataFrame of MongoDB collection schemas into hybrid embeddings."""

    def __init__(self, output_dir: str = 'new_embeddings_output/'):
        self.output_dir = Path(output_dir)

    def process(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add UUIDs, generate sparse + dense embeddings in parallel."""
        if 'Text_Content' not in df.columns:
            raise SchemaProcessingError("DataFrame must have a 'Text_Content' column")

        df = df.copy()
        df['id'] = [str(uuid.uuid4()) for _ in range(len(df))]

        total_operations = len(df) * 2
        start_time = datetime.now()

        with ThreadPoolExecutor(max_workers=2) as executor:
            with tqdm(total=total_operations, desc='Generating embeddings') as pbar:
                tqdm.pandas(desc='Processing')

                sparse_future = executor.submit(
                    lambda: df['Text_Content'].progress_apply(
                        self._safe_generate_sparse_embedding
                    )
                )
                dense_future = executor.submit(
                    lambda: df['Text_Content'].progress_apply(
                        self._safe_generate_dense_embedding
                    )
                )

                df['sparse_embeddings'] = sparse_future.result()
                pbar.update(len(df))

                df['dense_embeddings'] = dense_future.result()
                pbar.update(len(df))

        elapsed = (datetime.now() - start_time).total_seconds()
        logger.info(f'Embeddings generated for {len(df)} collections in {elapsed:.1f}s')
        return df

    def save_output(self, df: pd.DataFrame, batch_id: str) -> str:
        """Save processed DataFrame to new_embeddings_output/schema_{batch_id}.csv"""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        filename = self.output_dir / f'schema_{batch_id}.csv'
        df.to_csv(filename, index=False)
        logger.info(f'Saved embeddings to {filename}')
        return str(filename)

    def _safe_generate_sparse_embedding(self, text: str) -> Optional[str]:
        try:
            if pd.isna(text):
                return None
            return create_sparse_metric_with_pinecone(text)
        except Exception as e:
            logger.error(f'Error generating sparse embedding: {e}')
            return None

    def _safe_generate_dense_embedding(self, text: str) -> Optional[str]:
        try:
            if pd.isna(text):
                return None
            return generate_embeddings(text)
        except Exception as e:
            logger.error(f'Error generating dense embedding: {e}')
            return None
