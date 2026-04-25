import ast
import shutil
import os
import json

import pandas as pd
from pinecone.grpc import PineconeGRPC as Pinecone
from tqdm.auto import tqdm


def move_files(source_folder, destination_folder):
    os.makedirs(destination_folder, exist_ok=True)

    for filename in os.listdir(source_folder):
        source_file = os.path.join(source_folder, filename)
        destination_file = os.path.join(destination_folder, filename)

        # Check if it's a file (not a directory) before moving
        if os.path.isfile(source_file):
            shutil.move(source_file, destination_file)
            print(f'Moved: {filename} to {destination_folder}')

def prepare_vectors_batch(df_batch):
    """
    Prepare a batch of vectors for Pinecone upsert
    """
    vectors = []
    for _, row in df_batch.iterrows():
        # Convert dense embeddings from string to list if needed
        if isinstance(row['dense_embeddings'], str):
            dense_values = ast.literal_eval(row['dense_embeddings'])
        else:
            dense_values = row['dense_embeddings']
            
        # Convert sparse embeddings from string to dict if needed
        if isinstance(row['sparse_embeddings'], str):
            sparse_dict = ast.literal_eval(row['sparse_embeddings'])
        else:
            sparse_dict = row['sparse_embeddings']
            
        # Create metadata dictionary with NLQ schema fields
        metadata = {
            'collection_name': str(row['collection_name']),
            'db_name': str(row['db_name']),
            'db_identifier': str(row['db_identifier']),
            'knowledge_type': str(row.get('knowledge_type', '')),
            'fields': str(row['fields']),
            'field_types': str(row['field_types']),
            'synonyms': str(row.get('synonyms', '[]')),
            'target_fields': str(row.get('target_fields', '[]')),
            'description': str(row.get('description', '')),
            'Text_Content': str(row['Text_Content']),
            'Content_Length': int(row['Content_Length']) if pd.notna(row.get('Content_Length')) else 0,
        }
        
        # Clean metadata by removing None values and converting NaN to appropriate values
        metadata = {k: v for k, v in metadata.items() if v is not None}
        
        vector = {
            "id": str(row['id']),
            "values": dense_values,
            "sparse_values": sparse_dict,
            "metadata": metadata
        }
        vectors.append(vector)
    
    return vectors

def ingest_to_pinecone(df, api_key, index_name, namespace="", batch_size=1):
    """
    Ingest DataFrame into Pinecone
    """
    # Initialize Pinecone
    pc = Pinecone(api_key=api_key)
    index = pc.Index(index_name)
    
    # Calculate number of batches
    total_batches = len(df) // batch_size + (1 if len(df) % batch_size != 0 else 0)
    
    print(f"Starting ingestion of {len(df)} records in {total_batches} batches...")
    
    # Process in batches
    for i in tqdm(range(0, len(df), batch_size)):
        batch_df = df.iloc[i:i+batch_size]
        
        try:
            # Prepare vectors for this batch
            vectors_batch = prepare_vectors_batch(batch_df)
            
            # Upsert to Pinecone
            upsert_response = index.upsert(
                vectors=vectors_batch,
                namespace=namespace
            )
            
        except Exception as e:
            print(f"Error in batch starting at index {i}: {str(e)}")
            # Optionally, you might want to store failed records for retry
            continue
    
    print("Ingestion completed!")
    return index.describe_index_stats()

# Example usage
# if __name__ == "__main__":
    # # Your Pinecone configuration
    # PINECONE_API_KEY = "13a75e60-a4b7-4a37-812f-4bc159dbd087"
    # INDEX_NAME = "rag"
    # NAMESPACE = "text" 
    
    # try:
    #     # Assuming combined_df is your DataFrame
    #     stats = ingest_to_pinecone(
    #         df=combined_df,
    #         api_key=PINECONE_API_KEY,
    #         index_name=INDEX_NAME,
    #         namespace=NAMESPACE,
    #         batch_size=1  # Adjust based on your needs
    #     )
        
    #     print("\nIndex statistics after ingestion:")
    #     print(json.dumps(stats, indent=2))
        
    # except Exception as e:
    #     print(f"An error occurred: {str(e)}")

