import os
import json

import pandas as pd
from pathlib import Path
from pinecone_utils import ingest_to_pinecone, move_files


def concatenate_csv_files(directory_path, file_pattern="*.csv"):
    directory = Path(directory_path)
    dfs = []
    processed_files = 0
    
    for file_path in directory.glob(file_pattern):
        try:
            df = pd.read_csv(file_path)
            df['source_file'] = file_path.name
            
            dfs.append(df)
            processed_files += 1
            print(f"Successfully processed: {file_path.name}")
            
        except Exception as e:
            print(f"Error processing {file_path.name}: {str(e)}")
    
    if not dfs:
        raise ValueError(f"No CSV files found in {directory_path}")
    
    final_df = pd.concat(dfs, ignore_index=True)
    
    print(f"\nTotal files processed: {processed_files}")
    print(f"Total rows in concatenated DataFrame: {len(final_df)}")
    
    return final_df

# if __name__ == "__main__":
    directory_path = "new_embeddings_output/"
    
    try:
        combined_df = concatenate_csv_files(directory_path)
        # Your Pinecone configuration
        PINECONE_API_KEY = "13a75e60-a4b7-4a37-812f-4bc159dbd087"
        INDEX_NAME = "rag-demo-3072-dotproduct"
        NAMESPACE = "__default__" 

        stats = ingest_to_pinecone(
            df=combined_df,
            api_key=PINECONE_API_KEY,
            index_name=INDEX_NAME,
            namespace=NAMESPACE,
            batch_size=1  # Adjust based on your needs
        )
        
        print("\nIndex statistics after ingestion:")
        print(json.dumps(stats, indent=2))

        processed_output_path = 'processed_output'
        move_files(directory_path, processed_output_path)
        print('Generated embedding files after ingesting moved to processed_output/ folder.')
        
    except Exception as e:
        print(f"An error occurred: {str(e)}")