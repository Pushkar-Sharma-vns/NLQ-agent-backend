Ingestion Process                                                                                                                                                    
                                                                                                                                                                       
  Option 1 — Via API (recommended)                                                                                                                                     
                                                                                                                                                                       
  # Start the server                                        
  cd RAG && uvicorn query_pinecone:app --reload

  # Trigger ingestion
  curl -X POST http://localhost:8000/ingest-schema

  The response gives you the db_identifier — save it, you'll need it to query:
  { "message": "Schema ingestion started in the background.", "db_identifier": "abc-123-..." }

  Check when it's done:
  curl http://localhost:8000/ingested-collections

  ---
  Option 2 — Call directly in Python (no server needed)

  import asyncio, uuid
  from RAG.db_schema import SchemaIngestion
  from RAG.process_and_ingest import process_and_ingest_task

  db_identifier = str(uuid.uuid4())
  record = SchemaIngestion.create(
      db_identifier=db_identifier,
      db_name="",
      status="PROCESS_STARTED"
  )
  asyncio.run(process_and_ingest_task(record, db_identifier))
  print("db_identifier:", db_identifier)

  ---
  What Happens Internally (The Call Chain)

  POST /ingest-schema  (RAG/query_pinecone.py:78)
    │
    └─► process_and_ingest_task(record, db_identifier)   [RAG/process_and_ingest.py:94]
          │
          ├─ Step 1  STATUS → DATA_CREATION
          │    └─► create_schema_data()                  [process_and_ingest.py:32]
          │           reads ddl_store.json  (12 collections, knowledge_type="ddl")
          │           reads doc_store.json  (63 entries,     knowledge_type="doc")
          │           stamps db_identifier on every row
          │           returns combined DataFrame (75 rows)
          │
          ├─ Step 2  STATUS → EMBEDDINGS_GENERATION
          │    └─► SchemaProcessor.process(df)           [RAG/create_hybrid_embeddings.py:32]
          │           adds UUID to each row (id column)
          │           parallel ThreadPoolExecutor:
          │             sparse: create_sparse_metric_with_pinecone(Text_Content)
          │             dense:  generate_embeddings(Text_Content)
          │    └─► SchemaProcessor.save_output(df, db_identifier)
          │           writes → RAG/new_embeddings_output/schema_{db_identifier}.csv
          │
          ├─ Step 3  STATUS → INGESTION
          │    └─► concatenate_csv_files(EMBEDDINGS_OUTPUT_DIR) [RAG/ingest_to_pinecone_index.py]
          │    └─► ingest_to_pinecone(df, ...)           [RAG/pinecone_utils.py:65]
          │           calls prepare_vectors_batch() per batch  [pinecone_utils.py:23]
          │             metadata stored per vector:
          │               collection_name, db_identifier, knowledge_type,
          │               field_types (full_schema), synonyms, target_fields,
          │               Text_Content, Content_Length
          │           index.upsert(vectors, namespace="__default__")
          │           STATUS → COMPLETED
          │
          └─ Step 4  move CSVs
               RAG/new_embeddings_output/ → RAG/processed_output/

  ---
  Prerequisites checklist before running

  # 1. Ensure .env has these keys
  PINECONE_API_KEY=...
  OPENAI_API_KEY=...    # needed for generate_embeddings()
  MONGODB_URI=...       # only needed at query time, not ingestion

  # 2. Confirm the JSON files exist
  ls RAG/ddl_store.json   # 12 DDL entries
  ls RAG/doc_store.json   # 63 doc entries

  # 3. Install dependencies
  pip install -r requirements.txt

  Once ingestion completes, use the returned db_identifier in every query:
  curl -X POST http://localhost:8000/process_query \
    -H "Content-Type: application/json" \
    -d '{"question": "How many students are in each class?", "filters": {"db_identifier": ["abc-123-..."]}}'
