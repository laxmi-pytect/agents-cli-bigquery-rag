-- 1. Create the dataset
CREATE SCHEMA IF NOT EXISTS `pdf_rag` OPTIONS(location='us-central1');

-- 2. Create the Remote Model for Embeddings
-- Note: You must have a Cloud Resource Connection named 'vertex-ai-connection' created in your project
CREATE OR REPLACE MODEL `pdf_rag.embedding_model`
  REMOTE WITH CONNECTION `us-central1.vertex-ai-connection`
  OPTIONS (ENDPOINT = 'text-embedding-004');

-- 3. Create the table to store PDF chunks and their vectors
CREATE OR REPLACE TABLE `pdf_rag.rag_documents` (
  id STRING,
  content STRING,
  embedding ARRAY<FLOAT64>,
  doc_name STRING,
  page_number INT64,
  ingested_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP()
);
