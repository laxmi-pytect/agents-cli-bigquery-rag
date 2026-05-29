import uuid
import os
import sys
from pypdf import PdfReader
from google.cloud import bigquery
import google.auth

_, project_id = google.auth.default()

def ingest_pdf(file_path):
    client = bigquery.Client(project=project_id)
    if not os.path.exists(file_path):
        print(f"Error: File {file_path} not found.")
        return

    reader = PdfReader(file_path)
    doc_name = os.path.basename(file_path)
    
    print(f"Processing {doc_name}...")
    
    for i, page in enumerate(reader.pages):
        text = page.extract_text()
        if not text.strip():
            continue
            
        # We insert using a DML statement so BigQuery ML handles the embedding generation
        sql = f"""
            INSERT INTO `{project_id}.pdf_rag.rag_documents` (id, content, doc_name, page_number, embedding)
            SELECT 
                @id, 
                @content, 
                @doc_name, 
                @page_num,
                ml_generate_embedding_result
            FROM ML.GENERATE_EMBEDDING(
                MODEL `pdf_rag.embedding_model`,
                (SELECT @content AS content),
                STRUCT('RETRIEVAL_DOCUMENT' AS task_type)
            )
        """
        
        job_config = bigquery.QueryJobConfig(
            query_parameters=[
                bigquery.ScalarQueryParameter("id", "STRING", str(uuid.uuid4())),
                bigquery.ScalarQueryParameter("content", "STRING", text),
                bigquery.ScalarQueryParameter("doc_name", "STRING", doc_name),
                bigquery.ScalarQueryParameter("page_num", "INT64", i + 1),
            ]
        )
        
        try:
            client.query(sql, job_config=job_config).result()
            print(f"  Ingested page {i+1}")
        except Exception as e:
            print(f"  Failed to ingest page {i+1}: {e}")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python ingest.py <path_to_pdf>")
    else:
        pdf_to_process = sys.argv[1]
        ingest_pdf(pdf_to_process)
        print("Ingestion complete.")
