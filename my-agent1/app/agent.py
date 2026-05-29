# ruff: noqa
# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import datetime
from zoneinfo import ZoneInfo

from google.adk.agents import Agent
from google.adk.apps import App
from google.adk.models import Gemini
from google.cloud import bigquery
from google.genai import types
import os
from dotenv import load_dotenv

# Load variables from .env file for better portability
load_dotenv()

PROJECT_ID = os.getenv("GOOGLE_CLOUD_PROJECT", )
LOCATION = os.getenv("GOOGLE_CLOUD_LOCATION")
MODEL_NAME = os.getenv("MODEL")

os.environ["GOOGLE_GENAI_USE_VERTEXAI"] = "True"

def query_knowledge_base(query: str) -> str:
    """Searches the PDF knowledge base in BigQuery for relevant information.
    Use this when the user asks specific questions about the uploaded PDF documents.

    Args:
        query: The user's question or search terms.

    Returns:
        A string containing the most relevant snippets from the documentation.
    """
    client = bigquery.Client(project=PROJECT_ID)
    
    # Use BigQuery Vector Search to find relevant chunks
    # We now retrieve metadata (doc_name, page_number) to provide citations
    sql = f"""
        SELECT base.content, base.doc_name, base.page_number
        FROM VECTOR_SEARCH(
            TABLE `{PROJECT_ID}.pdf_rag.rag_documents`,
            'embedding',
            (SELECT ml_generate_embedding_result 
             FROM ML.GENERATE_EMBEDDING(
                 MODEL `{PROJECT_ID}.pdf_rag.embedding_model`,
                 (SELECT @query AS content),
                 STRUCT('RETRIEVAL_QUERY' AS task_type))),
            top_k => 3
        )
    """
    job_config = bigquery.QueryJobConfig(query_parameters=[bigquery.ScalarQueryParameter("query", "STRING", query)])
    results = client.query(sql, job_config=job_config).to_dataframe()
    
    if results.empty:
        return "No relevant information found in the knowledge base."
    
    formatted_results = []
    for _, row in results.iterrows():
        formatted_results.append(
            f"SOURCE: {row['doc_name']} (Page {row['page_number']})\n"
            f"CONTENT: {row['content']}"
        )
    
    return "\n\n---\n\n".join(formatted_results)


def get_weather(query: str) -> str:
    """Simulates a web search. Use it get information on weather.

    Args:
        query: A string containing the location to get weather information for.

    Returns:
        A string with the simulated weather information for the queried location.
    """
    if "sf" in query.lower() or "san francisco" in query.lower():
        return "It's 60 degrees and foggy."
    return "It's 90 degrees and sunny."


def get_current_time(query: str) -> str:
    """Simulates getting the current time for a city.

    Args:
        query: The name of the city or query to get the current time for.

    Returns:
        A string with the current time information.
    """
    if "sf" in query.lower() or "san francisco" in query.lower():
        tz_identifier = "America/Los_Angeles"
    else:
        return f"Sorry, I don't have timezone information for query: {query}."

    tz = ZoneInfo(tz_identifier)
    now = datetime.datetime.now(tz)
    return f"The current time for query {query} is {now.strftime('%Y-%m-%d %H:%M:%S %Z%z')}"


root_agent = Agent(
    name="root_agent",
    model=Gemini(
        model=MODEL_NAME,
        retry_options=types.HttpRetryOptions(attempts=3),
    ),
    instruction=(
        "You are a helpful AI assistant. You have access to a knowledge base containing "
        "information from PDF documents. Always search the knowledge base when the user "
        "asks about specific procedures, credentials, or company documentation. "
        "When answering based on the knowledge base, always cite the document name and page number."
    ),
    tools=[get_weather, get_current_time, query_knowledge_base],
)

app = App(
    root_agent=root_agent,
    name="app",
)
