# api.py
from fastapi import FastAPI, HTTPException, Security
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, HttpUrl, Field
from typing import List, Literal, Optional
import os
import requests
import tempfile
import json
import re

from dotenv import load_dotenv
load_dotenv()

from llama_index.core import SimpleDirectoryReader, VectorStoreIndex, Settings, PromptTemplate
from llama_index.llms.google_genai import GoogleGenAI
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.core.output_parsers import PydanticOutputParser

# --- CONFIGURATION ---
LLM_MODEL = "models/gemini-1.5-flash-latest"
EMBED_MODEL = "BAAI/bge-base-en-v1.5"
AUTH_TOKEN = "46ad823705149cfa83afd508d5202b93a55a2145ea55cca073cd4b03b0e182e8"

# --- PYDANTIC MODELS (Mirroring the logic from app.py) ---
class QueryType(BaseModel):
    query_type: Literal["Detailed Claim Scenario", "General Information Question"]

class ParsedQuery(BaseModel):
    procedure: Optional[str] = None
    age: Optional[int] = None
    policy_duration_months: Optional[int] = None

class ClaimDecision(BaseModel):
    decision: Literal["Approved", "Rejected", "Information"]
    payout_amount_inr: int
    justification: str
    red_flags: List[str]

# --- API MODELS ---
class HackathonRequest(BaseModel):
    documents: HttpUrl
    questions: List[str]

class HackathonResponse(BaseModel):
    answers: List[str]

# --- INITIALIZE APP & SECURITY ---
app = FastAPI()
security = HTTPBearer()

def verify_token(credentials: HTTPAuthorizationCredentials = Security(security)):
    if credentials.credentials != AUTH_TOKEN:
        raise HTTPException(status_code=403, detail="Invalid authorization token")

# --- HELPER FUNCTIONS ---
def extract_json(text: str) -> Optional[dict]:
    """Extracts a JSON object from a string, handling markdown code blocks."""
    json_match = re.search(r"```json\s*(\{.*?\})\s*```|(\{.*?\})", text, re.DOTALL)
    if json_match:
        json_str = json_match.group(1) if json_match.group(1) else json_match.group(2)
        return json.loads(json_str)
    return None

def format_decision_to_string(decision: ClaimDecision) -> str:
    """Converts a structured ClaimDecision object into a single, human-readable string for the final API response."""
    response_parts = [
        f"Decision: {decision.decision}",
        f"Payout (INR): {decision.payout_amount_inr}",
        f"Justification: {decision.justification}",
    ]
    if decision.red_flags:
        flags = ", ".join(decision.red_flags)
        response_parts.append(f"Red Flags: {flags}")
    return ". ".join(response_parts)

# --- CORE LOGIC ---
def process_request(doc_url: str, questions: List[str]) -> List[str]:
    """Processes the entire request: downloads doc, builds index, and answers all questions with advanced logic."""
    Settings.llm = GoogleGenAI(model=LLM_MODEL)
    Settings.embed_model = HuggingFaceEmbedding(model_name=EMBED_MODEL)
    llm = Settings.llm

    with tempfile.TemporaryDirectory() as temp_dir:
        try:
            response = requests.get(doc_url)
            response.raise_for_status()
            file_path = os.path.join(temp_dir, "policy.pdf")
            with open(file_path, "wb") as f:
                f.write(response.content)
            documents = SimpleDirectoryReader(input_files=[file_path]).load_data()
        except requests.exceptions.RequestException as e:
            raise HTTPException(status_code=400, detail=f"Failed to download document: {e}")

        index = VectorStoreIndex.from_documents(documents)
        answers = []

        for question in questions:
            # 1. Classify Query to determine the logic path
            classifier_prompt = PromptTemplate(
                "Classify the user's query as either a 'Detailed Claim Scenario' or a 'General Information Question'.\n"
                "A 'Detailed Claim Scenario' includes specifics like age, a medical procedure, and a time period (e.g., 'A 45 year old man needs surgery and has had the policy for 2 years').\n"
                "A 'General Information Question' is a factual question about policy terms (e.g., 'What is the grace period?', 'How is a hospital defined?').\n"
                "QUERY: {query_str}\n"
                "Respond ONLY with a JSON object with a single key 'query_type'."
            )
            raw_output = llm.predict(classifier_prompt, query_str=question)
            parsed_data = extract_json(raw_output)
            query_type = QueryType(**parsed_data).query_type if parsed_data else "General Information Question"

            if query_type == "Detailed Claim Scenario":
                # 2a. Path for Detailed Claims (Two-Layer Parsing)
                parser_prompt = PromptTemplate(
                    "Extract key details from the user's query into a strict JSON format.\n"
                    "QUERY: {query_str}\n"
                    "The JSON output MUST contain these exact keys: 'procedure', 'age', 'policy_duration_months'. Use null if not mentioned."
                )
                raw_output = llm.predict(parser_prompt, query_str=question)
                parsed_data = extract_json(raw_output)
                if not parsed_data:
                    answers.append("Could not parse the detailed query.")
                    continue
                parsed_query = ParsedQuery(**parsed_data)
                
                structured_query = f"Query for a person aged {parsed_query.age} needing {parsed_query.procedure} with a policy duration of {parsed_query.policy_duration_months} months."
                
                rag_prompt = PromptTemplate(
                    "You are an expert insurance analyst. Based ONLY on the provided context, make a definitive decision for the query.\n"
                    "CONTEXT: {context_str}\n"
                    "QUERY: {query_str}\n"
                    "--- STRICT INSTRUCTIONS ---\n"
                    "1. Prioritize making a definitive 'Approved' or 'Rejected' decision if the context provides enough information (e.g., about waiting periods or exclusions).\n"
                    "2. Only use 'Information' if the query is too generic to make a decision.\n"
                    "3. Respond in a strict JSON format with the fields 'decision', 'payout_amount_inr', 'justification', and 'red_flags'. All fields are mandatory."
                )
                query_engine = index.as_query_engine(output_parser=PydanticOutputParser(output_cls=ClaimDecision), text_qa_template=rag_prompt)
                response_obj = query_engine.query(structured_query)
                raw_output = str(response_obj)
                parsed_data = extract_json(raw_output)
                if not parsed_data:
                    answers.append("Could not get a structured decision from the analysis.")
                    continue
                claim_decision = ClaimDecision(**parsed_data)
                answers.append(format_decision_to_string(claim_decision))
            else:
                # 2b. Path for General Questions (with fine-tuned, anti-hallucination prompt)
                qa_prompt = PromptTemplate(
                    "You are a helpful assistant that answers questions based ONLY on the provided context.\n"
                    "CONTEXT: {context_str}\n"
                    "QUERY: {query_str}\n"
                    "--- STRICT INSTRUCTIONS ---\n"
                    "1. Your answer must be derived directly from the context.\n"
                    "2. Be concise and answer in 2-3 lines.\n"
                    "3. If the answer is not found in the context, you MUST state: 'The answer to this question is not found in the provided documents.'"
                )
                query_engine = index.as_query_engine(text_qa_template=qa_prompt, similarity_top_k=4)
                response = query_engine.query(question)
                answers.append(str(response))
    return answers

# --- API ENDPOINT ---
@app.post("/hackrx/run", response_model=HackathonResponse)
async def run_submission(request: HackathonRequest, _=Security(verify_token)):
    try:
        answers = process_request(str(request.documents), request.questions)
        return HackathonResponse(answers=answers)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"An unexpected error occurred: {e}")

@app.get("/")
def read_root():
    return {"message": "Welcome to the Insurance RAG API"}
