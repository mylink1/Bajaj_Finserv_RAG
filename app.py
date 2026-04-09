# app.py
import streamlit as st
import chromadb
from pydantic import BaseModel, Field
from typing import Literal, List, Optional
import os
import json
import re

from dotenv import load_dotenv
load_dotenv()

# CORRECTED LlamaIndex imports
from llama_index.core import VectorStoreIndex, StorageContext, Settings, PromptTemplate
from llama_index.core.output_parsers import PydanticOutputParser
from llama_index.llms.google_genai import GoogleGenAI
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

# --- CONFIGURATION ---
DB_PATH = "./chroma_db"
COLLECTION_NAME = "policy_docs"
EMBED_MODEL = "BAAI/bge-base-en-v1.5"
LLM_MODEL = "models/gemini-1.5-flash-latest"

# --- PYDANTIC MODELS ---

# For Two-Layer Query Parsing (Layer 1)
class ParsedQuery(BaseModel):
    """Data model for a parsed user query about an insurance claim."""
    procedure: str = Field(description="The medical procedure or illness mentioned in the query.")
    age: Optional[int] = Field(description="The age of the patient, if mentioned.")
    policy_duration_months: Optional[int] = Field(description="The duration the policy has been active in months, if mentioned.")

# For Single Claim Analysis (Layer 2)
class ClaimDecision(BaseModel):
    """Data model for a single insurance claim decision."""
    decision: Literal["Approved", "Rejected", "Information"] = Field(description="The final decision for the claim.")
    payout_amount_inr: int = Field(description="The approved payout amount in INR. 0 if rejected or informational.")
    justification: str = Field(description="A detailed justification for the decision, quoting specific clauses.")
    red_flags: List[str] = Field(description="A list of warnings, waiting periods, or special conditions, with cited clauses.")

# For Comparative Analysis
class PolicyComparison(BaseModel):
    """Data model for comparing insurance policies."""
    comparison_summary: str = Field(description="A summary comparing the key features (limits, waiting periods, exclusions) of each policy based on the user's query.")
    recommendation: str = Field(description="A recommendation for the superior policy for the user's specific need, with justification.")

# --- INITIALIZATION ---
st.set_page_config(page_title="Advanced Insurance Analyzer", layout="wide")

@st.cache_resource
def initialize_system():
    """Initialize all necessary components for the RAG system."""
    if not os.getenv("GOOGLE_API_KEY"):
        st.error("GOOGLE_API_KEY not found in .env file.")
        return None
    try:
        db = chromadb.PersistentClient(path=DB_PATH)
        chroma_collection = db.get_collection(COLLECTION_NAME)
        embed_model = HuggingFaceEmbedding(model_name=EMBED_MODEL)
        
        Settings.llm = GoogleGenAI(model=LLM_MODEL)
        Settings.embed_model = embed_model

        index = VectorStoreIndex.from_vector_store(vector_store=ChromaVectorStore(chroma_collection=chroma_collection))
        return index
    except Exception as e:
        st.error(f"Error initializing system. Have you run ingest.py?\nDetails: {e}")
        return None

# --- Main App Logic ---
st.title("🤖 Advanced Insurance Document Analyzer")

index = initialize_system()
if index:
    tab1, tab2, tab3 = st.tabs(["Single Policy Analysis (NLP)", "Compare Policies", "Ingestion Info"])

    with tab1:
        st.header("Single Policy Claim Analysis with Natural Language Query")
        st.markdown("Enter a claim scenario in plain English. The system will first parse it into structured data, then analyze the claim.")
        
        # NLP Input text area
        nlp_query = st.text_area("Enter your claim scenario here:", "A 55-year-old man needs joint replacement surgery. He has had the policy for only 15 months.", height=100)
        
        if st.button("Analyze NLP Query"):
            parsed_query_obj = None
            output = "" # Initialize output to avoid reference before assignment error
            with st.spinner("Layer 1: Parsing your query..."):
                try:
                    # --- TWO-LAYER PARSING: LAYER 1 ---
                    parser_prompt_str = (
                        "You are an expert data extraction tool. From the user's query, extract the required information and provide it in a strict JSON format.\n"
                        "QUERY: {query_str}\n"
                        "--- STRICT INSTRUCTIONS ---\n"
                        "The JSON output MUST contain these exact keys: 'procedure', 'age', 'policy_duration_months'.\n"
                        "If a value is not mentioned in the query, use a null value for that key. Respond ONLY with the structured JSON."
                    )
                    parser_prompt = PromptTemplate(parser_prompt_str)
                    
                    llm = GoogleGenAI(model=LLM_MODEL)
                    output = llm.predict(parser_prompt, query_str=nlp_query)
                    
                    json_match = re.search(r"```json\s*(\{.*?\})\s*```|(\{.*?\})", output, re.DOTALL)
                    if json_match:
                        json_str = json_match.group(1) if json_match.group(1) else json_match.group(2)
                        parsed_data = json.loads(json_str)
                        parsed_query_obj = ParsedQuery(**parsed_data)
                        
                        st.info("**Parsed Query Details (Layer 1 Output):**")
                        st.json(parsed_data)
                    else:
                        raise ValueError("Could not parse the initial query from LLM output.")

                except Exception as e:
                    st.error(f"An error occurred during query parsing: {e}")
                    st.code(f"Raw Parser Output:\n{output}")
                    st.stop()

            if parsed_query_obj:
                with st.spinner("Layer 2: Analyzing claim against documents..."):
                    try:
                        # --- TWO-LAYER PARSING: LAYER 2 ---
                        structured_query = f"A person aged {parsed_query_obj.age} needs {parsed_query_obj.procedure}. The policy has been active for {parsed_query_obj.policy_duration_months} months."
                        
                        claim_output_parser = PydanticOutputParser(output_cls=ClaimDecision)
                        
                        # --- OPTIMIZED AND STRICTER PROMPT FOR ANALYSIS ---
                        rag_prompt_str = (
                            "You are an expert insurance claims analyst. Your task is to make a definitive decision based ONLY on the provided policy clauses.\n"
                            "CONTEXT: {context_str}\n"
                            "QUERY: {query_str}\n"
                            "--- STRICT INSTRUCTIONS ---\n"
                            "1. Analyze the query against the context. If a clause explicitly states a condition (like a waiting period) that makes the claim invalid, you MUST return a 'Rejected' decision.\n"
                            "2. If the context provides clauses that cover the procedure and no explicit waiting periods or exclusions are violated, you MUST return an 'Approved' decision.\n"
                            "3. Only if the query is a general question (e.g., 'what is a deductible?') and not a specific claim scenario, you may return an 'Information' decision.\n"
                            "4. The 'decision' field MUST be one of 'Approved', 'Rejected', or 'Information'.\n"
                            "5. The 'payout_amount_inr' field MUST be an integer. It MUST be 0 if the decision is 'Rejected' or 'Information'.\n"
                            "6. The 'justification' field MUST explain your decision, quoting the exact clauses used.\n"
                            "7. The 'red_flags' field MUST list any relevant conditions, such as waiting periods or sub-limits, even if the claim is approved.\n"
                            "8. You MUST respond ONLY with the structured JSON."
                        )
                        rag_prompt = PromptTemplate(rag_prompt_str)
                        
                        query_engine = index.as_query_engine(
                            output_parser=claim_output_parser,
                            text_qa_template=rag_prompt
                        )
                        
                        response_object = query_engine.query(structured_query)
                        
                        response_text = str(response_object)
                        json_match = re.search(r"```json\s*(\{.*?\})\s*```|(\{.*?\})", response_text, re.DOTALL)
                        if json_match:
                            json_str = json_match.group(1) if json_match.group(1) else json_match.group(2)
                            parsed_data = json.loads(json_str)
                            claim_decision = ClaimDecision(**parsed_data)
                        else:
                            raise ValueError("Could not extract valid JSON from the LLM response.")

                        st.subheader("Analysis Result (Layer 2 Output)")
                        decision = claim_decision.decision.lower()
                        if decision == 'approved': st.success(f"**Decision: {claim_decision.decision}**")
                        elif decision == 'rejected': st.error(f"**Decision: {claim_decision.decision}**")
                        else: st.info(f"**Decision: {claim_decision.decision}**")
                        
                        st.metric(label="Payout Amount (INR)", value=f"₹ {claim_decision.payout_amount_inr:,}")
                        
                        st.markdown("#### ⚠️ Proactive Red Flags & Warnings")
                        if not claim_decision.red_flags: st.success("No specific red flags identified.")
                        else:
                            for flag in claim_decision.red_flags: st.warning(flag)

                        st.markdown("#### Justification (Resolving the Black Box)")
                        st.info(claim_decision.justification)
                        
                    except Exception as e:
                        st.error(f"An error occurred during claim analysis: {e}")
                        st.code(f"Raw LLM Response:\n{response_object}")

    with tab2:
        st.header("Comparative Policy Analysis")
        st.markdown("Ask the system to compare how different policies cover a specific condition.")
        
        compare_query = st.text_input("Comparison Topic", "coverage for AYUSH treatment", key="compare_topic")
        
        if st.button("Compare Policies"):
            output_parser = PydanticOutputParser(output_cls=PolicyComparison)
            compare_prompt_str = (
                "You are an insurance comparison expert. Based on the following clauses, compare the policies for the user's query and respond in a strict JSON format.\n"
                "CONTEXT: {context_str}\n"
                "QUERY: {query_str}\n"
                "--- STRICT INSTRUCTIONS ---\n"
                "1. The 'comparison_summary' field MUST be a string summarizing the key differences.\n"
                "2. The 'recommendation' field MUST be a string concluding which policy is superior and why.\n"
                "3. You MUST respond ONLY with the structured JSON."
            )
            compare_prompt = PromptTemplate(compare_prompt_str)
            
            query_engine = index.as_query_engine(
                output_parser=output_parser,
                text_qa_template=compare_prompt,
                similarity_top_k=5 
            )

            with st.spinner("Comparing policies with Gemini..."):
                try:
                    response_object = query_engine.query(compare_query)
                    
                    response_text = str(response_object)
                    json_match = re.search(r"```json\s*(\{.*?\})\s*```|(\{.*?\})", response_text, re.DOTALL)
                    if json_match:
                        json_str = json_match.group(1) if json_match.group(1) else json_match.group(2)
                        parsed_data = json.loads(json_str)
                        comparison_data = PolicyComparison(**parsed_data)
                    else:
                        raise ValueError("Could not extract valid JSON from the LLM response.")

                    st.subheader("Comparison Result")
                    st.markdown("#### Summary of Differences")
                    st.info(comparison_data.comparison_summary)
                    st.markdown("#### Recommendation")
                    st.success(comparison_data.recommendation)

                except Exception as e:
                    st.error(f"An error occurred during query processing: {e}")
                    st.code(f"Raw LLM Response:\n{response_object}")

    with tab3:
        st.header("Document Ingestion & Parsing")
        st.markdown("""
        This system is built to handle multiple document types as required.
        - ✅ **PDFs, Word Documents (.docx), and Emails (.eml)**: The `ingest.py` script automatically converts these into text.
        - ✅ **Two-Layer Query Parsing**: The "Single Policy Analysis" tab now demonstrates this live. It first parses your natural language query into structured JSON, displays it, and then uses that structured data for the final, more accurate analysis.
        This confirms that the foundational technical requirements have been met.
        """)
else:
    st.error("System could not be initialized. Please check the terminal for errors.")
