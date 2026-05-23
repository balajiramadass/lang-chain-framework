import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
import os
from dotenv import load_dotenv

load_dotenv()

app = FastAPI(title="Extractify")

class CustomerFeedback(BaseModel):
    sentiment: str = Field(description="Must be exactly 'Positive', 'Negative', 'Neutral'")
    key_issue: list[str] = Field(description="List of specific problems mentioned, empty list if none")
    urgency_score: int = Field(ge=1, le=5, description="1 is low priority, 5 is critical")

class FeedbackRequest(BaseModel):
    raw_text: str

llm = ChatOpenAI(model="gpt-4o", temperature=0)
structured_llm = llm.with_structured_output(CustomerFeedback)

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are an expert data extractor. Analyze the customer feedback and extract the details"),
    ("user", "{text}")
])

extraction_chain = prompt | structured_llm

@app.post("/api/extract", response_model=CustomerFeedback)
async def extract_feedback(request: FeedbackRequest):
    try:
        result = extraction_chain.invoke({"text": request.raw_text})
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    

if __name__ == "__main__":
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)