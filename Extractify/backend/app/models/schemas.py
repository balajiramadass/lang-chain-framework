from pydantic import BaseModel, Field
from enum import Enum
from typing import Literal

class ModelProvider(str, Enum):
    OPENAI="openai"
    OLLAMA="ollama"

class CustomerFeedback(BaseModel):
    # Literal physically restricts the AI from returning anything else
    sentiment: Literal["Positive", "Negative", "Neutral"] = Field(
        description="The overall sentiment."
    )
    
    # Always include key issues - make it required to force LLM to populate
    key_issue: list[str] = Field(
        default_factory=list,
        description="MUST include a list of ALL problems, complaints, concerns, or suggestions. Examples: 'Packaging damaged', 'Arrived late', 'Instructions unclear', 'App crashed', 'Poor quality'. If customer mentions ANY issue, list them here. Only use empty list if absolutely NO problems mentioned."
    )
    
    # Default to 1, but will be overwritten by post-processing calculation
    urgency_score: int = Field(
        default=1,
        ge=1, 
        le=5, 
        description="1 is low priority (no issues), 5 is critical (severe issues). Calculated based on sentiment, issue severity, and number of issues."
    )
class FeedbackRequest(BaseModel):
    raw_text: str
    provider: ModelProvider = ModelProvider.OPENAI