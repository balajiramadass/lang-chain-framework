from langchain_openai import ChatOpenAI
from langchain_community.chat_models import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from app.models.schemas import ModelProvider, CustomerFeedback

def calculate_urgency_score(feedback: CustomerFeedback) -> int:
    """Calculate urgency score based on sentiment and issues found."""
    score = 1
    
    # Base score on sentiment
    if feedback.sentiment == "Negative":
        score = 4
    elif feedback.sentiment == "Neutral":
        score = 2
    else:  # Positive
        score = 1
    
    # Adjust based on number and type of issues
    if feedback.key_issue:
        issue_count = len(feedback.key_issue)
        
        # Critical keywords that bump urgency to max
        critical_keywords = {"fraud", "scam", "dishonest", "refused", "crash", "broken", "unsafe", "security", "critical", "urgent", "severe", "worst", "not working"}
        has_critical = any(
            keyword in issue.lower() 
            for issue in feedback.key_issue 
            for keyword in critical_keywords
        )
        
        if has_critical:
            score = 5
        elif issue_count >= 3:
            score = min(score + 2, 5)
        elif issue_count >= 1:
            score = min(score + 1, 4)
    
    return max(1, min(5, score))  # Ensure score is between 1-5

def extract_issues_from_text(text: str) -> list[str]:
    """Fallback: extract potential issues from raw text if LLM misses them."""
    issues = []
    text_lower = text.lower()
    
    # Common issue patterns to look for
    patterns = {
        "fraud": ["fraud", "scam", "dishonest", "misleading"],
        "billing": ["charged", "overcharged", "refused refund", "refund", "money"],
        "quality": ["tiny", "small", "poor quality", "damaged", "broken"],
        "staff": ["staff", "front desk", "rude", "unhelpful"],
        "false advertising": ["photos", "misleading", "fake", "not as described"],
        "safety": ["unsafe", "dangerous", "shady", "sketchy"],
    }
    
    for issue_type, keywords in patterns.items():
        if any(keyword in text_lower for keyword in keywords):
            # Check if there's already a similar issue in the list
            if not any(issue_type.lower() in issue.lower() for issue in issues):
                # Extract a relevant phrase from the text
                for keyword in keywords:
                    if keyword in text_lower:
                        issues.append(f"{issue_type.replace('_', ' ').title()} issue detected")
                        break
    
    return issues[:5]  # Limit to 5 issues

def process_feedback(text: str, provider: ModelProvider) -> CustomerFeedback:
    if provider == ModelProvider.OPENAI:
        llm = ChatOpenAI(model="gpt-4o", temperature=0)
    elif provider == ModelProvider.OLLAMA:
        llm = ChatOllama(model="llama3", temperature=0)
    else:
        raise ValueError("Unsupported provider")

    structured_llm = llm.with_structured_output(CustomerFeedback)
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", """You are an expert data extractor for customer feedback analysis. Your PRIMARY job is to identify and extract ALL issues.

CRITICAL RULE: NEVER return an empty key_issues list unless the customer says "no problems", "everything perfect", "highly satisfied", or similar positive-only statements.

INSTRUCTIONS FOR KEY_ISSUES (MOST IMPORTANT):
1. ALWAYS look for: problems, complaints, concerns, broken features, delays, unclear instructions, quality issues, fraud, overcharging, misleading information, dishonesty
2. Extract EVERY issue mentioned, even if scattered throughout the text
3. Look for both explicit complaints AND implied problems
4. Even in negative feedback with multiple issues, extract them ALL
5. Include fraud/dishonest behavior, billing issues, false advertising, safety concerns
6. List each issue as a concise, clear statement

EXAMPLES OF WHAT TO EXTRACT:
- Input: "Charged us for 2 nights, refused refund, photos fake, rooms tiny, front desk dishonest, area shady"
  → key_issues: ["Overcharged and refused refund", "Misleading photos", "Rooms too small", "Dishonest staff requesting direct payment", "Shady area"]
- Input: "App crashes, lost my data, customer support ignored me"
  → key_issues: ["App crashes frequently", "Data loss", "Poor customer support"]
- Input: "Great product, arrived late"
  → key_issues: ["Late delivery"]
- Input: "Perfect! Excellent service!"
  → key_issues: []

INSTRUCTIONS FOR URGENCY_SCORE (1-5 scale):
1. Score 5 (CRITICAL): Fraud, security issues, safety hazards, major defects, or multiple severe issues with negative sentiment
2. Score 4 (HIGH): Important issues like overcharging, significant quality problems, dishonesty, or strong negative sentiment with multiple issues
3. Score 3 (MEDIUM): Moderate issues like minor delays, cosmetic problems, or mixed sentiment
4. Score 2 (LOW): Minor issues in mostly positive feedback
5. Score 1 (MINIMAL): No issues or purely positive feedback

Score based on:
- Severity of issues (fraud/safety=highest)
- Sentiment (negative=higher urgency)
- Number of issues (multiple=higher urgency)
- Keywords: "fraud", "crash", "broken", "unsafe", "security", "critical", "urgent", "worst", "dishonest", "refused", "scam" = higher scores"""),
        ("user", "{text}")
    ])
    print(prompt)
    
    extraction_chain = prompt | structured_llm
    result = extraction_chain.invoke({"text": text})
    
    # Debug: print raw response
    print(f"DEBUG: Input text: {text}")
    print(f"DEBUG: LLM Response type: {type(result)}")
    print(f"DEBUG: LLM Response: {result}")
    
    # Ensure result is a CustomerFeedback instance
    if isinstance(result, dict):
        result = CustomerFeedback(**result)
    
    print(f"DEBUG: Key issue from LLM: {result.key_issue}")
    print(f"DEBUG: Original urgency_score: {result.urgency_score}")
    
    # Fallback: if LLM returned empty key_issues but sentiment is negative, extract from raw text
    if not result.key_issue and result.sentiment == "Negative":
        print("DEBUG: LLM returned no issues but sentiment is negative. Using fallback extraction...")
        result.key_issue = extract_issues_from_text(text)
        print(f"DEBUG: Fallback extracted issues: {result.key_issue}")
    
    # Calculate urgency score based on issues and sentiment
    # This ensures urgency_score is never just the default value
    calculated_score = calculate_urgency_score(result)
    result.urgency_score = calculated_score
    
    print(f"DEBUG: Calculated urgency_score: {result.urgency_score}")
    
    return result