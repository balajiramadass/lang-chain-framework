import streamlit as st
import requests

# Set page configuration
st.set_page_config(page_title="Feedback Analyzer", layout="centered")

st.title("Customer Feedback Analyzer")
st.markdown("Extract structured data from raw text using AI.")

# UI Components
provider = st.selectbox("Select AI Model", ["openai", "ollama"])
raw_text = st.text_area("Paste customer feedback here:", height=150)

if st.button("Analyze Feedback"):
    if raw_text.strip() == "":
        st.warning("Please enter some text.")
    else:
        with st.spinner("Analyzing via backend API..."):
            # Call the FastAPI endpoint
            payload = {
                "raw_text": raw_text,
                "provider": provider
            }
            try:
                response = requests.post("http://127.0.0.1:8000/api/extract", json=payload)
                response.raise_for_status() # Raise an exception for HTTP errors
                
                data = response.json()
                
                # Display results cleanly
                st.success("Extraction Complete!")
                
                col1, col2 = st.columns(2)
                col1.metric("Sentiment", data.get("sentiment"))
                col2.metric("Urgency Score (1-5)", data.get("urgency_score"))
                
                st.subheader("Key Issues Identified:")
                # Backend may return 'key_issue' or 'key_issues' depending on schema
                issues = data.get("key_issues") or data.get("key_issue") or []
                for issue in issues:
                    st.write(f"- {issue}")
                    
            except requests.exceptions.RequestException as e:
                st.error(f"Failed to connect to backend: {e}")