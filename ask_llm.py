# ask_llm.py
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage

# Initialize Gemini LLM via LangChain
llm = ChatGoogleGenerativeAI(
    model="gemini-2.0-flash",   # or "gemini-1.5-pro" for higher accuracy
    google_api_key="AIzaSyDSCeIIXEGLMFHgDbBRArSqpc7KU1E9Y5Y"
)

def ask_question(context_path, question):
    # Read context file
    with open(context_path, "r", encoding="utf-8") as f:
        context = f.read()

    # Build prompt
    prompt = f"""
You are analyzing a CCTV video. Use the following info:

{context}

Now answer this question: {question}
"""

    # Send request
    response = llm.invoke([HumanMessage(content=prompt)])

    # Print model output
    print("💬 Answer:", response.content)


# Example usage:
# ask_question("context.txt", "Is there any suspicious activity in the video?")
