import os
import sys
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.messages import HumanMessage, AIMessage

# Load environment variables from .env file
load_dotenv()

# Retrieve API key and Model Name from environment
api_key = os.getenv("GEMINI_API_KEY")
model_name = os.getenv("MODEL_NAME", "gemini-3.5-flash")

if not api_key:
    print("Error: GEMINI_API_KEY not found in environment or .env file.")
    sys.exit(1)

# Initialize Google Generative AI chat model with temperature=0.0
llm = ChatGoogleGenerativeAI(
    model=model_name,
    google_api_key=api_key,
    temperature=0.0,
)

# Chat prompt template with system instruction, conversation history, and human question
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are an HR Assistant for Enso Group."),
    MessagesPlaceholder("history"),
    ("human", "{question}"),
])

# Output parser to clean model response into plain text
parser = StrOutputParser()

# LCEL chain: prompt -> llm -> parser
chain = prompt | llm | parser

# In-memory history list to store HumanMessage and AIMessage objects
history = []


def main():
    print("=" * 60)
    print(" Enso Group HR Policy Assistant (Phase 1: Memory Chatbot)")
    print(" Type your question below, or type 'quit' / 'exit' to end.")
    print("=" * 60)

    while True:
        try:
            question = input("\nYou: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nExiting. Goodbye!")
            break

        if not question:
            continue

        if question.lower() in {"quit", "exit"}:
            print("Session ended. Have a great day!")
            break

        try:
            # Invoke the LCEL chain with question and conversation history
            response = chain.invoke({
                "question": question,
                "history": history,
            })

            print(f"\nHR Assistant: {response}")

            # Store user and assistant messages to preserve context for future turns
            history.append(HumanMessage(content=question))
            history.append(AIMessage(content=response))

        except Exception as e:
            print(f"\nError processing request: {e}")


if __name__ == "__main__":
    main()
