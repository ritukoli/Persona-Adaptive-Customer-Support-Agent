# Persona-Adaptive AI Customer Support Agent

This project implements an AI-powered customer support agent that analyzes user queries, identifies the customer's persona and issue details, retrieves relevant knowledge base information, and generates a personalized response.

The objective of this project is to build an AI-based customer support assistant that adapts its response style based on the user's persona and issue context. The system uses structured output from large language models to identify customer personas, extract issue details, retrieve knowledge base information, and generate appropriate responses.

## How to Run the Project

Steps:
Clone or download the project.

Create a virtual environment: ```python -m venv venv ```

Activate the environment Windows: ```venv\Scripts\activate```

Install dependencies: ```pip install -r requirements.txt```

Add your API key in a .env file : ```COHERE_API_KEY=MXHyio4zMl2SraO1ORXqOY7BTCvtxr8nluXCKyBA```

Run the project: ```python main.py```

## Technologies Used

Python
LangChain
Cohere 
Pydantic
python-dotenv
keyword knowledge base retrieval

## System Architecture

User Query
   ->
Persona Detection
   ->
Issue Detail Extraction
   ->
Knowledge Base Retrieval
   ->
Response Generation
   ->
Human Escalation Decision
  ->
Final AI Response

Brief explanation:

The user enters a query.

The system classifies the customer persona.

Structured data is extracted from the query.

The system retrieves relevant information from a knowledge base.


The response is generated based on persona, sentiment, urgency, and knowledge base data.


