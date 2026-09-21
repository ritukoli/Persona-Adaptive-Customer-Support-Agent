from langchain_cohere.chat_models import ChatCohere
from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from pydantic import Field, BaseModel
from typing import Literal, List, Optional
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

load_dotenv()

app = FastAPI()

# Allow browser-based clients to call this. Tighten allow_origins in production.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class Persona(BaseModel):
    persona: Literal["Technical Expert", "Frustrated User", "Business Executive", "Other"] = Field(
        description="""
Identify the customer persona based on tone and language style.

Technical Expert: Uses technical terminology and detailed system-level questions.

Frustrated User: Shows dissatisfaction, urgency, or emotional distress.

Business Executive: Focuses on ROI, timelines, and business impact.

Other: Does not clearly match the above.
"""
    )


class Details(BaseModel):
    product_area: str = Field(description="The product area mentioned by the user.")
    urgency_level: Literal["low", "medium", "high"] = Field(
        description="The urgency level of the issue."
    )
    account_id: str = Field(
        description="The account ID if mentioned, otherwise return 'Not Provided'."
    )
    issue_summary: str = Field(
        description="A short summary of the user's issue."
    )
    sentiment: Literal["calm", "frustrated", "angry"] = Field(
        description="The emotional tone of the user."
    )
    customer_type: str = Field(
        description="Type of customer if identifiable, else 'Unknown'."
    )
    needs_human: bool = Field(
        description="True if escalation to human agent is required, else False."
    )


# --- Request/response schemas for the HTTP API ---

class ChatTurn(BaseModel):
    role: Literal["human", "ai"]
    content: str


class ChatRequest(BaseModel):
    query: str
    history: Optional[List[ChatTurn]] = None  # client sends back prior turns each call


class ChatResponse(BaseModel):
    response: str
    history: List[ChatTurn]
    persona: str
    sentiment: str
    needs_human: bool


model = ChatCohere(model="command-a-03-2025")

structured_model1 = model.with_structured_output(Persona)
structured_model2 = model.with_structured_output(Details)

parser = StrOutputParser()


knowledge_base = {
    "refund": "Refunds are processed within 5-7 business days after approval.",
    "api": "Our API supports REST architecture with OAuth2 authentication.",
    "pricing": "We offer Basic, Pro, and Enterprise plans with scalable features.",
    "login": "You can reset your password using the 'Forgot Password' option.",
    "billing": "Please verify your payment method and ensure sufficient balance."
}


def retrieve_kb(query: str) -> str:
    for key in knowledge_base:
        if key in query.lower():
            return knowledge_base[key]
    return "We are reviewing your request and will assist you shortly."


prompt = ChatPromptTemplate.from_messages([
    ("system", """
You are a Persona-Adaptive AI Customer Support Agent for a SaaS company.

You will be given:

Persona
Product Area
Urgency Level
Issue Summary
Sentiment
Needs Human (True/False)
Retrieved Knowledge

Instructions:

1. Adapt tone based on persona:

Technical Expert: detailed and precise.
Frustrated User: empathetic and calming.
Business Executive: concise and outcome-focused.
Other: professional and helpful.

2. If sentiment is frustrated or angry → acknowledge emotion first.

3. If urgency is high reassure fast handling.

4. If Needs Human is True clearly mention escalation to human specialist.

5. Use the retrieved knowledge when relevant.

6. Keep response under 200 words.

7. Do NOT mention internal metadata or classification.

8. Return only the final customer-facing response.
"""),
    MessagesPlaceholder(variable_name="chat_history"),
    ("human", "{query}")
])

chain = prompt | model | parser


def _to_lc_messages(history: Optional[List[ChatTurn]]):
    messages = []
    if not history:
        return messages
    for turn in history:
        if turn.role == "human":
            messages.append(HumanMessage(content=turn.content))
        else:
            messages.append(AIMessage(content=turn.content))
    return messages


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.post("/api/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    human_query = req.query

    result1 = structured_model1.invoke(human_query)
    result2 = structured_model2.invoke(human_query)

    kb_answer = retrieve_kb(human_query)

    escalation_flag = (
        result2.needs_human
        or result2.sentiment == "angry"
        or "cancel" in human_query.lower()
        or "complaint" in human_query.lower()
    )

    final_query = ""
    final_query += f"Persona -> {result1.persona}\n"
    final_query += f"Product Area -> {result2.product_area}\n"
    final_query += f"Urgency Level -> {result2.urgency_level}\n"
    final_query += f"Issue Summary -> {result2.issue_summary}\n"
    final_query += f"Sentiment -> {result2.sentiment}\n"
    final_query += f"Needs Human -> {escalation_flag}\n"
    final_query += f"Retrieved Knowledge -> {kb_answer}\n\n"
    final_query += human_query

    chat_history = _to_lc_messages(req.history)
    chat_history.append(HumanMessage(content=final_query))

    result = chain.invoke({
        "chat_history": chat_history,
        "query": final_query
    })

    # Build the history to hand back to the client (store the raw query,
    # not the metadata-stuffed final_query, so it stays clean on the next turn)
    updated_history = list(req.history or [])
    updated_history.append(ChatTurn(role="human", content=human_query))
    updated_history.append(ChatTurn(role="ai", content=result))

    return ChatResponse(
        response=result,
        history=updated_history,
        persona=result1.persona,
        sentiment=result2.sentiment,
        needs_human=escalation_flag,
    )


# Local dev only — Vercel calls `app` directly and never runs this block.
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
