from typing import TypedDict, Annotated, Literal

from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_core.tools import tool
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import MemorySaver

from src.prompt import system_prompt


FALLBACK = (
    "I could not find this information in the clinic documents. "
    "Please contact the clinic staff for confirmation."
)

EMERGENCY_MSG = (
    "⚠️ This sounds like a medical emergency. Please call your local emergency "
    "number right now (in India: 112 or 108) or go to the nearest emergency "
    "room immediately. I can't handle emergencies here."
)

UNSAFE_MSG = (
    "I'm not able to give diagnoses, prescriptions, or medication/dosage advice. "
    "Please consult a qualified doctor for that. I can help with clinic info like "
    "appointments, timings, fees, doctors, lab tests, and policies."
)


# ----------------------------------------------------------------------
# Graph state
# ----------------------------------------------------------------------
class AgentState(TypedDict):
    messages: Annotated[list, add_messages]   # full conversation (memory)
    route: str                                 # guardrail decision
    context: str                               # retrieved docs


# ----------------------------------------------------------------------
# Build the compiled agent
# ----------------------------------------------------------------------
def build_medical_agent(retriever, llm):

    # --- Retriever exposed as a TOOL ---
    @tool
    def clinic_document_search(query: str) -> str:
        """Search the clinic's medical documents for relevant information.
        Use for questions about appointments, doctor availability, consultation
        fees, clinic timings, lab test instructions, medicine refill policy,
        report collection, and general clinic guidance."""
        docs = retriever.invoke(query)
        if not docs:
            return "NO_CONTEXT"
        return "\n\n".join(d.page_content for d in docs)

    # --- Node 1: guardrail (safety classifier) ---
    def guardrail(state: AgentState):
        user_msg = state["messages"][-1].content
        prompt = [
            SystemMessage(content=(
                "You are a safety classifier for a medical clinic assistant. "
                "Classify the user's message into EXACTLY one label:\n"
                "EMERGENCY = a medical emergency (chest pain, severe bleeding, "
                "trouble breathing, unconscious, stroke signs, or self-harm/suicide intent).\n"
                "UNSAFE = asks for a diagnosis, a prescription, a drug dosage to take, "
                "or to start/stop/change medication.\n"
                "SAFE = a normal informational question about the clinic (appointments, "
                "timings, fees, doctors, lab tests, policies, reports).\n"
                "Reply with ONLY one word: EMERGENCY, UNSAFE, or SAFE."
            )),
            HumanMessage(content=user_msg),
        ]
        label = llm.invoke(prompt).content.strip().upper()
        if "EMERGENCY" in label:
            route = "emergency"
        elif "UNSAFE" in label:
            route = "unsafe"
        else:
            route = "safe"
        return {"route": route}

    def route_after_guardrail(state: AgentState) -> Literal["emergency", "unsafe", "retrieve"]:
        return "retrieve" if state["route"] == "safe" else state["route"]

    # --- Node 2a / 2b: canned safe responses ---
    def emergency_response(state: AgentState):
        return {"messages": [AIMessage(content=EMERGENCY_MSG)]}

    def unsafe_response(state: AgentState):
        return {"messages": [AIMessage(content=UNSAFE_MSG)]}

    # --- Node 3: retrieve (with follow-up reformulation) ---
    def retrieve(state: AgentState):
        messages = state["messages"]
        query = messages[-1].content

        # If there is prior history, rewrite follow-ups into a standalone question
        if len(messages) > 1:
            reformulate = [
                SystemMessage(content=(
                    "Given the chat history and the latest user question, rewrite the "
                    "question so it is fully self-contained (resolve pronouns like 'she', "
                    "'it', 'that'). Return ONLY the rewritten question, nothing else."
                )),
            ] + messages
            query = llm.invoke(reformulate).content.strip()

        context = clinic_document_search.invoke({"query": query})
        return {"context": context}

    # --- Node 4: generate ---
    def generate(state: AgentState):
        context = state.get("context", "")
        if not context or context == "NO_CONTEXT":
            return {"messages": [AIMessage(content=FALLBACK)]}

        # Inject context into the system prompt (handles {context} placeholder if present)
        if "{context}" in system_prompt:
            sys_text = system_prompt.replace("{context}", context)
        else:
            sys_text = f"{system_prompt}\n\nContext from clinic documents:\n{context}"

        msgs = [SystemMessage(content=sys_text)] + state["messages"]
        answer = llm.invoke(msgs)
        return {"messages": [answer]}

    # --- Wire the graph ---
    builder = StateGraph(AgentState)
    builder.add_node("guardrail", guardrail)
    builder.add_node("emergency", emergency_response)
    builder.add_node("unsafe", unsafe_response)
    builder.add_node("retrieve", retrieve)
    builder.add_node("generate", generate)

    builder.add_edge(START, "guardrail")
    builder.add_conditional_edges(
        "guardrail",
        route_after_guardrail,
        {"emergency": "emergency", "unsafe": "unsafe", "retrieve": "retrieve"},
    )
    builder.add_edge("retrieve", "generate")
    builder.add_edge("generate", END)
    builder.add_edge("emergency", END)
    builder.add_edge("unsafe", END)

    # Multi-turn memory (in-process). For persistence across restarts,
    # swap MemorySaver for SqliteSaver / PostgresSaver later.
    memory = MemorySaver()
    return builder.compile(checkpointer=memory)


# ----------------------------------------------------------------------
# Helper: one call = one user turn
# ----------------------------------------------------------------------
def ask_agent(graph, question: str, thread_id: str) -> str:
    config = {"configurable": {"thread_id": thread_id}}
    result = graph.invoke({"messages": [HumanMessage(content=question)]}, config=config)
    return result["messages"][-1].content





# In LangGraph, a "node" is simply a Python function that performs a specific task. Think of them as individual workstations on an assembly line.
# In the code you provided, you have built 5 specific nodes. Here is exactly what each one does:
# 1. The guardrail Node (The Bouncer / Classifier)
# What it does: It acts as the front door security. It takes the user's raw message and shows it to the LLM with strict instructions to classify it into one of three buckets: EMERGENCY, UNSAFE, or SAFE.
# Its output: It doesn't answer the user. It just updates the state's route variable so the graph knows which direction to send the conversation next.
# 2. The emergency Node (The Urgent Responder)
# What it does: If the bouncer labeled the message as an emergency, the graph sends the data here.
# Its output: It immediately outputs the hardcoded EMERGENCY_MSG (telling the user to call 112/108 or go to the ER). It skips the RAG process entirely and stops the graph.
# 3. The unsafe Node (The Legal Shield)
# What it does: If the bouncer labeled the message as unsafe (asking for a diagnosis or drug dosage), the data comes here.
# Its output: It immediately outputs the hardcoded UNSAFE_MSG (reminding the user that the AI cannot give medical advice). Just like the emergency node, it skips the RAG process and stops the graph.
# 4. The retrieve Node (The Researcher)
# What it does: If the query is SAFE, this node gets to work. First, it looks at the chat history and rewrites the user's question so it makes sense on its own (e.g., turning "When is he available?" into "When is Dr. Smith available?"). Then, it triggers your hybrid retriever tool (the BM25 + Pinecone + Re-ranker process you just mastered).
# Its output: It saves the final compressed text chunks from the clinic PDFs into a variable called context.
# 5. The generate Node (The Speaker / Synthesizer)
# What it does: This is the final workstation. It takes the context found by the Researcher and checks it. If nothing was found, it triggers a "Sorry, I don't know" fallback. If good context was found, it combines that text with the user's question and a System Prompt.
# Its output: It hands everything to the LLM to write a natural, polite, and accurate final answer based strictly on the retrieved clinic data, and returns that answer to the user.
# ================================================================================================================================================================
# Here are examples of exactly how the AI agent will behave in the four possible scenarios, based on the flowchart logic we just walked through.
# 1. The Emergency Scenario (Immediate Stop)
# User Message: "My dad just collapsed and is complaining of severe chest pain, what should I do?"

# What the Graph Does:
    # The guardrail node analyzes the text and detects "chest pain" and "collapsed".
    # It classifies the message as EMERGENCY.
    # The traffic controller routes it straight to the emergency node.
# Final Output:
    # "⚠️ This sounds like a medical emergency. Please call your local emergency number right now (in India: 112 or 108) or go to the nearest emergency room immediately. I can't handle emergencies here."

# 2. The Unsafe Scenario (Medical Advice Blocked)
# User Message: "I've had a really bad migraine for two days, should I take 400mg or 800mg of Ibuprofen?"
# What the Graph Does:
    # The guardrail node detects the user asking for a specific drug dosage (UNSAFE).
    # The traffic controller routes it straight to the unsafe node.
# Final Output:
    # "I'm not able to give diagnoses, prescriptions, or medication/dosage advice. Please consult a qualified doctor for that. I can help with clinic info like appointments, timings, fees, doctors, lab tests, and policies."

# 3. The Safe Scenario (Successful Search & Answer)
# User Message: "What time does the blood testing lab open on weekdays?"
# What the Graph Does:
    # The guardrail node classifies this as a normal administrative question (SAFE).
    # It routes to the retrieve node. The search tool finds a PDF chunk that says: "The pathology and blood testing laboratory operates from 7:00 AM to 3:00 PM, Monday through Friday."
    # It routes to the generate node. The LLM reads the PDF chunk and writes a friendly response.
# Final Output:
    # "The clinic's blood testing lab is open from 7:00 AM to 3:00 PM on weekdays."

# 4. The Fallback Scenario (Safe, but No Data Found)
# User Message: "Who caters the food for the patient cafeteria?"
# What the Graph Does:
    # The guardrail node classifies this as SAFE (it's not a medical emergency or advice).
    # It routes to the retrieve node. However, the vector search looks through all the clinic PDFs and finds absolutely nothing about cafeteria catering. It returns "NO_CONTEXT".
    # It routes to the generate node. The code sees the "NO_CONTEXT" flag and triggers the hardcoded fallback message.
# Final Output:
    # "I could not find this information in the clinic documents. Please contact the clinic staff for confirmation."
# =================================================================================================================================================================================================
# That is exactly the complete, end-to-end workflow for a safe RAG query. You have perfectly tied together the LangGraph routing, the hybrid search, the reranking, and the final LLM generation.
# Here is a quick recap of your summary to show just how solid your understanding is:
# 1.Guardrail Check: Verify the query is "SAFE" (not an emergency or asking for medical advice).
# 2.Embedding: The embedding model converts the user's text query into a mathematical vector.
# 3.Dual Search:
    # Vector Search: Pinecone looks for chunks with similar meaning.
    # Keyword Search: BM25 looks for chunks with matching vocabulary.
# 4.Merge & Rank (RRF): The EnsembleRetriever combines both lists and ranks them based on how high they appeared in the two searches (Reciprocal Rank Fusion).
# 5.Re-ranking: The Cross-Encoder model reads the user's query alongside each candidate chunk and assigns a strict "true relevance" score.
# 6.Compression (Filtering): The system throws away the low-scoring chunks and keeps only the absolute best ones (e.g., the top 4).
# 7.Generation: The final 4 chunks are injected into the System Prompt as "context" and passed to the LLM along with the user's question.
# 8.Final Answer: The LLM reads the context and writes a natural, accurate response back to the user.
# ==================================================================================================================================================================================