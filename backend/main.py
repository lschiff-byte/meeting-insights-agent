from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel
from typing import Optional, List, Dict, Any
import os
import time
import json
from datetime import datetime
from pathlib import Path
from dotenv import load_dotenv, find_dotenv
load_dotenv(find_dotenv())

# Minimal observability via Arize/OpenInference (optional)
try:
    from arize.otel import register
    from openinference.instrumentation.langchain import LangChainInstrumentor
    from openinference.instrumentation.litellm import LiteLLMInstrumentor
    from openinference.instrumentation import using_prompt_template, using_metadata, using_attributes
    from opentelemetry import trace
    _TRACING = True
except Exception:
    def using_prompt_template(**kwargs):  # type: ignore
        from contextlib import contextmanager
        @contextmanager
        def _noop():
            yield
        return _noop()
    def using_metadata(*args, **kwargs):  # type: ignore
        from contextlib import contextmanager
        @contextmanager
        def _noop():
            yield
        return _noop()
    def using_attributes(*args, **kwargs):  # type: ignore
        from contextlib import contextmanager
        @contextmanager
        def _noop():
            yield
        return _noop()
    _TRACING = False

# LangGraph + LangChain
from langgraph.graph import StateGraph, END, START
from langgraph.prebuilt import ToolNode
from typing_extensions import TypedDict, Annotated
import operator
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_core.tools import tool
from langchain_core.documents import Document
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import InMemoryVectorStore
import httpx


# =============================================================================
# REQUEST/RESPONSE MODELS
# =============================================================================

class MeetingRequest(BaseModel):
    """Request model for ingesting a meeting."""
    meeting_id: str
    meeting_type: str  # standup, all-hands, 1:1, cross-functional
    team: str  # cryosem, ai-models, therapeutics, leadership, etc.
    participants: List[str]
    notes: str
    date: str  # ISO format: 2026-01-26
    # Optional tracking fields
    session_id: Optional[str] = None
    user_id: Optional[str] = None


class MeetingResponse(BaseModel):
    """Response after processing a meeting."""
    meeting_id: str
    entities: List[Dict[str, Any]]
    topics: List[str]
    action_items: List[Dict[str, Any]]
    insights: List[Dict[str, Any]]
    processing_time_ms: int


class GoalRequest(BaseModel):
    """Request model for ingesting organizational goals/OKRs."""
    goals: List[Dict[str, Any]]  # [{id, title, priority, description?}]
    quarter: str  # Q1-2026


class GoalResponse(BaseModel):
    """Response after ingesting goals."""
    goals_count: int
    quarter: str
    message: str


class InsightQueryRequest(BaseModel):
    """Request model for querying insights."""
    query: str
    time_range: Optional[str] = "30d"  # 7d, 30d, 90d, all
    teams: Optional[List[str]] = None
    limit: Optional[int] = 10


class InsightQueryResponse(BaseModel):
    """Response for insight queries."""
    query: str
    insights: List[Dict[str, Any]]
    related_meetings: List[Dict[str, Any]]
    processing_time_ms: int


# =============================================================================
# LLM INITIALIZATION
# =============================================================================

def _init_llm():
    """Initialize the LLM with test mode support."""
    class _Fake:
        def __init__(self):
            pass
        def bind_tools(self, tools):
            return self
        def invoke(self, messages):
            class _Msg:
                content = "Test response"
                tool_calls: List[Dict[str, Any]] = []
            return _Msg()

    if os.getenv("TEST_MODE"):
        return _Fake()
    if os.getenv("OPENAI_API_KEY"):
        return ChatOpenAI(model="gpt-4o-mini", temperature=0.3, max_tokens=2000)
    elif os.getenv("OPENROUTER_API_KEY"):
        return ChatOpenAI(
            api_key=os.getenv("OPENROUTER_API_KEY"),
            base_url="https://openrouter.ai/api/v1",
            model=os.getenv("OPENROUTER_MODEL", "openai/gpt-4o-mini"),
            temperature=0.3,
        )
    else:
        raise ValueError("Please set OPENAI_API_KEY or OPENROUTER_API_KEY in your .env")


llm = _init_llm()


# =============================================================================
# IN-MEMORY STORAGE (Replace with database in production)
# =============================================================================

# Store processed meetings for RAG retrieval
MEETINGS_STORE: List[Dict[str, Any]] = []

# Store organizational goals for high-impact scoring
GOALS_STORE: List[Dict[str, Any]] = []

# Feature flag for RAG
ENABLE_RAG = os.getenv("ENABLE_RAG", "1").lower() not in {"0", "false", "no"}


# =============================================================================
# MEETING RETRIEVER (RAG for Cross-Meeting Insights)
# =============================================================================

class MeetingRetriever:
    """Retrieves relevant meetings using vector similarity search.
    
    Enables cross-meeting insight discovery by finding semantically
    similar discussions across different teams and time periods.
    """
    
    def __init__(self):
        self._embeddings: Optional[OpenAIEmbeddings] = None
        self._vectorstore: Optional[InMemoryVectorStore] = None
        self._docs: List[Document] = []
        
        if ENABLE_RAG and not os.getenv("TEST_MODE"):
            try:
                model = os.getenv("OPENAI_EMBED_MODEL", "text-embedding-3-small")
                self._embeddings = OpenAIEmbeddings(model=model)
                self._vectorstore = InMemoryVectorStore(embedding=self._embeddings)
            except Exception:
                pass

    def add_meeting(self, meeting: Dict[str, Any]) -> None:
        """Add a processed meeting to the vector store."""
        if not self._vectorstore or not ENABLE_RAG:
            return
            
        # Create document content with rich context
        content_parts = [
            f"Meeting: {meeting.get('meeting_id', 'unknown')}",
            f"Team: {meeting.get('team', 'unknown')}",
            f"Type: {meeting.get('meeting_type', 'unknown')}",
            f"Date: {meeting.get('date', 'unknown')}",
            f"Notes: {meeting.get('notes', '')}",
        ]
        
        # Add extracted entities
        entities = meeting.get("entities", [])
        if entities:
            entity_text = ", ".join([e.get("name", "") for e in entities])
            content_parts.append(f"Entities: {entity_text}")
        
        # Add topics
        topics = meeting.get("topics", [])
        if topics:
            content_parts.append(f"Topics: {', '.join(topics)}")
        
        content = "\n".join(content_parts)
        
        metadata = {
            "meeting_id": meeting.get("meeting_id"),
            "team": meeting.get("team"),
            "meeting_type": meeting.get("meeting_type"),
            "date": meeting.get("date"),
            "participants": meeting.get("participants", []),
            "entities": entities,
            "topics": topics,
        }
        
        doc = Document(page_content=content, metadata=metadata)
        self._docs.append(doc)
        
        try:
            self._vectorstore.add_documents([doc])
        except Exception:
            pass

    def retrieve(
        self, 
        query: str, 
        teams: Optional[List[str]] = None,
        time_range: Optional[str] = None,
        k: int = 5
    ) -> List[Dict[str, Any]]:
        """Retrieve relevant meetings based on semantic similarity.
        
        Args:
            query: Search query
            teams: Filter by team names
            time_range: Filter by time range (7d, 30d, 90d, all)
            k: Number of results
            
        Returns:
            List of relevant meeting chunks with metadata
        """
        if not ENABLE_RAG or not self._vectorstore:
            return self._keyword_fallback(query, teams, k)
        
        try:
            retriever = self._vectorstore.as_retriever(search_kwargs={"k": k * 2})
            docs = retriever.invoke(query)
        except Exception:
            return self._keyword_fallback(query, teams, k)
        
        # Post-filter by teams if specified
        results = []
        for doc in docs:
            if teams:
                doc_team = doc.metadata.get("team", "").lower()
                if not any(t.lower() in doc_team for t in teams):
                    continue
            
            results.append({
                "content": doc.page_content,
                "metadata": doc.metadata,
            })
            
            if len(results) >= k:
                break
        
        return results

    def _keyword_fallback(
        self, 
        query: str, 
        teams: Optional[List[str]], 
        k: int
    ) -> List[Dict[str, Any]]:
        """Fallback to keyword matching when embeddings unavailable."""
        query_terms = query.lower().split()
        
        def score(doc: Document) -> int:
            s = 0
            content_lower = doc.page_content.lower()
            for term in query_terms:
                if term in content_lower:
                    s += 1
            if teams:
                doc_team = doc.metadata.get("team", "").lower()
                if any(t.lower() in doc_team for t in teams):
                    s += 2
            return s
        
        scored = [(score(doc), doc) for doc in self._docs]
        scored.sort(key=lambda x: x[0], reverse=True)
        
        results = []
        for s, doc in scored[:k]:
            if s > 0:
                results.append({
                    "content": doc.page_content,
                    "metadata": doc.metadata,
                })
        return results


# Initialize global retriever
MEETING_RETRIEVER = MeetingRetriever()


# =============================================================================
# AGENT TOOLS
# =============================================================================

@tool
def extract_research_entities(text: str) -> str:
    """Extract research entities like genes, proteins, models, datasets from text."""
    # This is a placeholder - in production, use NER or structured extraction
    prompt = f"""Extract research entities from this text. 
    Categories: genes, proteins, cell_types, diseases, ai_models, datasets, techniques, compounds.
    
    Text: {text[:2000]}
    
    Return as JSON list: [{{"name": "...", "type": "...", "context": "..."}}]"""
    
    response = llm.invoke([
        SystemMessage(content="You are a biomedical NER expert. Extract entities precisely."),
        HumanMessage(content=prompt),
    ])
    return response.content


@tool
def classify_topics(text: str) -> str:
    """Classify the scientific domains and themes discussed."""
    prompt = f"""Classify the main topics in this meeting text.
    
    Domain categories: ai_models, imaging, therapeutics, inflammation, immune_system, 
    data_infrastructure, research_methods, leadership, operations.
    
    Text: {text[:2000]}
    
    Return as JSON: {{"primary_topics": [...], "secondary_topics": [...], "biohub_priorities": [...]}}"""
    
    response = llm.invoke([
        SystemMessage(content="You are a scientific domain classifier for a biotech research org."),
        HumanMessage(content=prompt),
    ])
    return response.content


@tool
def extract_action_items(text: str) -> str:
    """Extract decisions, blockers, and follow-up items from meeting notes."""
    prompt = f"""Extract action items from this meeting text.
    
    Categories:
    - decisions: Choices that were made
    - blockers: Issues preventing progress
    - follow_ups: Tasks or items to address later
    - deadlines: Any mentioned timelines
    
    Text: {text[:2000]}
    
    Return as JSON: {{"decisions": [...], "blockers": [...], "follow_ups": [...], "deadlines": [...]}}"""
    
    response = llm.invoke([
        SystemMessage(content="You are an expert at extracting actionable items from meeting notes."),
        HumanMessage(content=prompt),
    ])
    return response.content


@tool 
def find_cross_meeting_connections(
    current_meeting: str, 
    related_meetings: str,
    goals: str
) -> str:
    """Find connections between current meeting and previous meetings."""
    prompt = f"""Analyze connections between meetings and organizational goals.
    
    Current Meeting:
    {current_meeting[:1500]}
    
    Related Previous Meetings:
    {related_meetings[:1500]}
    
    Organizational Goals:
    {goals[:500]}
    
    Identify:
    1. Research synergies: How topics connect across teams
    2. Blocker patterns: Common issues mentioned
    3. Goal alignment: How discussions align with org priorities
    4. Novel connections: Surprising links between different work streams
    
    Return as JSON: {{
        "synergies": [...],
        "blocker_patterns": [...],
        "goal_alignments": [...],
        "novel_connections": [...],
        "high_impact_score": 1-10,
        "recommended_actions": [...]
    }}"""
    
    response = llm.invoke([
        SystemMessage(content="You are a strategic analyst finding hidden connections in research discussions."),
        HumanMessage(content=prompt),
    ])
    return response.content


# =============================================================================
# MEETING STATE
# =============================================================================

class MeetingState(TypedDict):
    """State for the meeting processing pipeline."""
    messages: Annotated[List[BaseMessage], operator.add]
    meeting_request: Dict[str, Any]
    entities: Optional[str]
    topics: Optional[str]
    actions: Optional[str]
    insights: Optional[str]
    tool_calls: Annotated[List[Dict[str, Any]], operator.add]


# =============================================================================
# AGENTS
# =============================================================================

def entity_agent(state: MeetingState) -> MeetingState:
    """Extract research entities from meeting notes."""
    req = state["meeting_request"]
    notes = req.get("notes", "")
    team = req.get("team", "unknown")
    
    prompt_t = (
        "You are an entity extraction specialist for {team} team meetings.\n"
        "Extract all research entities (genes, proteins, AI models, datasets, techniques) from the notes.\n"
        "Be thorough and precise. Use the extract_research_entities tool."
    )
    vars_ = {"team": team}
    
    messages = [SystemMessage(content=prompt_t.format(**vars_))]
    messages.append(HumanMessage(content=f"Meeting notes:\n{notes}"))
    
    tools = [extract_research_entities]
    agent = llm.bind_tools(tools)
    
    calls: List[Dict[str, Any]] = []
    
    with using_attributes(tags=["entity", "extraction"]):
        if _TRACING:
            current_span = trace.get_current_span()
            if current_span:
                current_span.set_attribute("metadata.agent_type", "entity")
                current_span.set_attribute("metadata.team", team)
        
        with using_prompt_template(template=prompt_t, variables=vars_, version="v1"):
            res = agent.invoke(messages)
    
    if getattr(res, "tool_calls", None):
        for c in res.tool_calls:
            calls.append({"agent": "entity", "tool": c["name"], "args": c.get("args", {})})
        
        tool_node = ToolNode(tools)
        tr = tool_node.invoke({"messages": [res]})
        out = tr["messages"][-1].content if tr["messages"] else res.content
    else:
        out = res.content
    
    return {"messages": [SystemMessage(content=out)], "entities": out, "tool_calls": calls}


def topic_agent(state: MeetingState) -> MeetingState:
    """Classify scientific domains and themes."""
    req = state["meeting_request"]
    notes = req.get("notes", "")
    meeting_type = req.get("meeting_type", "unknown")
    
    prompt_t = (
        "You are a topic classifier for a {meeting_type} meeting.\n"
        "Classify the scientific domains and themes discussed.\n"
        "Identify alignment with Biohub priorities. Use the classify_topics tool."
    )
    vars_ = {"meeting_type": meeting_type}
    
    messages = [SystemMessage(content=prompt_t.format(**vars_))]
    messages.append(HumanMessage(content=f"Meeting notes:\n{notes}"))
    
    tools = [classify_topics]
    agent = llm.bind_tools(tools)
    
    calls: List[Dict[str, Any]] = []
    
    with using_attributes(tags=["topic", "classification"]):
        if _TRACING:
            current_span = trace.get_current_span()
            if current_span:
                current_span.set_attribute("metadata.agent_type", "topic")
                current_span.set_attribute("metadata.meeting_type", meeting_type)
        
        with using_prompt_template(template=prompt_t, variables=vars_, version="v1"):
            res = agent.invoke(messages)
    
    if getattr(res, "tool_calls", None):
        for c in res.tool_calls:
            calls.append({"agent": "topic", "tool": c["name"], "args": c.get("args", {})})
        
        tool_node = ToolNode(tools)
        tr = tool_node.invoke({"messages": [res]})
        out = tr["messages"][-1].content if tr["messages"] else res.content
    else:
        out = res.content
    
    return {"messages": [SystemMessage(content=out)], "topics": out, "tool_calls": calls}


def action_agent(state: MeetingState) -> MeetingState:
    """Identify decisions, blockers, and follow-ups."""
    req = state["meeting_request"]
    notes = req.get("notes", "")
    participants = req.get("participants", [])
    
    prompt_t = (
        "You are an action item extractor.\n"
        "Identify decisions made, blockers mentioned, and follow-up tasks.\n"
        "Participants: {participants}\n"
        "Use the extract_action_items tool."
    )
    vars_ = {"participants": ", ".join(participants)}
    
    messages = [SystemMessage(content=prompt_t.format(**vars_))]
    messages.append(HumanMessage(content=f"Meeting notes:\n{notes}"))
    
    tools = [extract_action_items]
    agent = llm.bind_tools(tools)
    
    calls: List[Dict[str, Any]] = []
    
    with using_attributes(tags=["action", "extraction"]):
        if _TRACING:
            current_span = trace.get_current_span()
            if current_span:
                current_span.set_attribute("metadata.agent_type", "action")
                current_span.set_attribute("metadata.participant_count", len(participants))
        
        with using_prompt_template(template=prompt_t, variables=vars_, version="v1"):
            res = agent.invoke(messages)
    
    if getattr(res, "tool_calls", None):
        for c in res.tool_calls:
            calls.append({"agent": "action", "tool": c["name"], "args": c.get("args", {})})
        
        tool_node = ToolNode(tools)
        tr = tool_node.invoke({"messages": [res]})
        out = tr["messages"][-1].content if tr["messages"] else res.content
    else:
        out = res.content
    
    return {"messages": [SystemMessage(content=out)], "actions": out, "tool_calls": calls}


def insight_agent(state: MeetingState) -> MeetingState:
    """Synthesize cross-meeting insights."""
    req = state["meeting_request"]
    meeting_id = req.get("meeting_id", "unknown")
    team = req.get("team", "unknown")
    notes = req.get("notes", "")
    
    # Retrieve related meetings from vector store
    related_meetings = MEETING_RETRIEVER.retrieve(notes[:500], k=3)
    related_text = "\n\n".join([m["content"] for m in related_meetings]) if related_meetings else "No previous meetings found."
    
    # Get organizational goals
    goals_text = json.dumps(GOALS_STORE[:5]) if GOALS_STORE else "No organizational goals configured."
    
    # Gather outputs from parallel agents
    entities_out = state.get("entities", "")
    topics_out = state.get("topics", "")
    actions_out = state.get("actions", "")
    
    prompt_t = (
        "You are a strategic insight synthesizer for Biohub.\n"
        "Analyze the current meeting in context of related meetings and organizational goals.\n"
        "Find high-impact connections that would otherwise go unnoticed.\n\n"
        "Current Meeting ({meeting_id} - {team}):\n"
        "Entities: {entities}\n"
        "Topics: {topics}\n"
        "Actions: {actions}\n\n"
        "Use the find_cross_meeting_connections tool with the meeting context."
    )
    vars_ = {
        "meeting_id": meeting_id,
        "team": team,
        "entities": entities_out[:400] if entities_out else "None extracted",
        "topics": topics_out[:400] if topics_out else "None classified",
        "actions": actions_out[:400] if actions_out else "None identified",
    }
    
    messages = [SystemMessage(content=prompt_t.format(**vars_))]
    
    tools = [find_cross_meeting_connections]
    agent = llm.bind_tools(tools)
    
    calls: List[Dict[str, Any]] = []
    
    with using_attributes(tags=["insight", "synthesis"]):
        if _TRACING:
            current_span = trace.get_current_span()
            if current_span:
                current_span.set_attribute("metadata.agent_type", "insight")
                current_span.set_attribute("metadata.related_meetings_count", len(related_meetings))
        
        with using_prompt_template(template=prompt_t, variables=vars_, version="v1"):
            # Prepare tool arguments
            current_context = f"Meeting {meeting_id} ({team}):\n{notes[:1000]}"
            
            # Direct tool invocation for cross-meeting analysis
            tool_result = find_cross_meeting_connections.invoke({
                "current_meeting": current_context,
                "related_meetings": related_text,
                "goals": goals_text,
            })
            out = tool_result
            calls.append({
                "agent": "insight", 
                "tool": "find_cross_meeting_connections",
                "args": {"current_meeting": meeting_id, "related_count": len(related_meetings)}
            })
    
    return {"messages": [SystemMessage(content=out)], "insights": out, "tool_calls": calls}


# =============================================================================
# GRAPH BUILDER
# =============================================================================

def build_meeting_graph():
    """Build the LangGraph workflow for meeting processing."""
    g = StateGraph(MeetingState)
    
    g.add_node("entity_node", entity_agent)
    g.add_node("topic_node", topic_agent)
    g.add_node("action_node", action_agent)
    g.add_node("insight_node", insight_agent)
    
    # Run entity, topic, and action agents in parallel
    g.add_edge(START, "entity_node")
    g.add_edge(START, "topic_node")
    g.add_edge(START, "action_node")
    
    # All three feed into insight agent
    g.add_edge("entity_node", "insight_node")
    g.add_edge("topic_node", "insight_node")
    g.add_edge("action_node", "insight_node")
    
    g.add_edge("insight_node", END)
    
    return g.compile()


# =============================================================================
# FASTAPI APPLICATION
# =============================================================================

app = FastAPI(
    title="Meeting Insights Agent",
    description="AI-powered cross-meeting insight discovery for Biohub",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def serve_frontend():
    """Serve the frontend UI."""
    here = os.path.dirname(__file__)
    path = os.path.join(here, "..", "frontend", "index.html")
    if os.path.exists(path):
        return FileResponse(path)
    return {"message": "Meeting Insights Agent API - see /docs for endpoints"}


@app.get("/health")
def health():
    """Health check endpoint."""
    return {
        "status": "healthy", 
        "service": "meeting-insights-agent",
        "meetings_processed": len(MEETINGS_STORE),
        "goals_configured": len(GOALS_STORE),
    }


# Initialize tracing once at startup
if _TRACING:
    try:
        space_id = os.getenv("ARIZE_SPACE_ID")
        api_key = os.getenv("ARIZE_API_KEY")
        if space_id and api_key:
            tp = register(space_id=space_id, api_key=api_key, project_name="meeting-insights-agent")
            LangChainInstrumentor().instrument(tracer_provider=tp, include_chains=True, include_agents=True, include_tools=True)
            LiteLLMInstrumentor().instrument(tracer_provider=tp, skip_dep_check=True)
    except Exception:
        pass


@app.post("/ingest-meeting", response_model=MeetingResponse)
def ingest_meeting(req: MeetingRequest):
    """Ingest and process a meeting, extracting entities, topics, and insights."""
    start_time = time.time()
    
    graph = build_meeting_graph()
    
    state = {
        "messages": [],
        "meeting_request": req.model_dump(),
        "tool_calls": [],
    }
    
    # Execute the agent pipeline
    attrs_kwargs = {}
    if req.session_id:
        attrs_kwargs["session_id"] = req.session_id
    if req.user_id:
        attrs_kwargs["user_id"] = req.user_id
    
    with using_attributes(**attrs_kwargs):
        out = graph.invoke(state)
    
    # Parse agent outputs
    entities = []
    topics = []
    action_items = []
    insights = []
    
    try:
        entities_raw = out.get("entities", "")
        if entities_raw:
            # Try to parse JSON from the response
            import re
            json_match = re.search(r'\[.*\]', entities_raw, re.DOTALL)
            if json_match:
                entities = json.loads(json_match.group())
    except Exception:
        pass
    
    try:
        topics_raw = out.get("topics", "")
        if topics_raw:
            import re
            json_match = re.search(r'\{.*\}', topics_raw, re.DOTALL)
            if json_match:
                topics_data = json.loads(json_match.group())
                topics = topics_data.get("primary_topics", []) + topics_data.get("secondary_topics", [])
    except Exception:
        pass
    
    try:
        actions_raw = out.get("actions", "")
        if actions_raw:
            import re
            json_match = re.search(r'\{.*\}', actions_raw, re.DOTALL)
            if json_match:
                action_items = json.loads(json_match.group())
    except Exception:
        pass
    
    try:
        insights_raw = out.get("insights", "")
        if insights_raw:
            import re
            json_match = re.search(r'\{.*\}', insights_raw, re.DOTALL)
            if json_match:
                insights = [json.loads(json_match.group())]
    except Exception:
        pass
    
    # Store the processed meeting
    processed_meeting = {
        **req.model_dump(),
        "entities": entities,
        "topics": topics,
        "action_items": action_items,
        "insights": insights,
        "processed_at": datetime.now().isoformat(),
    }
    MEETINGS_STORE.append(processed_meeting)
    
    # Add to vector store for future retrieval
    MEETING_RETRIEVER.add_meeting(processed_meeting)
    
    processing_time = int((time.time() - start_time) * 1000)
    
    return MeetingResponse(
        meeting_id=req.meeting_id,
        entities=entities,
        topics=topics,
        action_items=action_items if isinstance(action_items, list) else [action_items],
        insights=insights,
        processing_time_ms=processing_time,
    )


@app.post("/ingest-goals", response_model=GoalResponse)
def ingest_goals(req: GoalRequest):
    """Ingest organizational goals/OKRs for high-impact scoring."""
    global GOALS_STORE
    
    # Replace existing goals for the quarter
    GOALS_STORE = [
        {**goal, "quarter": req.quarter}
        for goal in req.goals
    ]
    
    return GoalResponse(
        goals_count=len(GOALS_STORE),
        quarter=req.quarter,
        message=f"Successfully ingested {len(req.goals)} goals for {req.quarter}",
    )


@app.post("/query-insights", response_model=InsightQueryResponse)
def query_insights(req: InsightQueryRequest):
    """Query for insights across meetings."""
    start_time = time.time()
    
    # Retrieve relevant meetings
    related_meetings = MEETING_RETRIEVER.retrieve(
        query=req.query,
        teams=req.teams,
        time_range=req.time_range,
        k=req.limit or 10,
    )
    
    # Generate insight summary using LLM
    if related_meetings:
        meetings_context = "\n\n".join([m["content"] for m in related_meetings])
        goals_context = json.dumps(GOALS_STORE[:3]) if GOALS_STORE else "No goals configured"
        
        prompt = f"""Based on these meeting summaries, answer the query and identify insights.

Query: {req.query}

Meeting Summaries:
{meetings_context[:3000]}

Organizational Goals:
{goals_context}

Provide:
1. Direct answer to the query
2. Key connections found across meetings
3. Alignment with organizational goals
4. Recommended follow-up actions"""

        response = llm.invoke([
            SystemMessage(content="You are a strategic analyst for Biohub, helping connect insights across meetings."),
            HumanMessage(content=prompt),
        ])
        
        insights = [{
            "summary": response.content,
            "query": req.query,
            "meetings_analyzed": len(related_meetings),
        }]
    else:
        insights = [{
            "summary": "No relevant meetings found for this query.",
            "query": req.query,
            "meetings_analyzed": 0,
        }]
    
    processing_time = int((time.time() - start_time) * 1000)
    
    return InsightQueryResponse(
        query=req.query,
        insights=insights,
        related_meetings=[
            {"meeting_id": m["metadata"].get("meeting_id"), "team": m["metadata"].get("team")}
            for m in related_meetings
        ],
        processing_time_ms=processing_time,
    )


@app.get("/meetings")
def list_meetings(team: Optional[str] = None, limit: int = 20):
    """List processed meetings, optionally filtered by team."""
    meetings = MEETINGS_STORE
    
    if team:
        meetings = [m for m in meetings if m.get("team", "").lower() == team.lower()]
    
    return {
        "meetings": meetings[-limit:],
        "total": len(meetings),
    }


@app.get("/goals")
def list_goals():
    """List configured organizational goals."""
    return {
        "goals": GOALS_STORE,
        "count": len(GOALS_STORE),
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
