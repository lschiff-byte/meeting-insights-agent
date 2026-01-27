# Meeting Insights Agent - Implementation Specification

## Overview
This document outlines the architecture of the Meeting Insights Agent, a multi-agent system that processes meeting notes and surfaces high-impact cross-functional insights for Biohub.

## System Architecture

### Agent Graph Structure
The system uses LangGraph to orchestrate four specialized agents that work together to process meetings and discover insights:

1. **EntityAgent** - Extracts research entities (genes, proteins, AI models, datasets)
2. **TopicAgent** - Classifies scientific domains and themes
3. **ActionAgent** - Identifies decisions, blockers, and follow-ups
4. **InsightAgent** - Synthesizes cross-meeting connections

### Execution Flow
```
     START (Meeting Note Ingestion)
       |
   [Parallel]
   /   |   \
  /    |    \
Entity  Topic  Action
Agent   Agent  Agent
  \     |    /
   \    |   /
   [Converge]
       |
   InsightAgent
       |
      END
```

## Key Components

### 1. Data Models

#### MeetingRequest
```python
class MeetingRequest(BaseModel):
    meeting_id: str           # Unique identifier
    meeting_type: str         # standup, all-hands, 1:1, cross-functional
    team: str                 # ai-models, cryosem, therapeutics, etc.
    participants: List[str]   # List of attendee identifiers
    notes: str                # Meeting notes content
    date: str                 # ISO format date
```

#### MeetingState
```python
class MeetingState(TypedDict):
    messages: Annotated[List[BaseMessage], operator.add]
    meeting_request: Dict[str, Any]
    entities: Optional[str]    # EntityAgent output
    topics: Optional[str]      # TopicAgent output
    actions: Optional[str]     # ActionAgent output
    insights: Optional[str]    # InsightAgent output
    tool_calls: Annotated[List[Dict[str, Any]], operator.add]
```

### 2. Agent Implementations

#### EntityAgent
Extracts research entities from meeting notes:
- Genes and proteins
- AI models and architectures
- Datasets and data sources
- Techniques and methods
- Compounds and therapeutics

**Tool:** `extract_research_entities`

#### TopicAgent
Classifies scientific domains:
- Primary topics (main discussion areas)
- Secondary topics (related mentions)
- Biohub priority alignment

**Categories:** ai_models, imaging, therapeutics, inflammation, immune_system, data_infrastructure, research_methods, leadership, operations

**Tool:** `classify_topics`

#### ActionAgent
Extracts actionable items:
- Decisions made
- Blockers identified
- Follow-up tasks
- Deadlines mentioned

**Tool:** `extract_action_items`

#### InsightAgent
Synthesizes cross-meeting connections:
- Research synergies between teams
- Blocker patterns across meetings
- Goal alignment scoring
- Novel connections discovery

**Tool:** `find_cross_meeting_connections`

### 3. Meeting Retriever (RAG)

The `MeetingRetriever` class enables semantic search across all processed meetings:

```python
class MeetingRetriever:
    def add_meeting(self, meeting: Dict) -> None:
        """Add processed meeting to vector store."""
        
    def retrieve(self, query: str, teams: List[str], 
                 time_range: str, k: int) -> List[Dict]:
        """Retrieve relevant meetings via semantic search."""
        
    def _keyword_fallback(self, query: str, teams: List[str], 
                          k: int) -> List[Dict]:
        """Fallback when embeddings unavailable."""
```

**Vector Store Schema:**
- `content`: Meeting summary with entities and topics
- `metadata`: meeting_id, team, date, participants, entities, topics

### 4. OKR/Goals Integration

Goals are ingested via `/ingest-goals` and used for high-impact scoring:

```python
GOALS_STORE: List[Dict[str, Any]] = [
    {"id": "g1", "title": "Build AI models to predict cell behavior", "priority": 1},
    {"id": "g2", "title": "Advance imaging technologies", "priority": 2},
    ...
]
```

The InsightAgent uses goals to:
1. Score insight relevance (1-10 scale)
2. Identify goal-aligned connections
3. Prioritize cross-team synergies

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/ingest-meeting` | POST | Process and store a meeting |
| `/ingest-goals` | POST | Configure organizational goals |
| `/query-insights` | POST | Query cross-meeting insights |
| `/meetings` | GET | List processed meetings |
| `/goals` | GET | List configured goals |
| `/health` | GET | Health check with stats |

## Performance Characteristics

### Parallel Execution
- EntityAgent, TopicAgent, and ActionAgent run in parallel
- InsightAgent waits for all three to complete
- Typical processing time: 3-8 seconds per meeting

### RAG Performance
- Embedding model: `text-embedding-3-small`
- Vector store: In-memory (InMemoryVectorStore)
- Fallback: Keyword matching when embeddings unavailable

## Observability

### Arize Integration
When configured, traces include:
- Agent execution spans
- Tool call metadata
- RAG retrieval operations
- Processing times

### Span Attributes
```python
# Per-agent attributes
current_span.set_attribute("metadata.agent_type", "entity")
current_span.set_attribute("metadata.team", team)

# InsightAgent specific
current_span.set_attribute("metadata.related_meetings_count", count)
```

## Storage

### Current (Phase 1)
- In-memory storage for meetings and goals
- Data resets on server restart

### Future (Production)
- PostgreSQL for meeting metadata
- Pinecone/Weaviate for vector embeddings
- Redis for caching

## Configuration

### Environment Variables
```bash
# Required (one of)
OPENAI_API_KEY=sk-...
OPENROUTER_API_KEY=...

# Optional
ENABLE_RAG=1                    # Enable vector search
OPENAI_EMBED_MODEL=text-embedding-3-small
ARIZE_SPACE_ID=...              # Observability
ARIZE_API_KEY=...
TEST_MODE=1                     # Use mock LLM
```

## Development Commands

```bash
# Start server (dev mode)
cd backend && uvicorn main:app --reload --port 8000

# Run with production settings
cd backend && uvicorn main:app --host 0.0.0.0 --port 8000

# Test API
curl -X POST http://localhost:8000/ingest-meeting \
  -H "Content-Type: application/json" \
  -d '{"meeting_id":"test-1","meeting_type":"standup","team":"ai-models","participants":["dev"],"notes":"Test meeting notes","date":"2026-01-26"}'
```

## Future Enhancements

### Phase 2: Data Source Integrations
- Google Docs API connector
- Zoom transcript ingestion
- Slack thread integration

### Phase 3: Proactive Notifications
- Slack webhook for Tier 1 insights
- Email digest service
- Participant @mention resolution

### Scalability Improvements
- Async agent execution
- Database persistence
- Request queuing
- Rate limiting
