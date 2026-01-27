# Meeting Insights Agent

A **multi-agent AI system** that ingests meeting notes from across Biohub's interdisciplinary teams and surfaces **high-impact cross-functional insights** that would otherwise go unnoticed.

## Overview

Biohub operates at the intersection of frontier AI and frontier biology. This agent connects dots between scientific discussions, engineering decisions, and strategic conversations to accelerate Biohub's mission to cure or prevent all disease.

## Architecture

```
     START (Meeting Note Ingestion)
       |
   [Parallel]
   /   |   \
  /    |    \
EntityAgent  TopicAgent  ActionAgent
(extracts    (classifies  (identifies
research     domains &    decisions &
entities)    themes)      follow-ups)
  \    |    /
   \   |   /
   [Converge]
       |
   InsightAgent
(cross-meeting synthesis)
       |
      END
```

### Agents

| Agent | Purpose | Tools |
|-------|---------|-------|
| **EntityAgent** | Extracts research entities (genes, proteins, AI models, datasets) | `extract_research_entities` |
| **TopicAgent** | Classifies scientific domains and Biohub themes | `classify_topics` |
| **ActionAgent** | Identifies decisions, blockers, and follow-ups | `extract_action_items` |
| **InsightAgent** | Synthesizes cross-meeting connections using RAG | `find_cross_meeting_connections` |

## Features

### 1. Meeting Ingestion
Process meeting notes to extract structured insights:
- Research entities (genes, proteins, models, datasets)
- Scientific domain classification
- Decisions, blockers, and follow-up items
- Cross-meeting connections

### 2. Cross-Meeting RAG
Vector-based semantic search across all processed meetings to find:
- Research synergies between teams
- Recurring blocker patterns
- Novel connections across work streams

### 3. OKR-Aligned Scoring
Configure organizational goals to prioritize high-impact insights that align with company priorities.

### 4. Insight Queries
Natural language queries to explore connections:
- "What connections exist between imaging work and AI model training?"
- "Which teams mentioned data pipeline delays this month?"

## Quickstart

### 1. Requirements
- Python 3.10+
- OpenAI API key (for LLM and embeddings)

### 2. Configure Environment
```bash
cd backend
cp .env.example .env
# Add your OPENAI_API_KEY to .env
```

### 3. Install Dependencies
```bash
cd backend
pip install -r requirements.txt
```

### 4. Run
```bash
cd ..
./start.sh
# or
cd backend && uvicorn main:app --reload --port 8000
```

### 5. Open
- **Frontend**: http://localhost:8000
- **API Docs**: http://localhost:8000/docs

## API Endpoints

### `POST /ingest-meeting`
Ingest and process a meeting.

```json
{
  "meeting_id": "2026-01-26-imaging-standup",
  "meeting_type": "standup",
  "team": "cryosem",
  "participants": ["dr.smith", "eng.jones"],
  "notes": "Discussed new CryoSEM blockface algorithm showing 40% improvement...",
  "date": "2026-01-26"
}
```

### `POST /ingest-goals`
Configure organizational goals for insight scoring.

```json
{
  "goals": [
    {"id": "g1", "title": "Build AI models to predict cell behavior", "priority": 1},
    {"id": "g2", "title": "Advance imaging technologies", "priority": 2}
  ],
  "quarter": "Q1-2026"
}
```

### `POST /query-insights`
Query for cross-meeting insights.

```json
{
  "query": "What connections exist between imaging and AI model training?",
  "time_range": "30d",
  "teams": ["cryosem", "ai-models"]
}
```

### `GET /meetings`
List all processed meetings.

### `GET /goals`
List configured organizational goals.

### `GET /health`
Health check with processing stats.

## Environment Variables

| Variable | Description | Required |
|----------|-------------|----------|
| `OPENAI_API_KEY` | OpenAI API key for LLM and embeddings | Yes* |
| `OPENROUTER_API_KEY` | Alternative: OpenRouter API key | Yes* |
| `ENABLE_RAG` | Enable vector search (default: 1) | No |
| `ARIZE_SPACE_ID` | Arize observability space ID | No |
| `ARIZE_API_KEY` | Arize API key for tracing | No |

*One of OPENAI_API_KEY or OPENROUTER_API_KEY is required.

## Teams

Preconfigured teams for Biohub:
- `ai-models` - AI/ML model development
- `cryosem` - CryoSEM imaging
- `therapeutics` - Therapeutic development
- `inflammation` - Inflammation sensing
- `immune-programming` - Immune cell engineering
- `data-platform` - Data infrastructure
- `leadership` - Executive/leadership

## Meeting Types

- `standup` - Daily standups
- `all-hands` - Team-wide meetings
- `1:1` - One-on-one meetings
- `cross-functional` - Multi-team meetings

## Observability

When Arize credentials are configured, the system traces:
- All agent executions
- Tool calls and durations
- RAG retrieval operations
- Processing times

View traces at https://app.arize.com

## Development

### Test Mode
Set `TEST_MODE=1` to use mock LLM responses for development.

### Project Structure
```
├── backend/
│   ├── main.py           # FastAPI app, agents, and API endpoints
│   ├── requirements.txt  # Python dependencies
│   └── data/             # Data storage
├── frontend/
│   └── index.html        # Web UI
├── start.sh              # Startup script
└── README.md
```

## Future Roadmap

### Phase 2: Data Source Integrations
- Google Docs connector
- Zoom transcript ingestion
- Slack thread integration

### Phase 3: Proactive Notifications
- Slack push for high-impact insights
- Email digest for weekly summaries
- @mention tagging for relevant participants

## License

Internal use only - Biohub
