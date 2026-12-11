# Deep Research (LangChain + LangGraph)

An agent that researches a topic on the web over several rounds and writes a cited Markdown report.

```
START -> plan -> research x N (parallel) -> reflect --gaps--> research x N ...
                                              |
                                              +--enough--> write_report -> END
```

1. **plan**: splits the topic into focused sub-questions, each with search queries.
2. **research**: one parallel branch per sub-question (LangGraph `Send`). Each branch searches, scrapes the pages, and pulls out findings with citations.
3. **reflect**: checks the notes for gaps and either starts another round of follow-up questions or stops (limited by `--depth`).
4. **write_report**: a stronger model writes the final report. Citations are numbered across all sources and a Sources list is added at the end.

## Setup

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
copy .env.example .env   # then add OPENAI_API_KEY (and optionally TAVILY_API_KEY)
```

## Usage

```powershell
.venv\Scripts\python -m deep_research "How are solid-state batteries progressing toward commercialization?"
.venv\Scripts\python -m deep_research "..." --breadth 5 --depth 3
.venv\Scripts\python -m deep_research "..." --model openai:gpt-5 --writer-model openai:gpt-5   # use full GPT-5 for every stage
```

Reports are saved to `reports/<topic>.md`.

| Option | Env var | Default |
|---|---|---|
| `--model` | `DR_MODEL` | `openai:gpt-5-mini` |
| `--writer-model` | `DR_WRITER_MODEL` | `openai:gpt-5` |
| `--search` | `DR_SEARCH` | `auto` (Tavily if key set, else DuckDuckGo) |
| `--breadth` | `DR_BREADTH` | 4 sub-questions per round |
| `--depth` | `DR_DEPTH` | 2 rounds |

Any provider that `langchain.chat_models.init_chat_model` supports will work. Install that provider's package and set its API key.

## Use as a library

```python
import asyncio
from deep_research import Settings, build_graph

graph = build_graph(Settings(max_sub_questions=3))
result = asyncio.run(graph.ainvoke({"topic": "State of fusion energy startups", "notes": []}))
print(result["report"])
```

## Layout

- `deep_research/graph.py`: LangGraph workflow (nodes, fan-out, reflection loop, citation handling)
- `deep_research/search.py`: Tavily and DuckDuckGo search, plus page scraping
- `deep_research/prompts.py`: prompts for each stage
- `deep_research/state.py`: graph state and structured-output schemas
- `deep_research/cli.py`: command-line interface with progress output
