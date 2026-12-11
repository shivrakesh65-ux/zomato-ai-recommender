# AI-Powered Restaurant Recommender (Zomato)

FastAPI backend + single-page frontend. Filters the Hugging Face Zomato dataset on hard constraints, then an LLM ranks the shortlist and explains each pick.

## Run
```bash
pip install -r requirements.txt
cp .env.example .env        # add LLM_API_KEY (free Groq key works)
uvicorn app:app --reload
```
Open http://127.0.0.1:8000. The first start downloads the dataset (~570 MB) and caches a slim copy in `data/`; later starts are instant.

## Architecture
| Stage | Where | What |
|---|---|---|
| Data ingestion | `load_data()` | Reads only the needed columns, parses `4.1/5` ratings and `1,200` costs, merges duplicate listings, caches the result |
| User input | `Prefs` model + form | Location, budget band, cuisine, min rating, free-text preferences |
| Integration | `shortlist()` | Hard filters, then a pre-score (rating × log(votes) + keyword match) → top 15 candidates |
| Recommendation | `build_prompt()` / `call_llm()` | Structured JSON prompt; the LLM ranks the candidates, explains each pick and writes a summary |
| Output | `static/index.html` | Ranked cards: name, cuisine, rating, cost, AI explanation |

**Safeguards:** the LLM can only pick candidate IDs (no invented restaurants), and invalid or duplicate IDs are dropped. If there is no key or the LLM call fails, the app still answers with a rule-based ranking.

## API
- `GET /api/options` returns the locations and cuisines for autocomplete
- `POST /api/recommend` with `{"location":"Indiranagar","budget":"medium","cuisine":"Italian","min_rating":4,"extras":"family-friendly"}`
