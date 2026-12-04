"""
Synapse ML FastAPI Engine
--------------------------
Serves 180-day restructuring-risk predictions (SEC financials + market signals).
Requires the SEC_USER_AGENT environment variable.
"""
import logging

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from api import live_data, predictor

log = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

app = FastAPI(title="Synapse ML API")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


class PredictRequest(BaseModel):
    ticker: str


@app.post("/predict")
def predict_risk(request: PredictRequest):
    try:
        return predictor.predict(request.ticker)
    except predictor.PredictionError as e:
        raise HTTPException(status_code=e.status, detail={"code": e.code, "message": e.message})
    except Exception:
        log.exception("Prediction failed for %r", request.ticker)
        raise HTTPException(status_code=500, detail={"code": "internal_error", "message": "Prediction failed."})


@app.get("/search/{query}")
def search_ticker(query: str):
    query = query.lower()
    try:
        ticker_map = predictor.Resolver(live_data.company_tickers())._ticker_map
    except (live_data.ConfigError, live_data.UpstreamError) as e:
        raise HTTPException(status_code=503, detail={"code": "upstream_unavailable", "message": str(e)})
    # Response shape unchanged from the previous version.
    matches = [{"ticker": ticker, "name": name} for name, ticker in ticker_map.items()
               if query in name.lower() or query in ticker.lower()]
    return matches[:10]


@app.get("/")
def root():
    return {"status": "alive"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
