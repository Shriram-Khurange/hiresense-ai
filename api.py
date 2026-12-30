"""Small REST API for ranking. Nothing sent to it is stored.

    python -m uvicorn api:app --host 127.0.0.1 --port 8000
    Then open http://127.0.0.1:8000/docs and sign in with a recruiter or admin account.

Passwords travel with each request, so put HTTPS in front before any network use.
"""
from fastapi import Depends, FastAPI, HTTPException
from fastapi.security import HTTPBasic, HTTPBasicCredentials
from pydantic import BaseModel, Field

import auth
import recruitment_db as rdb
from hiresense import load_dataset, rank_candidates

rdb.init_db()
auth.init_auth()
app = FastAPI(title="HireSense AI")
basic = HTTPBasic()


class Job(BaseModel):
    title: str = Field(max_length=200)
    description: str = Field(default="", max_length=5000)
    required_skills: list[str] = Field(min_length=1, max_length=30)
    minimum_years: float = Field(default=0, ge=0, le=50)


class Resume(BaseModel):
    resume_id: str = Field(max_length=100)
    text: str = Field(max_length=20000)


class RankRequest(BaseModel):
    job: Job
    resumes: list[Resume] = Field(min_length=1, max_length=100)


def signed_in(credentials: HTTPBasicCredentials = Depends(basic)):
    user = auth.authenticate(credentials.username, credentials.password)
    if not user:
        raise HTTPException(401, "Sign-in failed", headers={"WWW-Authenticate": "Basic"})
    if not auth.can(user, "process_resumes"):
        raise HTTPException(403, "Your role cannot process resumes")
    return user


@app.post("/rank")
def rank(request: RankRequest, user: dict = Depends(signed_in)):
    job = request.job.model_dump()
    job["required_skills"] = "|".join(job["required_skills"])
    aliases = load_dataset()[2]
    ranked = rank_candidates(job, [r.model_dump() for r in request.resumes], aliases, relevance_mode="hybrid")
    auth.log(user["username"], "api_rank", len(ranked))
    keys = ("resume_id", "score", "matched_skills", "missing_skills", "years_experience", "explanation")
    return [{k: c[k] for k in keys} for c in ranked]
