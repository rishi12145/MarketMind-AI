"""Research store for public EIA spot prices distributed by DataHub."""
import csv
import hashlib
import io
import json
import os
import sqlite3
import statistics
import time
import urllib.request
from contextlib import closing
from datetime import date, datetime, timezone
from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse, PlainTextResponse
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
DB = Path(os.getenv("MARKET_RESEARCH_DB", ROOT / "research.sqlite3"))
URL = "https://raw.githubusercontent.com/datasets/oil-prices/main/data/{}-daily.csv"
SERIES = ("brent", "wti")
router = APIRouter()


def initialize():
    with closing(sqlite3.connect(DB)) as db:
        db.executescript("""
        create table if not exists workspace(id integer primary key,name text,category text);
        create table if not exists archive(hash text primary key,source text,retrieved text,body blob);
        create table if not exists observation(series text,day text,price real,hash text,line integer,primary key(series,day));
        create table if not exists investigation(id integer primary key,workspace integer,objective text,payload text);
        """)


def ingest(series, raw):
    digest = hashlib.sha256(raw).hexdigest()
    rows = []
    for line, row in enumerate(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))), 2):
        day = date.fromisoformat(row["Date"])
        value = float(row["Price"])
        if not float("-inf") < value < float("inf"):
            raise ValueError("Nonfinite price")
        rows.append((series, day.isoformat(), value, digest, line))
    if not rows:
        raise ValueError("Empty source")
    with closing(sqlite3.connect(DB)) as db, db:
        db.execute("insert or ignore into archive values(?,?,?,?)",(digest,URL.format(series),datetime.now(timezone.utc).isoformat(),raw))
        db.executemany("insert or replace into observation values(?,?,?,?,?)",rows)
    return len(rows)


def seed():
    initialize()
    with closing(sqlite3.connect(DB)) as db:
        existing = {row[0] for row in db.execute("select hash from archive").fetchall()}
    for series in SERIES:
        raw = (ROOT / "sources" / (series + ".csv")).read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if digest not in existing:
            ingest(series, raw)


class Workspace(BaseModel):
    name: str = Field(min_length=1,max_length=120)
    category: str = Field(default="Crude oil",min_length=1,max_length=120)


@router.post("/research/workspaces")
def workspace(body:Workspace):
    with closing(sqlite3.connect(DB)) as db, db:
        return {"id":db.execute("insert into workspace(name,category) values(?,?)",(body.name,body.category)).lastrowid}


@router.post("/research/refresh")
def refresh():
    counts = {}
    for series in SERIES:
        try:
            with urllib.request.urlopen(URL.format(series),timeout=20) as response:
                counts[series] = ingest(series,response.read())
        except (OSError,ValueError,KeyError) as exc:
            counts[series] = {"error":str(exc)}
    return counts


class Objective(BaseModel):
    workspace: int
    objective: str = Field(min_length=3,max_length=2000)


@router.post("/research/investigate")
def investigate(body:Objective):
    started = time.perf_counter()
    trace, findings = [], []
    objective = body.objective.lower()
    selected = [s for s in SERIES if s in objective] or list(SERIES)
    if "compar" in objective or "spread" in objective:
        selected=list(SERIES)
    with closing(sqlite3.connect(DB)) as db, db:
        if not db.execute("select 1 from workspace where id=?",(body.workspace,)).fetchone():
            raise HTTPException(404,"Unknown workspace")
        for series in selected:
            rows=db.execute("select day,price,hash,line from observation where series=? order by day desc limit 31",(series,)).fetchall()
            trace.append({"tool":"recent_observations","series":series,"returned":len(rows)})
            if len(rows)<31:
                trace.append({"tool":"verification","status":"insufficient history"})
                continue
            day,value,digest,line=rows[0]
            baseline=statistics.median(r[1] for r in rows[1:])
            delta=value-baseline
            evidence=[]
            # Check each cited value against its archived upstream bytes.
            archives={}
            for d,v,h,n in rows:
                if h not in archives:
                    raw,source=db.execute("select body,source from archive where hash=?",(h,)).fetchone()
                    if hashlib.sha256(raw).hexdigest()!=h:
                        raise ValueError("Source checksum mismatch")
                    archives[h]=(raw.decode("utf-8-sig").splitlines(),source)
                lines,source=archives[h]
                original=next(csv.reader([lines[n-1]]))
                if original[0]!=d or float(original[1])!=v:
                    raise ValueError("Citation mismatch")
                evidence.append(dict(day=d,price=v,line=n,sha256=h,source=source))
            trace.append({"tool":"verify_archive_rows","checked":len(evidence)})
            findings.append(dict(series=series,date=day,usd_per_barrel=value,prior_30_session_median=baseline,difference=round(delta,3),evidence=evidence))
        result=dict(objective=body.objective,findings=findings,trace=trace,scope="Benchmark price levels only. Customer demand, causal explanations and company margins are outside this evidence.",elapsed_ms=round((time.perf_counter()-started)*1000,2))
        result["id"]=db.execute("insert into investigation(workspace,objective,payload) values(?,?,?)",(body.workspace,body.objective,json.dumps(result))).lastrowid
        return result


@router.get("/research/reports/{report_id}")
def report(report_id:int):
    with closing(sqlite3.connect(DB)) as db:
        row=db.execute("select payload from investigation where id=?",(report_id,)).fetchone()
    if not row:
        raise HTTPException(404,"Unknown report")
    return PlainTextResponse(row[0],media_type="application/json",headers={"Content-Disposition":f'attachment; filename="research-{report_id}.json"'})


@router.get("/research")
def page():
    return FileResponse(ROOT/"frontend/research.html")
