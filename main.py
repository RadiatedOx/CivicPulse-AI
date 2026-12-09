import io
import csv
from contextlib import asynccontextmanager
from typing import Optional
from fastapi import FastAPI, Form, File, UploadFile, Query
from fastapi.responses import HTMLResponse, StreamingResponse
from db import (
    init_db, find_duplicate_issue, increment_issue_count,
    create_new_issue, get_issues_by_status, semantic_search_issues,
    resolve_issue, reopen_issue, get_stats, get_analytics_data
)
from ai_engine import (
    upload_image_to_s3, get_embedding, analyze_complaint,
    generate_shift_briefing, ask_policy_copilot, draft_citizen_alert
)



@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    yield


app = FastAPI(
    title="CivicPulse AI — Enterprise Urban Triage",
    description="Multimodal civic deduplication, SLA RAG, analytics, and automated dispatch.",
    version="3.0.0",
    lifespan=lifespan
)


@app.get("/", response_class=HTMLResponse)
def serve_dashboard():
    with open("index.html", "r", encoding="utf-8") as f:
        return f.read()


@app.post("/report")
async def report_issue(
    description: str = Form(...),
    locality: str = Form(...),
    photo: Optional[UploadFile] = File(None)
):
    image_url = None
    file_bytes = None
    content_type = None

    if photo and photo.filename:
        file_bytes = await photo.read()
        content_type = photo.content_type
        image_url = upload_image_to_s3(file_bytes, photo.filename, content_type)

    triage = analyze_complaint(description, locality, file_bytes, content_type)
    clean_title = triage["clean_title"]
    department = triage["department"]
    severity = triage["severity_score"]
    sla_hours = triage.get("sla_hours", 48)
    verification_note = triage.get("verification_note", "Text-only report")

    embedding = get_embedding(f"{clean_title} {description}")

    duplicate = find_duplicate_issue(embedding, locality)
    if duplicate:
        updated_issue = increment_issue_count(duplicate["id"], severity)
        return {
            "action": "MERGED_DUPLICATE",
            "similarity_score": round(duplicate["similarity"], 3),
            "message": f"Merged with ticket #{duplicate['id']}! Priority escalated.",
            "ticket": updated_issue
        }

    new_issue = create_new_issue(
        clean_title, description, locality, department,
        severity, sla_hours, verification_note, image_url, embedding
    )
    return {
        "action": "CREATED_NEW",
        "message": f"New ticket created ({sla_hours}h SLA assigned).",
        "ticket": new_issue
    }


@app.get("/issues")
def list_issues(status: str = Query("OPEN")):
    issues = get_issues_by_status(status)
    return {"status": status.upper(), "total": len(issues), "issues": issues}


@app.get("/search")
def search_issues(q: str = Query(..., min_length=2), status: str = Query("OPEN")):
    query_vec = get_embedding(q)
    results = semantic_search_issues(query_vec, status=status)
    return {"query": q, "total": len(results), "issues": results}


@app.patch("/issues/{issue_id}/resolve")
def mark_resolved(issue_id: int):
    resolve_issue(issue_id)
    return {"status": "resolved", "id": issue_id}


@app.patch("/issues/{issue_id}/reopen")
def mark_reopened(issue_id: int):
    reopen_issue(issue_id)
    return {"status": "open", "id": issue_id}


@app.get("/stats")
def dashboard_stats():
    return get_stats()


@app.get("/analytics")
def analytics():
    return get_analytics_data()


@app.get("/briefing")
def shift_briefing():
    active = get_issues_by_status("OPEN")
    briefing_text = generate_shift_briefing(active)
    return {"briefing": briefing_text}


@app.get("/export/csv")
def export_csv():
    issues = get_issues_by_status("OPEN")
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["Ticket ID", "Locality", "Department", "Title", "Priority Score", "SLA (Hours)", "Merged Reports", "AI Verification", "S3 Photo URL"])
    for i in issues:
        writer.writerow([
            i["id"], i["locality"], i["department"], i["title"],
            i["severity_score"], i.get("sla_hours", 48), i["report_count"],
            i.get("verification_note", ""), i.get("image_url") or ""
        ])
    output.seek(0)
    return StreamingResponse(
        iter([output.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=civicpulse_dispatch.csv"}
    )

@app.post("/copilot")
def policy_copilot(question: str = Form(...)):
    active = get_issues_by_status("OPEN")
    answer = ask_policy_copilot(question, active)
    return {"answer": answer}


@app.post("/broadcast")
def citizen_broadcast(locality: str = Form(...), title: str = Form(...), department: str = Form(...)):
    message = draft_citizen_alert(locality, title, department)
    return {"broadcast": message}



if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8080, reload=True)
