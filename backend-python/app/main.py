"""LeadScout AI - FastAPI REST service (Sec. 3.5.5, 4.4).

Exposes:
- PDF-documented routes: POST /search, POST /analyze, POST /qualify, POST /generate-emails, POST /export
- React frontend routes under /api/* (auth, dashboard, pipeline, leads CRUD, outreach review, CSV/XLSX export)
"""

from __future__ import annotations

import logging
import math
from contextlib import asynccontextmanager
from typing import Any, Optional

from fastapi import BackgroundTasks, Depends, FastAPI, HTTPException, Query, Response, status
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.orm import Session

from app.auth import (
    create_access_token,
    get_current_user,
    get_or_create_role,
    hash_password,
    require_roles,
    verify_password,
)
from app.config import get_settings
from app.database import SessionLocal, get_db, init_db
from app.export import export_leads_csv, export_leads_xlsx
from app.graph import (
    analysis_node,
    drafting_node,
    extraction_node,
    human_review_node,
    run_discovery_graph,
    run_lead_pipeline,
    scoring_node,
)
from app.models import (
    ActivityLog,
    Campaign,
    Company,
    CompanyContact,
    Lead,
    LeadAnalysis,
    LeadScore,
    OutreachEmail,
    User,
    WebPage,
)
from app.schemas import (
    AuthResponse,
    DashboardResponse,
    ExportRequest,
    FactorScoreResponse,
    LeadCreateRequest,
    LeadCriteria,
    LeadPageResponse,
    LeadResponse,
    LoginRequest,
    OutreachResponse,
    OutreachUpdateRequest,
    PipelineRunRequest,
    RegisterRequest,
    StatusUpdateRequest,
    UserResponse,
    UserRole,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
settings = get_settings()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    yield


app = FastAPI(title="LeadScout AI API", version="1.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _log_activity(db: Session, user_id: int | None, entity_type: str, entity_id: Any, action: str, desc: str = "") -> None:
    db.add(
        ActivityLog(
            user_id=user_id,
            entity_type=entity_type,
            entity_id=str(entity_id),
            action=action,
            description=desc,
        )
    )


def _serialize_lead(db: Session, lead: Lead) -> LeadResponse:
    company = lead.company
    analysis = (
        db.query(LeadAnalysis)
        .filter(LeadAnalysis.lead_id == lead.lead_id)
        .order_by(LeadAnalysis.analysis_id.desc())
        .first()
    )
    score_row = (
        db.query(LeadScore)
        .filter(LeadScore.lead_id == lead.lead_id)
        .order_by(LeadScore.score_id.desc())
        .first()
    )
    outreach_row = (
        db.query(OutreachEmail)
        .filter(OutreachEmail.lead_id == lead.lead_id)
        .order_by(OutreachEmail.email_id.desc())
        .first()
    )
    contacts = db.query(CompanyContact).filter(CompanyContact.company_id == company.company_id).all()

    breakdown: list[FactorScoreResponse] = []
    if score_row and score_row.criteria_scores:
        for item in score_row.criteria_scores:
            breakdown.append(FactorScoreResponse(**item))

    outreach = None
    if outreach_row:
        outreach = OutreachResponse(
            id=outreach_row.email_id,
            subject=outreach_row.subject,
            body=outreach_row.content,
            status=outreach_row.status,
            approvalRequired=True,
            updatedAt=outreach_row.updated_at,
        )

    return LeadResponse(
        id=lead.lead_id,
        companyName=company.name,
        domain=company.domain,
        industry=company.industry or None,
        location=company.location or None,
        size=company.size or None,
        description=(analysis.business_summary if analysis and analysis.business_summary else company.description) or None,
        services=list(analysis.services) if analysis and analysis.services else [],
        painPoints=list(analysis.pain_points) if analysis and analysis.pain_points else [],
        opportunities=list(analysis.opportunities) if analysis and analysis.opportunities else [],
        decisionMakers=[
            {
                "name": c.name,
                "role": c.designation,
                "email": c.email or None,
                "evidenceQuote": c.evidence_quote,
                "sourceUrl": c.source_url,
            }
            for c in contacts
        ],
        missingFields=list(analysis.missing_fields) if analysis and analysis.missing_fields else [],
        sourceUrl=company.website or None,
        scrapingStatus=company.scraping_status,
        score=lead.score,
        category=lead.category,
        status=lead.status,
        qualificationStatus=lead.qualification_status,
        confidenceScore=lead.score,
        scoringModelVersion=score_row.model_version if score_row else "weighted-5factor-v1",
        factorBreakdown=breakdown,
        outreach=outreach,
        createdAt=lead.created_at,
    )


def _get_owned_lead(db: Session, user: User, lead_id: int) -> Lead:
    query = db.query(Lead).filter(Lead.lead_id == lead_id)
    if user.role.role_name != UserRole.ADMIN.value:
        query = query.filter(Lead.owner_id == user.user_id)
    lead = query.first()
    if not lead:
        raise HTTPException(status_code=404, detail="Lead not found.")
    return lead


def _run_campaign_background(campaign_id: int, owner_id: int, criteria: dict[str, Any]) -> None:
    db = SessionLocal()
    try:
        campaign = db.query(Campaign).filter(Campaign.campaign_id == campaign_id).first()
        if not campaign:
            return
        campaign.status = "RUNNING"
        db.commit()

        disc_state = run_discovery_graph(criteria)
        candidates = disc_state.get("candidates", [])
        added = 0

        for cand in candidates:
            result = run_lead_pipeline(cand, criteria, weights=criteria.get("weights"))
            company = Company(
                owner_id=owner_id,
                name=cand["company_name"],
                domain=cand["domain"],
                website=cand.get("website", ""),
                industry=criteria.get("industry", ""),
                location=criteria.get("location", ""),
                size=criteria.get("companySize") or "",
                description=cand.get("snippet", ""),
                scraping_status=result.get("extraction_status", "PENDING"),
                extra_profile={"search_provider": cand.get("search_provider")},
            )
            db.add(company)
            db.flush()

            for page in result.get("extracted_pages", []):
                db.add(
                    WebPage(
                        company_id=company.company_id,
                        url=page.get("url", ""),
                        content=page.get("text", ""),
                        used_playwright=bool(page.get("used_playwright")),
                        injection_flagged=bool(page.get("injection_flagged")),
                    )
                )

            profile = result.get("profile", {})
            for dm in profile.get("decisionMakers", []):
                db.add(
                    CompanyContact(
                        company_id=company.company_id,
                        name=dm.get("name") or "",
                        designation=dm.get("role") or "",
                        email=dm.get("email") or "",
                        is_decision_maker=True,
                        evidence_quote=dm.get("evidenceQuote") or "",
                        source_url=dm.get("sourceUrl") or "",
                    )
                )

            tier = result.get("category", "COLD")
            score = result.get("score")
            lead = Lead(
                owner_id=owner_id,
                campaign_id=campaign_id,
                company_id=company.company_id,
                score=score,
                category=tier,
                status="ARCHIVED" if tier == "COLD" else "NEW",
                qualification_status="QUALIFIED",
            )
            db.add(lead)
            db.flush()

            db.add(
                LeadAnalysis(
                    lead_id=lead.lead_id,
                    business_summary=profile.get("businessSummary", ""),
                    services=profile.get("services", []),
                    pain_points=profile.get("painPoints", []),
                    opportunities=profile.get("opportunities", []),
                    missing_fields=profile.get("missingFields", []),
                    evidence_citations=result.get("evidence_chunks", []),
                )
            )
            if score is not None:
                db.add(
                    LeadScore(
                        lead_id=lead.lead_id,
                        overall_score=score,
                        category=tier,
                        criteria_scores=result.get("factor_breakdown", []),
                        reasoning=f"5-factor weighted score: {score}/100 ({tier})",
                    )
                )

            draft = result.get("draft")
            if draft:
                db.add(
                    OutreachEmail(
                        lead_id=lead.lead_id,
                        subject=draft.get("subject", ""),
                        content=draft.get("body", ""),
                        cited_evidence=draft.get("citedEvidence", []),
                        status="PENDING",
                    )
                )

            _log_activity(db, owner_id, "Lead", lead.lead_id, "DISCOVERED", f"Added {company.domain} ({tier})")
            db.commit()
            added += 1

        campaign.status = "COMPLETED"
        campaign.metrics = {"discovered": len(candidates), "added": added}
        db.commit()
    except Exception as exc:
        logger.exception("Campaign %s failed: %s", campaign_id, exc)
        campaign = db.query(Campaign).filter(Campaign.campaign_id == campaign_id).first()
        if campaign:
            campaign.status = "FAILED"
            campaign.metrics = {"error": str(exc)}
            db.commit()
    finally:
        db.close()


def _export_rows(db: Session, user: User, category: str = "ALL", approved_only: bool = False) -> list[dict[str, Any]]:
    query = db.query(Lead)
    if user.role.role_name != UserRole.ADMIN.value:
        query = query.filter(Lead.owner_id == user.user_id)
    if category and category != "ALL":
        query = query.filter(Lead.category == category)
    leads = query.order_by(Lead.score.desc().nullslast()).all()

    rows: list[dict[str, Any]] = []
    for lead in leads:
        outreach = (
            db.query(OutreachEmail)
            .filter(OutreachEmail.lead_id == lead.lead_id)
            .order_by(OutreachEmail.email_id.desc())
            .first()
        )
        if approved_only and (not outreach or outreach.status != "APPROVED"):
            continue
        rows.append(
            {
                "id": lead.lead_id,
                "company_name": lead.company.name,
                "domain": lead.company.domain,
                "industry": lead.company.industry,
                "location": lead.company.location,
                "score": lead.score,
                "category": lead.category,
                "status": lead.status,
                "qualification_status": lead.qualification_status,
                "source_url": lead.company.website,
                "outreach_status": outreach.status if outreach else "",
                "outreach_subject": outreach.subject if outreach else "",
                "outreach_body": outreach.content if outreach else "",
            }
        )
    return rows


# ---------------------------------------------------------------------------
# Root & Health
# ---------------------------------------------------------------------------
@app.get("/")
def root():
    return {
        "service": "LeadScout AI API (FastAPI + LangGraph)",
        "status": "UP",
        "frontend": "http://127.0.0.1:5173",
        "docs": "http://127.0.0.1:8000/docs",
        "health": "http://127.0.0.1:8000/health",
    }


@app.get("/health")
@app.get("/actuator/health")
def health():
    return {"status": "UP", "service": "LeadScout AI (FastAPI + LangGraph)"}


# ---------------------------------------------------------------------------
# Auth & RBAC
# ---------------------------------------------------------------------------
@app.post("/api/auth/register", response_model=AuthResponse, status_code=201)
def register(payload: RegisterRequest, db: Session = Depends(get_db)):
    if db.query(User).filter(User.email == payload.email.lower()).first():
        raise HTTPException(status_code=409, detail="Email is already registered.")
    role = get_or_create_role(db, payload.role.value)
    user = User(
        name=payload.fullName.strip(),
        email=payload.email.lower(),
        password_hash=hash_password(payload.password),
        role_id=role.role_id,
    )
    db.add(user)
    db.flush()
    _log_activity(db, user.user_id, "User", user.user_id, "REGISTER", f"Role={role.role_name}")
    db.commit()
    token = create_access_token(user.user_id, user.email, role.role_name)
    return AuthResponse(
        token=token,
        user=UserResponse(id=user.user_id, fullName=user.name, email=user.email, role=UserRole(role.role_name)),
    )


@app.post("/api/auth/login", response_model=AuthResponse)
def login(payload: LoginRequest, db: Session = Depends(get_db)):
    user = db.query(User).filter(User.email == payload.email.lower(), User.is_active.is_(True)).first()
    if not user or not verify_password(payload.password, user.password_hash):
        raise HTTPException(status_code=401, detail="Invalid email or password.")
    role_name = user.role.role_name if user.role else UserRole.BD_TEAM.value
    token = create_access_token(user.user_id, user.email, role_name)
    return AuthResponse(
        token=token,
        user=UserResponse(id=user.user_id, fullName=user.name, email=user.email, role=UserRole(role_name)),
    )


@app.get("/api/auth/me", response_model=UserResponse)
def me(user: User = Depends(get_current_user)):
    return UserResponse(
        id=user.user_id,
        fullName=user.name,
        email=user.email,
        role=UserRole(user.role.role_name if user.role else UserRole.BD_TEAM.value),
    )


# ---------------------------------------------------------------------------
# Dashboard & Analytics
# ---------------------------------------------------------------------------
@app.get("/api/dashboard", response_model=DashboardResponse)
def dashboard(user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    q = db.query(Lead)
    if user.role.role_name != UserRole.ADMIN.value:
        q = q.filter(Lead.owner_id == user.user_id)
    leads = q.all()

    scored = [l.score for l in leads if l.score is not None]
    industries: dict[str, int] = {}
    regions: dict[str, int] = {}
    outreach_statuses: dict[str, int] = {}

    for lead in leads:
        ind = lead.company.industry or "Unspecified"
        reg = lead.company.location or "Unspecified"
        industries[ind] = industries.get(ind, 0) + 1
        regions[reg] = regions.get(reg, 0) + 1
        out = db.query(OutreachEmail).filter(OutreachEmail.lead_id == lead.lead_id).first()
        st = out.status if out else "NONE"
        outreach_statuses[st] = outreach_statuses.get(st, 0) + 1

    return DashboardResponse(
        totalCompanies=len(leads),
        qualifiedLeads=sum(1 for l in leads if l.qualification_status == "QUALIFIED"),
        hotLeads=sum(1 for l in leads if l.category == "HOT"),
        warmLeads=sum(1 for l in leads if l.category == "WARM"),
        coldLeads=sum(1 for l in leads if l.category == "COLD"),
        averageScore=round(sum(scored) / len(scored), 2) if scored else 0.0,
        industries=industries,
        regions=regions,
        outreachStatuses=outreach_statuses,
    )


# ---------------------------------------------------------------------------
# Pipeline & PDF Sequence Diagram Endpoints (/search, /analyze, /qualify, /generate-emails, /export)
# ---------------------------------------------------------------------------
@app.post("/api/pipeline/runs", status_code=status.HTTP_202_ACCEPTED)
@app.post("/search", status_code=status.HTTP_202_ACCEPTED)
def start_pipeline_run(
    payload: PipelineRunRequest,
    background_tasks: BackgroundTasks,
    user: User = Depends(require_roles(UserRole.BD_TEAM, UserRole.MARKETING_TEAM, UserRole.SALES_MANAGER, UserRole.ADMIN)),
    db: Session = Depends(get_db),
):
    criteria = payload.model_dump(exclude_none=True)
    campaign = Campaign(
        name=f"{payload.industry} - {payload.location}",
        search_criteria=criteria,
        status="QUEUED",
        created_by=user.user_id,
    )
    db.add(campaign)
    db.flush()
    _log_activity(db, user.user_id, "Campaign", campaign.campaign_id, "START", campaign.name)
    db.commit()

    background_tasks.add_task(_run_campaign_background, campaign.campaign_id, user.user_id, criteria)
    return {"runId": campaign.campaign_id, "campaignId": campaign.campaign_id, "status": "QUEUED"}


@app.get("/api/pipeline/runs/{run_id}")
def get_pipeline_run(run_id: int, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    campaign = db.query(Campaign).filter(Campaign.campaign_id == run_id).first()
    if not campaign or (campaign.created_by != user.user_id and user.role.role_name != UserRole.ADMIN.value):
        raise HTTPException(status_code=404, detail="Pipeline run not found.")
    return {
        "id": campaign.campaign_id,
        "status": campaign.status,
        "criteria": campaign.search_criteria,
        "metrics": campaign.metrics,
        "createdAt": campaign.created_at,
    }


@app.post("/analyze")
def analyze_endpoint(lead_id: int, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    lead = _get_owned_lead(db, user, lead_id)
    cand = {"company_name": lead.company.name, "domain": lead.company.domain, "website": lead.company.website}
    state = extraction_node({"current_candidate": cand, "criteria": {"industry": lead.company.industry, "location": lead.company.location}, "logs": []})
    state = analysis_node({**state, "current_candidate": cand, "criteria": {"industry": lead.company.industry, "location": lead.company.location}})
    return {"leadId": lead.lead_id, "profile": state.get("profile"), "evidence": state.get("evidence_chunks")}


@app.post("/qualify")
def qualify_endpoint(lead_id: int, criteria: Optional[LeadCriteria] = None, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    lead = _get_owned_lead(db, user, lead_id)
    cand = {"company_name": lead.company.name, "domain": lead.company.domain, "website": lead.company.website}
    crit_dict = criteria.model_dump(exclude_none=True) if criteria else {"industry": lead.company.industry, "location": lead.company.location}
    state = run_lead_pipeline(cand, crit_dict, weights=crit_dict.get("weights"))
    lead.score = state.get("score")
    lead.category = state.get("category")
    lead.qualification_status = "QUALIFIED"
    db.commit()
    return {"leadId": lead.lead_id, "score": lead.score, "category": lead.category, "breakdown": state.get("factor_breakdown")}


@app.post("/generate-emails")
def generate_emails_endpoint(lead_id: int, user: User = Depends(require_roles(UserRole.MARKETING_TEAM, UserRole.SALES_MANAGER, UserRole.ADMIN)), db: Session = Depends(get_db)):
    lead = _get_owned_lead(db, user, lead_id)
    analysis = db.query(LeadAnalysis).filter(LeadAnalysis.lead_id == lead.lead_id).order_by(LeadAnalysis.analysis_id.desc()).first()
    state = drafting_node(
        {
            "current_candidate": {"company_name": lead.company.name, "domain": lead.company.domain},
            "criteria": {"industry": lead.company.industry, "location": lead.company.location},
            "profile": {"businessSummary": analysis.business_summary if analysis else ""},
            "evidence_chunks": analysis.evidence_citations if analysis else [],
            "logs": [],
        }
    )
    draft = state.get("draft")
    if not draft:
        raise HTTPException(status_code=503, detail="LLM drafting is unavailable or not configured.")
    email = OutreachEmail(
        lead_id=lead.lead_id,
        subject=draft.get("subject", ""),
        content=draft.get("body", ""),
        cited_evidence=draft.get("citedEvidence", []),
        status="PENDING",
    )
    db.add(email)
    db.commit()
    return {"emailId": email.email_id, "status": "PENDING", "subject": email.subject, "body": email.content, "approvalRequired": True}


@app.post("/export")
def export_post(payload: ExportRequest, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    rows = _export_rows(db, user, category=payload.category or "ALL", approved_only=payload.approvedOnly)
    if payload.format == "xlsx":
        data = export_leads_xlsx(rows)
        return Response(
            content=data,
            media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            headers={"Content-Disposition": "attachment; filename=leads.xlsx"},
        )
    data = export_leads_csv(rows)
    return Response(
        content=data,
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=leads.csv"},
    )


# ---------------------------------------------------------------------------
# Leads CRUD, Review Gate & Export
# ---------------------------------------------------------------------------
@app.get("/api/leads", response_model=list[LeadResponse])
def list_leads(user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    q = db.query(Lead)
    if user.role.role_name != UserRole.ADMIN.value:
        q = q.filter(Lead.owner_id == user.user_id)
    leads = q.order_by(Lead.score.desc().nullslast(), Lead.created_at.desc()).all()
    return [_serialize_lead(db, l) for l in leads]


@app.get("/api/leads/page", response_model=LeadPageResponse)
def page_leads(
    page: int = Query(default=0, ge=0),
    size: int = Query(default=10, ge=1, le=100),
    query: str = Query(default=""),
    category: str = Query(default="ALL"),
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    q = db.query(Lead).join(Company, Lead.company_id == Company.company_id)
    if user.role.role_name != UserRole.ADMIN.value:
        q = q.filter(Lead.owner_id == user.user_id)
    if category and category.upper() != "ALL":
        q = q.filter(Lead.category == category.upper())
    if query.strip():
        like = f"%{query.strip().lower()}%"
        q = q.filter(
            Company.name.ilike(like) | Company.domain.ilike(like) | Company.industry.ilike(like)
        )
    total = q.count()
    items = q.order_by(Lead.score.desc().nullslast()).offset(page * size).limit(size).all()
    return LeadPageResponse(
        content=[_serialize_lead(db, l) for l in items],
        totalElements=total,
        totalPages=max(1, math.ceil(total / size)) if total else 0,
        page=page,
        size=size,
    )


@app.post("/api/leads", response_model=LeadResponse, status_code=201)
def create_lead(payload: LeadCreateRequest, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    company = Company(
        owner_id=user.user_id,
        name=payload.companyName,
        domain=payload.domain.lower(),
        website=payload.sourceUrl or f"https://{payload.domain.lower()}",
        industry=payload.industry or "",
        location=payload.location or "",
        description=payload.description or "",
    )
    db.add(company)
    db.flush()
    lead = Lead(owner_id=user.user_id, company_id=company.company_id, status="NEW")
    db.add(lead)
    db.flush()
    _log_activity(db, user.user_id, "Lead", lead.lead_id, "CREATE", company.domain)
    db.commit()
    return _serialize_lead(db, lead)


@app.get("/api/leads/export.csv")
def export_csv_get(user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    rows = _export_rows(db, user)
    return Response(
        content=export_leads_csv(rows),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=leads.csv"},
    )


@app.get("/api/leads/export.xlsx")
def export_xlsx_get(user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    rows = _export_rows(db, user)
    return Response(
        content=export_leads_xlsx(rows),
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={"Content-Disposition": "attachment; filename=leads.xlsx"},
    )


@app.get("/api/leads/{lead_id}", response_model=LeadResponse)
def get_lead(lead_id: int, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    return _serialize_lead(db, _get_owned_lead(db, user, lead_id))


@app.delete("/api/leads/{lead_id}", status_code=204)
def delete_lead(lead_id: int, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    lead = _get_owned_lead(db, user, lead_id)
    _log_activity(db, user.user_id, "Lead", lead.lead_id, "DELETE", lead.company.domain)
    db.delete(lead)
    db.commit()
    return Response(status_code=204)


@app.patch("/api/leads/{lead_id}/status", response_model=LeadResponse)
def update_status(
    lead_id: int,
    payload: StatusUpdateRequest,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    lead = _get_owned_lead(db, user, lead_id)
    lead.status = payload.status
    _log_activity(db, user.user_id, "Lead", lead.lead_id, "STATUS_CHANGE", payload.status)
    db.commit()
    return _serialize_lead(db, lead)


@app.patch("/api/leads/{lead_id}/outreach", response_model=OutreachResponse)
def update_outreach(
    lead_id: int,
    payload: OutreachUpdateRequest,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    lead = _get_owned_lead(db, user, lead_id)
    if payload.status in {"APPROVED", "REJECTED"}:
        if user.role.role_name not in {UserRole.SALES_MANAGER.value, UserRole.ADMIN.value, UserRole.BD_TEAM.value}:
            raise HTTPException(status_code=403, detail="Not authorized to approve or reject outreach drafts.")

    email = (
        db.query(OutreachEmail)
        .filter(OutreachEmail.lead_id == lead.lead_id)
        .order_by(OutreachEmail.email_id.desc())
        .first()
    )
    if not email:
        email = OutreachEmail(lead_id=lead.lead_id, status="PENDING")
        db.add(email)
    if payload.subject is not None:
        email.subject = payload.subject
    if payload.body is not None:
        email.content = payload.body
    if payload.status is not None:
        email.status = payload.status
    db.flush()
    _log_activity(db, user.user_id, "OutreachEmail", email.email_id, "UPDATE", email.status)
    db.commit()
    return OutreachResponse(
        id=email.email_id,
        subject=email.subject,
        body=email.content,
        status=email.status,
        approvalRequired=True,
        updatedAt=email.updated_at,
    )
