"""Streamlit UI with Login/Signup, Minimized RAG Chat, and Admin Logs Explorer."""

import os
import time
from typing import Any

import httpx
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000").rstrip("/")
API_PREFIX = os.getenv("API_PREFIX", "/api/v1")


def _api_url(path: str) -> str:
    return f"{API_BASE_URL}{API_PREFIX}{path}"


def _http_client(timeout: float = 10.0) -> httpx.Client:
    return httpx.Client(timeout=timeout, trust_env=False)


def _headers() -> dict[str, str]:
    token = st.session_state.get("access_token")
    return {"Authorization": f"Bearer {token}"} if token else {}


def _extract_error(resp: httpx.Response) -> str:
    try:
        err = resp.json().get("error", {})
        if err:
            return f"[{err.get('code', resp.status_code)}] {err.get('message', resp.text)}"
    except Exception:
        pass
    return f"HTTP {resp.status_code}: {resp.text[:250]}"


# ---------------------------------------------------------------------------
# API Helpers
# ---------------------------------------------------------------------------


def fetch_health() -> tuple[bool, dict[str, Any]]:
    try:
        with _http_client(timeout=5.0) as client:
            resp = client.get(_api_url("/ready"))
            return resp.status_code == 200, resp.json()
    except Exception as exc:
        return False, {"detail": str(exc)}


def api_login(email: str, password: str) -> dict[str, Any]:
    with _http_client(timeout=10.0) as client:
        resp = client.post(_api_url("/auth/login"), json={"email": email, "password": password})
        if resp.status_code >= 400:
            raise RuntimeError(_extract_error(resp))
        return resp.json()


def api_register(email: str, password: str, full_name: str | None) -> dict[str, Any]:
    with _http_client(timeout=10.0) as client:
        resp = client.post(
            _api_url("/auth/register"),
            json={"email": email, "password": password, "full_name": full_name or None},
        )
        if resp.status_code >= 400:
            raise RuntimeError(_extract_error(resp))
        return resp.json()


def fetch_documents() -> list[dict[str, Any]]:
    with _http_client(timeout=10.0) as client:
        resp = client.get(_api_url("/documents"), headers=_headers(), params={"limit": 100})
        if resp.status_code >= 400:
            raise RuntimeError(_extract_error(resp))
        return list(resp.json().get("items", []))


def upload_document(file_name: str, file_bytes: bytes, content_type: str) -> dict[str, Any]:
    with _http_client(timeout=30.0) as client:
        resp = client.post(
            _api_url("/documents/upload"),
            headers=_headers(),
            files={"file": (file_name, file_bytes, content_type or "application/octet-stream")},
        )
        if resp.status_code >= 400:
            raise RuntimeError(_extract_error(resp))
        return resp.json()


def poll_document_until_done(document_id: str, timeout_s: float = 45.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_s
    with _http_client(timeout=10.0) as client:
        while time.monotonic() < deadline:
            resp = client.get(_api_url(f"/documents/{document_id}"), headers=_headers())
            if resp.status_code >= 400:
                raise RuntimeError(_extract_error(resp))
            data = resp.json()
            if data.get("status") in {"COMPLETED", "FAILED"}:
                return data
            time.sleep(0.8)
    raise TimeoutError("Document processing timed out while polling status.")


def delete_document(document_id: str) -> None:
    with _http_client(timeout=15.0) as client:
        resp = client.delete(_api_url(f"/documents/{document_id}"), headers=_headers())
        if resp.status_code >= 400:
            raise RuntimeError(_extract_error(resp))


def create_session(title: str | None = None) -> dict[str, Any]:
    with _http_client(timeout=10.0) as client:
        resp = client.post(_api_url("/chat/sessions"), headers=_headers(), json={"title": title})
        if resp.status_code >= 400:
            raise RuntimeError(_extract_error(resp))
        return resp.json()


def fetch_session(session_id: str) -> dict[str, Any]:
    with _http_client(timeout=10.0) as client:
        resp = client.get(_api_url(f"/chat/sessions/{session_id}"), headers=_headers())
        if resp.status_code >= 400:
            raise RuntimeError(_extract_error(resp))
        return resp.json()


def ask_question(
    question: str,
    session_id: str | None,
    document_ids: list[str] | None,
    top_k: int,
    chat_mode: str,
    enable_web_search: bool,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "question": question,
        "top_k": top_k,
        "chat_mode": chat_mode,
        "enable_web_search": enable_web_search,
    }
    if session_id:
        payload["session_id"] = session_id
    if document_ids:
        payload["document_ids"] = document_ids

    with _http_client(timeout=60.0) as client:
        resp = client.post(_api_url("/chat/ask"), headers=_headers(), json=payload)
        if resp.status_code >= 400:
            raise RuntimeError(_extract_error(resp))
        return resp.json()


def fetch_admin_users() -> dict[str, Any]:
    with _http_client(timeout=10.0) as client:
        resp = client.get(_api_url("/admin/users"), headers=_headers())
        if resp.status_code >= 400:
            raise RuntimeError(_extract_error(resp))
        return resp.json()


def fetch_admin_logs(
    *,
    level: str | None = None,
    user_id: str | None = None,
    request_id: str | None = None,
    search: str | None = None,
    limit: int = 100,
) -> dict[str, Any]:
    params: dict[str, Any] = {"limit": limit}
    if level and level != "ALL":
        params["level"] = level
    if user_id:
        params["user_id"] = user_id
    if request_id:
        params["request_id"] = request_id
    if search:
        params["search"] = search
    with _http_client(timeout=10.0) as client:
        resp = client.get(_api_url("/admin/logs"), headers=_headers(), params=params)
        if resp.status_code >= 400:
            raise RuntimeError(_extract_error(resp))
        return resp.json()


def fetch_individual_log(log_id: str) -> dict[str, Any]:
    with _http_client(timeout=10.0) as client:
        resp = client.get(_api_url(f"/admin/logs/{log_id}"), headers=_headers())
        if resp.status_code >= 400:
            raise RuntimeError(_extract_error(resp))
        return resp.json()


# ---------------------------------------------------------------------------
# Auth & Navigation Pages
# ---------------------------------------------------------------------------


def _store_auth(auth_payload: dict[str, Any]) -> None:
    st.session_state["access_token"] = auth_payload["access_token"]
    st.session_state["current_user"] = auth_payload["user"]
    st.session_state["session_id"] = None


def render_login_page() -> None:
    _, center, _ = st.columns([1, 1.6, 1])
    with center:
        st.title("Grounded RAG Assistant")
        st.caption(
            "Sign in or create an account to access isolated document Q&A, "
            "LangGraph web synthesis, or Administrator log auditing."
        )

        ready_ok, ready_info = fetch_health()
        if not ready_ok:
            st.error(f"Backend unavailable: {ready_info}")

        tab_login, tab_signup = st.tabs(["Sign In", "Create Account"])

        with tab_login:
            with st.form("login_form"):
                email = st.text_input("Email", placeholder="user@example.com")
                password = st.text_input("Password", type="password")
                submitted = st.form_submit_button("Sign In", use_container_width=True)
            if submitted:
                try:
                    _store_auth(api_login(email, password))
                    st.rerun()
                except Exception as exc:
                    st.error(str(exc))

            with st.expander("Quick Demo Accounts (Development)", expanded=False):
                st.caption(
                    "Admin: `admin@local.dev` / `Admin@12345`  |  "
                    "User: `dev@local.dev` / `User@12345`"
                )
                c1, c2 = st.columns(2)
                with c1:
                    if st.button("Demo Admin Login", use_container_width=True):
                        try:
                            _store_auth(api_login("admin@local.dev", "Admin@12345"))
                            st.rerun()
                        except Exception as exc:
                            st.error(str(exc))
                with c2:
                    if st.button("Demo User Login", use_container_width=True):
                        try:
                            _store_auth(api_login("dev@local.dev", "User@12345"))
                            st.rerun()
                        except Exception as exc:
                            st.error(str(exc))

        with tab_signup:
            with st.form("signup_form"):
                full_name = st.text_input("Full Name (optional)", placeholder="Alex Rivera")
                reg_email = st.text_input("Email Address", placeholder="alex@example.com")
                reg_password = st.text_input("Password (min 8 chars)", type="password")
                reg_submit = st.form_submit_button("Create User Account", use_container_width=True)
            if reg_submit:
                try:
                    _store_auth(api_register(reg_email, reg_password, full_name))
                    st.rerun()
                except Exception as exc:
                    st.error(str(exc))


# ---------------------------------------------------------------------------
# Minimized Chat Output Components (All drop bars collapsed by default)
# ---------------------------------------------------------------------------


def _render_assistant_details(msg: dict[str, Any]) -> None:
    """Render concise answer metadata plus a minimized Sources & Citations drop bar."""
    mode = msg.get("response_mode") or ("grounded" if msg.get("is_grounded") else "abstained")
    model = msg.get("model_used") or "system"
    latency = msg.get("latency_ms") or 0
    citations = msg.get("citations") or []
    web_sources = msg.get("web_sources") or []
    report = msg.get("verification_report")
    conflicts = report.get("conflicts") or [] if isinstance(report, dict) else []

    mode_labels = {
        "grounded": "Grounded in Documents",
        "web_grounded": "Grounded on Web",
        "hybrid_grounded": "Docs + Web",
        "chat": "AI Chat",
        "abstained": "Abstained",
    }
    st.caption(
        f"{mode_labels.get(mode, mode)} · `{model}` · {latency} ms · "
        f"{len(citations)} doc(s) · {len(web_sources)} web"
    )

    for conflict in conflicts:
        st.warning(f"Cross-Source Conflict: {conflict['detail']}")

    if citations or web_sources:
        with st.expander(
            f"Sources & Citations ({len(citations)} docs, {len(web_sources)} web)",
            expanded=False,
        ):
            for idx, cite in enumerate(citations, start=1):
                page = f"p.{cite['page_number']}" if cite.get("page_number") else "p.N/A"
                sec = cite.get("section_title") or "General"
                st.markdown(
                    f"**[C{idx}] {cite['filename']}** ({page}, {sec}, Score `{cite['score']:.3f}`)"
                )
                st.markdown(f"> {cite['excerpt']}")
            for idx, src in enumerate(web_sources, start=1):
                st.markdown(f"**[W{idx}] [{src['title']}]({src['url']})**")
                st.markdown(f"> {src['snippet']}")


# ---------------------------------------------------------------------------
# Workspace Views
# ---------------------------------------------------------------------------


def render_chat_workspace(
    scoped_doc_ids: list[str],
    chat_mode: str,
    enable_web: bool,
    top_k: int,
) -> None:
    col_new, col_info = st.columns([1, 4])
    with col_new:
        if st.button("New Chat Session", use_container_width=True):
            try:
                created = create_session()
                st.session_state["session_id"] = created["session_id"]
                st.rerun()
            except Exception as exc:
                st.error(str(exc))
    with col_info:
        if st.session_state.get("session_id"):
            st.caption(f"Active Session: `{st.session_state['session_id']}`")
        else:
            st.caption("Ask any question below to start a grounded conversation.")

    if st.session_state.get("session_id"):
        try:
            session_data = fetch_session(st.session_state["session_id"])
            for msg in session_data.get("messages", []):
                with st.chat_message(msg["role"]):
                    st.write(msg["content"])
                    if msg["role"] == "assistant":
                        _render_assistant_details(msg)
        except Exception as exc:
            st.warning(f"Could not load session history: {exc}")
            st.session_state["session_id"] = None

    chat_input_prompt = st.chat_input("Ask a question about your uploaded documents...")
    queued_prompt = st.session_state.pop("queued_prompt", None)
    if prompt := (chat_input_prompt or queued_prompt):
        with st.chat_message("user"):
            st.write(prompt)
        with (
            st.chat_message("assistant"),
            st.spinner("Running LangGraph, retrieving context, and auditing claims..."),
        ):
            try:
                result = ask_question(
                    question=prompt,
                    session_id=st.session_state.get("session_id"),
                    document_ids=scoped_doc_ids or None,
                    top_k=top_k,
                    chat_mode=chat_mode,
                    enable_web_search=enable_web,
                )
                st.session_state["session_id"] = result["session_id"]
                st.write(result["answer"])
                _render_assistant_details(result)
            except Exception as exc:
                st.error(str(exc))


def render_admin_console() -> None:
    st.subheader("Logs Explorer (All Logs & Individual Log Inspection)")

    user_options: dict[str, str | None] = {
        "All Users (All Logs)": None,
        "System / Anonymous (-)": "-",
    }
    try:
        users_data = fetch_admin_users()
        for u in users_data.get("items", []):
            user_options[f"{u['email']} ({u['role'].upper()})"] = u["user_id"]
    except Exception:
        pass

    c1, c2, c3, c4, c5 = st.columns([2.2, 1.1, 1.5, 1.8, 0.9])
    with c1:
        selected_user_label = st.selectbox("User Scope", options=list(user_options.keys()))
    with c2:
        selected_level = st.selectbox(
            "Level", options=["ALL", "INFO", "WARNING", "ERROR", "CRITICAL", "DEBUG"]
        )
    with c3:
        request_filter = st.text_input("Request ID", placeholder="e.g. a1b2c3d4")
    with c4:
        search_filter = st.text_input("Search Message", placeholder="keyword or route")
    with c5:
        st.write("")
        if st.button("Refresh", use_container_width=True):
            st.rerun()

    try:
        logs_data = fetch_admin_logs(
            level=selected_level,
            user_id=user_options[selected_user_label],
            request_id=request_filter.strip() or None,
            search=search_filter.strip() or None,
            limit=200,
        )
    except Exception as exc:
        st.error(f"Failed to load logs: {exc}")
        return

    items = logs_data.get("items", [])
    counts = logs_data.get("level_counts", {})
    m1, m2, m3 = st.columns(3)
    m1.metric("Matching Logs", logs_data.get("total", 0))
    m2.metric("Warnings", counts.get("WARNING", 0))
    m3.metric("Errors", counts.get("ERROR", 0) + counts.get("CRITICAL", 0))

    if not items:
        st.info("No log entries matched the selected filters.")
        return

    st.dataframe(
        [
            {
                "Log ID": item["log_id"],
                "Timestamp": item["ts"][:19],
                "Level": item["level"],
                "User": item.get("user_email") or item["user_id"],
                "Request ID": item["request_id"],
                "Logger": item["logger"],
                "Message": item["message"][:110],
            }
            for item in items
        ],
        hide_index=True,
        use_container_width=True,
    )

    st.markdown("#### Inspect Individual Log")
    log_choices = {
        f"[{item['log_id']}] {item['level']} · {item.get('user_email') or item['user_id']} · "
        f"{item['message'][:65]}": item["log_id"]
        for item in items
    }
    selected_log_label = st.selectbox(
        "Select an individual log record", options=list(log_choices.keys())
    )
    if selected_log_label:
        try:
            detail = fetch_individual_log(log_choices[selected_log_label])
            entry = detail["entry"]
            d1, d2, d3, d4 = st.columns(4)
            d1.caption(f"**Log ID:** `{entry['log_id']}`")
            d2.caption(f"**Level:** `{entry['level']}`")
            d3.caption(f"**Request ID:** `{entry['request_id']}`")
            d4.caption(f"**User:** `{entry.get('user_email') or entry['user_id']}`")
            st.code(detail["raw_json"], language="json")

            correlated = detail.get("correlated_logs") or []
            if len(correlated) > 1:
                with st.expander(
                    f"Correlated Request Trace (`{entry['request_id']}`, {len(correlated)} events)",
                    expanded=False,
                ):
                    for ev in correlated:
                        st.caption(
                            f"`{ev['log_id']}` · `{ev['ts']}` · **{ev['level']}** · "
                            f"`{ev['logger']}` — {ev['message']}"
                        )
        except Exception as exc:
            st.error(f"Could not inspect log entry: {exc}")


# ---------------------------------------------------------------------------
# Application Entrypoint
# ---------------------------------------------------------------------------


def main() -> None:
    st.set_page_config(
        page_title="Grounded RAG Document Assistant",
        page_icon="📚",
        layout="wide",
    )

    if not st.session_state.get("access_token") or not st.session_state.get("current_user"):
        render_login_page()
        return

    user = st.session_state["current_user"]
    role = str(user.get("role", "user")).lower()
    display_name = user.get("full_name") or user.get("email")

    with st.sidebar:
        st.markdown(f"**{display_name}** (`{role.upper()}`)")
        st.caption(user.get("email", ""))
        if st.button("Sign Out", use_container_width=True):
            st.session_state.clear()
            st.rerun()

        st.divider()
        ready_ok, _ = fetch_health()
        st.caption("Backend: Ready" if ready_ok else "Backend: Not Ready")

        if role == "admin":
            st.info("Administrator access is restricted to Logging.")
            scoped_doc_ids: list[str] = []
            chat_mode = "hybrid"
            enable_web = False
            top_k = 6
        else:
            chat_mode_label = st.selectbox(
                "Assistant Mode",
                options=[
                    "Hybrid (Docs + Web + AI Chat)",
                    "Strict Documents Only",
                    "Web Search Only",
                    "General AI Chat",
                ],
                index=0,
            )
            chat_mode = {
                "Hybrid (Docs + Web + AI Chat)": "hybrid",
                "Strict Documents Only": "strict_docs",
                "Web Search Only": "web_only",
                "General AI Chat": "general_chat",
            }[chat_mode_label]
            enable_web = st.checkbox(
                "Enable Live Web Search (DDGS)",
                value=True,
                disabled=(chat_mode in {"strict_docs", "general_chat"}),
            )
            top_k = st.slider("Top-K Chunks", min_value=1, max_value=12, value=6)

            st.divider()
            st.subheader("Documents")
            uploaded = st.file_uploader(
                "PDF, DOCX, TXT (max 20 MB)", type=["pdf", "docx", "txt"]
            )
            if uploaded is not None and st.button("Upload & Index", use_container_width=True):
                try:
                    with st.spinner("Uploading and indexing document..."):
                        staged = upload_document(uploaded.name, uploaded.getvalue(), uploaded.type)
                        final_doc = poll_document_until_done(staged["document_id"])
                    if final_doc["status"] == "COMPLETED":
                        st.success(
                            f"Indexed `{final_doc['filename']}` "
                            f"({final_doc.get('chunk_count', 0)} chunks)"
                        )
                    else:
                        st.error(
                            f"Failed: {final_doc.get('error_code')} — "
                            f"{final_doc.get('error_message')}"
                        )
                except Exception as exc:
                    st.error(str(exc))

            docs: list[dict[str, Any]] = []
            try:
                docs = fetch_documents()
            except Exception as exc:
                st.warning(f"Could not load documents: {exc}")

            completed_docs = [d for d in docs if d["status"] == "COMPLETED"]
            label_to_id = {
                f"{d['filename']} ({d['document_id'][:8]})": d["document_id"]
                for d in completed_docs
            }
            selected_labels = st.multiselect(
                "Scope to docs (optional)", options=list(label_to_id.keys())
            )
            scoped_doc_ids = [label_to_id[lbl] for lbl in selected_labels]

            for doc in docs:
                c1, c2 = st.columns([4, 1])
                with c1:
                    chunks = doc.get("chunk_count")
                    info = f"{doc['status']}" + (
                        f" · {chunks} chunks" if chunks is not None else ""
                    )
                    st.caption(f"**{doc['filename']}** — `{info}`")
                with c2:
                    if st.button("🗑️", key=f"del_{doc['document_id']}", help="Delete document"):
                        try:
                            delete_document(doc["document_id"])
                            st.rerun()
                        except Exception as exc:
                            st.error(str(exc))

    if role == "admin":
        st.title("Administrator Logging Dashboard")
        render_admin_console()
    else:
        st.title("Grounded RAG Document Assistant")
        render_chat_workspace(scoped_doc_ids, chat_mode, enable_web, top_k)


if __name__ == "__main__":
    main()
