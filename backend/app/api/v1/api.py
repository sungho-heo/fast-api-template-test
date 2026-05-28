from fastapi import APIRouter
from app.api.v1.endpoints import rag  # rag import함.

api_router = APIRouter()

# 기존에 있던 라우터들...
# api_router.include_router(login.router, tags=["login"])
# api_router.include_router(users.router, prefix="/users", tags=["users"])

# 💡 우리가 만든 RAG/LLM용 라우터를 새로 등록합니다.
api_router.include_router(rag.router, prefix="/rag", tags=["AI & RAG"])