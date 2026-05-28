from fastapi import FastAPI
from app.core.config import settings
from app.api.v1.api import api_router  # 💡 v1 라우터 허브를 가져옵니다.

app = FastAPI(title=settings.PROJECT_NAME)

app.include_router(api_router, prefix="/api/v1")

@app.get("/")
def root():
    return {"message":f"Welcome to {settings.PROJECT_NAME}"}