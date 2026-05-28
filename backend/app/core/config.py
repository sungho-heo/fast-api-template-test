from pydantic_settings import BaseSettings
from pydantic import Field # 💡 Field를 import 합니다.



class Settings(BaseSettings):
    PROJECT_NAME: str = "AI Document Classifier & RAG"

    # 모델설정
    OLLAMA_BASE_URL: str = "http://localhost:11434"
    LLM_MODEL_NAME: str = "qwen2.5:3b"  # 👈 여기에 모델을 지정함.

    # db세팅.
    DATABASE_URL: str = Field(default=...)

    class Config:
        env_file = "../.env"
        env_file_encoding = "utf-8"


settings = Settings()
