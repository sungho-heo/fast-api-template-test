from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate  # 💡 프롬프트 템플릿 import
from app.core.config import settings

class LLMService:
    def __init__(self):
        # core/config.py에서 등록한 주소와 모델을 가져와서 연결!
        self.llm = ChatOllama(
            base_url=settings.OLLAMA_BASE_URL,
            model=settings.LLM_MODEL_NAME,
            temperature=0.1,
        )

    def ask_exaone(self, prompt: str) -> str:
        """exaone 모델에게 질문을 던지고 답변을 받는 함수"""
        try:
            prompt_template = ChatPromptTemplate.from_messages([
                ("system", "당신은  QWEN 모델 기반 전문 AI 비서입니다. 친절하고 정중하게 한국어로 답변하세요. 모르는 것은 모른다고 솔직하게 답하세요."),
                ("user","{input}")
            ])

            # 프롬프트와 LLM을 파이프라인으로 연결 (| 기호 사용) |이건 값이 안나올수도있으니
            chain = prompt_template | self.llm

            # LangChain invoke 메서드를 사용해 모델에 프롬프트를 전달합니다.
            response = chain.invoke({"input":prompt})

            # 💡 response.content가 확실히 문자열(str)이 되도록 str()로 감싸주거나 
            # 강제 형변환을 해주지않으면 str로 이미 return을 한다고명시했기에 작성규칙에 경고표시가나옴.
            return str(response.content)
            
        except Exception as e:
            # 에러 발생 시에도 확실하게 문자열(str)을 반환하므로 -> str 규칙에 부합.
            return f"Ollama 연결 혹은 모델 호출 에러: {str(e)}"

# 클래스 '밖에서' 딱 한 번 인스턴스를 생성해서 추출함.
llm_service = LLMService()