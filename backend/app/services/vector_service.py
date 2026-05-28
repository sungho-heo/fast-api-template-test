from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
import os

class VectorService:
    def __init__(self):
        # 1. Ollama를 이용해 다운받은 bge-m3 임베딩 모델을 연결합니다.
        self.embeddings = OllamaEmbeddings(model="bge-m3")
        
        # 2. 데이터가 저장될 로컬 폴더 경로 지정 (프로젝트 루트의 chroma_db 폴더)
        self.db_dir = os.path.join(os.getcwd(), "chroma_db")
        
        # 3. Chroma Vector DB 초기화
        self.vector_store = Chroma(
            collection_name="uploaded_documents",
            embedding_function=self.embeddings,
            persist_directory=self.db_dir
        )

    def save_document(self, text: str, metadata: dict) -> bool:
        """OCR 텍스트와 파일명 등의 메타데이터를 벡터화하여 DB에 저장하는 함수"""
        try:
            # 랭체인 규격의 Document 객체로 포장합니다.
            doc = Document(page_content=text, metadata=metadata)
            
            # DB에 저장 (이때 자동으로 임베딩 모델이 돌아가며 글자를 숫자로 바꿉니다)
            self.vector_store.add_documents([doc])
            return True
        except Exception as e:
            print(f"Vector DB 저장 에러: {str(e)}")
            return False

    def search_similar_documents(self, query: str, k: int = 2):
        """사용자의 질문과 '의미가 가장 유사한' 문서 내용을 찾아오는 함수"""
        try:
            # 질문과 가장 닮은 문서 k개를 검색
            results = self.vector_store.similarity_search(query, k=k)
            return results
        except Exception as e:
            print(f"Vector DB 검색 에러: {str(e)}")
            return []

# 싱글톤 인스턴스 생성
vector_service = VectorService()



