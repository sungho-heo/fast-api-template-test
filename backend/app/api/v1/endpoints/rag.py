# app/api/v1/endpoints/rag.py
from fastapi import APIRouter, UploadFile, File, HTTPException
from app.services.llm_service import llm_service
from app.services.ocr_service import ocr_service
from app.services.vector_service import vector_service  

router = APIRouter()

@router.post("/upload-document")
async def upload_document(file: UploadFile = File(...)):
    """
    문서 이미지(PNG/JPG 등)를 업로드하면 
    1. PaddleOCR로 텍스트를 추출하고 
    2. Qwen LLM이 카테고리 분류 및 3줄 요약을 수행하는 API
    """
    try:
        # ① 사용자가 보낸 파일의 파일명과 확장자 검증 (PNG, JPG 등 이미지인지 체크)
        if not file.filename.lower().endswith(('.png', '.jpg', '.jpeg')):
            raise HTTPException(status_code=400, detail="지원하지 않는 파일 형식입니다. 이미지 파일만 업로드해 주세요.")
            
        # 2. 파일 바이트 읽기 및 OCR 텍스트 추출        
        file_bytes = await file.read()
        extracted_text = ocr_service.extract_text_from_bytes(file_bytes)

        
        # 만약 OCR 내부에서 에러 문구가 반환되었다면 처리
        if "에러 발생" in extracted_text or not extracted_text.strip():
            return {
                "status": "fail",
                "message": "텍스트 추출 실패"
            }
            
        # ④ 지시 이행 능력이 뛰어난 Qwen을 위한 전문 분류/요약 프롬프트 조립
        prompt = f"""
아래 [추출된 문서 내용]을 면밀히 분석하고 요구사항을 완벽히 수행하세요.

[요구사항]
1. 이 문서의 카테고리를 '영수증', '계약서', '보고서', '기타' 중 딱 하나로만 지정하여 '카테고리: [결과]' 형태로 첫 줄에 출력하세요.
2. 문서의 핵심 요약을 3줄 이내로 명확하게 작성하세요.

[추출된 문서 내용]
{extracted_text}
"""
        
        # ⑤ 서비스 레이어의 Qwen 모델 호출
        ai_response = llm_service.ask_exaone(prompt)  # (메서드명은 그대로 유지됨)
        
# 4. 🔥 [Vector DB 저장 레이어 추가]
        # 메타데이터에는 나중에 필터링하거나 출처를 찾을 수 있도록 파일명과 AI 분석 결과를 함께 묶어줍니다.
        metadata = {
            "file_name": file.filename,
            "ai_analysis": ai_response
        }
    
        # OCR로 추출된 날것의 텍스트와 메타데이터를 벡터 저장소에 저장합니다.
        db_success = vector_service.save_document(text=extracted_text, metadata=metadata)
        
        if not db_success:
            return {"status": "partial_success", "message": "AI 분석은 완료되었으나 Vector DB 저장이 실패했습니다."}
        # 5. 최종 결과 반환
        return {
            "status": "success",
            "message": "문서 OCR 분석 및 Vector DB 저장 완료!",
            "file_name": file.filename,
            "extracted_text": extracted_text,
            "ai_analysis": ai_response
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"서버 내부 처리 오류: {str(e)}")
    
@router.get("/query")
async def query_knowledge(question: str):
    """
    사용자가 질문을 던지면 
    1. Vector DB(Chroma)에서 가장 유사한 문서 내용을 찾아오고
    2. 그 내용을 컨텍스트로 삼아 Qwen LLM이 최종 답변을 생성하는 RAG 완성형 API
    """
    try:
        # ① 질문과 가장 관련된 문서를 Vector DB에서 최대 2개 검색해옵니다.
        related_docs = vector_service.search_similar_documents(query=question, k=2)
        
        if not related_docs:
            return {
                "status": "success",
                "answer": "죄송합니다. 관련 문서를 데이터베이스에서 찾을 수 없어 답변이 어렵습니다."
            }
            
        # ② 찾아온 문서들의 본문 내용을 하나의 참고 컨텍스트 문자열로 합칩니다.
        context_chunks = []
        source_files = []
        
        for doc in related_docs:
            context_chunks.append(doc.page_content)
            # 메타데이터에 저장해둔 원본 파일명 추출
            if "file_name" in doc.metadata:
                source_files.append(doc.metadata["file_name"])
                
        context_text = "\n---\n".join(context_chunks)
        
        # ③ 지시 이행 능력이 뛰어난 Qwen을 위해 지식 컨텍스트를 주입한 프롬프트 조립 (RAG의 핵심)
        prompt = f"""
당신은 사용자가 업로드한 지식 베이스를 바탕으로 답변하는 전문 RAG 어시스턴트입니다.
반드시 아래 제공된 [참고 문서 내용]만을 기반으로 하여 사용자의 [질문]에 정확하고 친절하게 답변하세요. 
문서에 없는 내용을 임의로 지어내어 답변(환각)하지 마세요.

[참고 문서 내용]
{context_text}

[질문]
{question}

[답변 가이드]
최종 답변 뒤에 참고한 원본 파일 정보(출처)를 '출처: [파일명]' 형태로 반드시 명시해 주세요.
"""
        
        # ④ Qwen 모델 호출하여 답변 생성
        ai_answer = llm_service.ask_exaone(prompt)
        
        # ⑤ 결과 반환
        return {
            "status": "success",
            "question": question,
            "answer": ai_answer,
            "referenced_sources": list(set(source_files))  # 중복 제거한 출처 파일 목록
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"RAG 검색 처리 중 오류 발생: {str(e)}")