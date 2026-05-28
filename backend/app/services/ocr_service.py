from paddleocr import PaddleOCR
import numpy as np
import cv2

class OCRService:
    def __init__(self):
        # 💡 PaddleOCR 초기화 (첫 실행 시 한국어 모델 가중치를 자동으로 다운로드함
        # use_angle_cls=True: 문서 이미지가 뒤집히거나 기울어져 있으면 자동 보정
        self.ocr = PaddleOCR(use_angle_cls=True, lang="en", show_log=False,
                             det_db_thresh=0.3, det_db_box_thresh=0.5,drop_score=0.4)
            
    def extract_text_from_bytes(self, file_bytes: bytes) -> str:
        """업로드된 파일의 바이너리를 받아 해상도 보정 후 텍스트를 추출하는 함수"""
        try:
            nparr = np.frombuffer(file_bytes, np.uint8)
            image = cv2.imdecode(nparr, cv2.IMREAD_UNCHANGED)
            
            # 1. 만약 투명 채널이 있는 4채널 PNG 이미지라면 흰색 배경 합성
            if len(image.shape) == 3 and image.shape[2] == 4:
                alpha_channel = image[:, :, 3]
                rgb_channels = image[:, :, :3]
                white_background = np.ones_like(rgb_channels, dtype=np.uint8) * 255
                
                # 흰색배경작업.
                alpha_factor = alpha_channel[:, :, np.newaxis] / 255.0
                image = rgb_channels * alpha_factor + white_background * (1 - alpha_factor)
                # 💡 계산 후 연산 찌꺼기(float)를 정수(uint8)로 확실하게 변환!
                image = image.astype(np.uint8)
            
            # 2. 이미지 크기(가로/세로) 2배 뻥튀기 
            # (이 시점에서 image는 확실한 uint8 타입이므로 에러가 나지 않습니다)
            h, w, _ = image.shape
            image = cv2.resize(image, (w * 2, h * 2), interpolation=cv2.INTER_CUBIC)
            
            # 3. PaddleOCR 실행
            result = self.ocr.ocr(image, cls=True)
            
            extracted_words = []
            if result and result[0]:
                for line in result[0]:
                    text = line[1][0]
                    extracted_words.append(text)
            
            return " ".join(extracted_words)
            
        except Exception as e:
            return f"PaddleOCR 처리 중 에러 발생: {str(e)}"

# 싱글톤 인스턴스 수출
ocr_service = OCRService()





# 🔥 [글씨 인식률 극대화 핵심 옵션 추가]
# det_db_thresh 데이터민감도
# data_db_box_thresh 기본값(0.6)보다 낮춰서 희미하거나 화려한 배경 속 글자 상자도 다 잡아냄
# drop_score 신뢰도가 다소 낮아도(0.3 이상) 일단 글자로 판단하고 다 긁어모음 

# # =========================================================================
# # 🔥 [독립 테스트 코드] API 없이 이 파일만 단독 실행해서 OCR 테스트하는 구간!
# # =========================================================================
# if __name__ == "__main__":
#     import os
    
#     # 💡 테스트용 이미지 경로 (본인의 컴퓨터에 있는 아무 이미지나 영수증 경로로 바꿔주세요)
#     # 예: 프로젝트 루트나 backend 폴더에 test.jpg를 두고 테스트하시면 편합니다.
#     test_image_path = "test.png" 
    
#     print("====== 🚀 PaddleOCR 단독 테스트 시작 ======")
    
#     if not os.path.exists(test_image_path):
#         print(f"❌ 에러: 테스트할 이미지 파일({test_image_path})을 찾을 수 없습니다.")
#         print("💡 팁: 현재 폴더에 아무 이미지나 'test.jpg'로 저장하고 다시 실행해 보세요!")
#     else:
#         # 이미지를 바이너리(Bytes) 읽기 모드로 열어서 함수에 주입합니다.
#         with open(test_image_path, "rb") as f:
#             image_bytes = f.read()
            
#         print("🔄 이미지를 분석하고 있습니다... (첫 실행 시 다소 시간이 걸립니다)")
#         result_text = ocr_service.extract_text_from_bytes(image_bytes)
        
#         print("\n[🎯 OCR 최종 추출 결과]")
#         print(result_text)
#         print("==========================================")