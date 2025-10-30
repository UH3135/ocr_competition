import base64
from io import BytesIO
from typing import Optional, List
from PIL import Image
import easyocr
from ocr_base import OCRBase


class EasyOCRModel(OCRBase):
    """EasyOCR 모델 구현"""

    def __init__(self, config: Optional[dict] = None):
        """
        Args:
            config: EasyOCR 설정
                - languages: 언어 리스트 (기본값: ['ko', 'en'])
                - gpu: GPU 사용 여부 (기본값: True)
                - other easyocr.Reader 파라미터들
        """
        super().__init__(config)

        languages = self.config.get('languages', ['ko', 'en'])
        gpu = self.config.get('gpu', True)

        # EasyOCR Reader 초기화
        self.reader = easyocr.Reader(languages, gpu=gpu)

    def extract_text(self, base64_image: str) -> str:
        """
        base64 이미지에서 텍스트 추출

        Args:
            base64_image: base64로 인코딩된 이미지 문자열

        Returns:
            추출된 텍스트
        """
        # base64 디코딩
        if ',' in base64_image:
            base64_image = base64_image.split(',')[1]

        image_data = base64.b64decode(base64_image)
        image = Image.open(BytesIO(image_data))

        # PIL Image를 numpy array로 변환
        import numpy as np
        image_array = np.array(image)

        # OCR 실행
        results = self.reader.readtext(image_array)

        # 결과에서 텍스트만 추출하여 결합
        texts = [result[1] for result in results]
        return ' '.join(texts)

    def get_model_name(self) -> str:
        """
        OCR 모델의 이름 반환

        Returns:
            모델 이름
        """
        languages = self.config.get('languages', ['ko', 'en'])
        return f"EasyOCR ({', '.join(languages)})"
