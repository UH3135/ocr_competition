import base64
from io import BytesIO
from typing import Optional
from PIL import Image
import numpy as np
from paddleocr import PaddleOCR
from ocr_base import OCRBase


class PaddleOCRModel(OCRBase):
    """PaddleOCR 모델 구현"""

    def __init__(self, config: Optional[dict] = None):
        """
        Args:
            config: PaddleOCR 설정
                - lang: 언어 (기본값: 'korean')
                - use_angle_cls: 각도 분류 사용 여부 (기본값: True)
                - use_gpu: GPU 사용 여부 (기본값: True)
                - show_log: 로그 출력 여부 (기본값: False)
                - other PaddleOCR 파라미터들
        """
        super().__init__(config)

        lang = self.config.get('lang', 'korean')
        use_angle_cls = self.config.get('use_angle_cls', True)
        use_gpu = self.config.get('use_gpu', True)
        show_log = self.config.get('show_log', False)

        # PaddleOCR 초기화
        self.ocr = PaddleOCR(
            lang=lang,
            use_angle_cls=use_angle_cls,
            use_gpu=use_gpu,
            show_log=show_log
        )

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
        image_array = np.array(image)

        # OCR 실행
        results = self.ocr.ocr(image_array, cls=self.config.get('use_angle_cls', True))

        # 결과에서 텍스트만 추출하여 결합
        texts = []
        if results and results[0]:
            for line in results[0]:
                if line and len(line) >= 2:
                    texts.append(line[1][0])  # line[1][0]이 인식된 텍스트

        return ' '.join(texts)

    def get_model_name(self) -> str:
        """
        OCR 모델의 이름 반환

        Returns:
            모델 이름
        """
        lang = self.config.get('lang', 'korean')
        return f"PaddleOCR ({lang})"
