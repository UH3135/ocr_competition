from abc import ABC, abstractmethod
from typing import Optional


class OCRBase(ABC):
    """OCR 모델의 기본 인터페이스"""

    def __init__(self, config: Optional[dict] = None):
        """
        Args:
            config: OCR 모델별 설정 옵션
        """
        self.config = config or {}

    @abstractmethod
    def extract_text(self, base64_image: str) -> str:
        """
        base64 이미지에서 텍스트 추출

        Args:
            base64_image: base64로 인코딩된 이미지 문자열

        Returns:
            추출된 텍스트
        """
        pass

    @abstractmethod
    def get_model_name(self) -> str:
        """
        OCR 모델의 이름 반환

        Returns:
            모델 이름
        """
        pass
