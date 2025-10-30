import base64
import logging
from pathlib import Path
from typing import List, Dict
from datetime import datetime
from ocr_base import OCRBase
from ocr_factory import OCRFactory
from metrics import calculate_cer, calculate_cer_detailed
from dataset_loader import KoreanOCRDatasetLoader

# 로깅 설정
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)


def image_to_base64(image_path: str) -> str:
    """
    이미지 파일을 base64 문자열로 변환

    Args:
        image_path: 이미지 파일 경로

    Returns:
        base64로 인코딩된 이미지 문자열
    """
    with open(image_path, "rb") as image_file:
        encoded = base64.b64encode(image_file.read()).decode('utf-8')
    return encoded


class OCRTester:
    """OCR 모델 테스트 클래스"""

    def __init__(self, ocr_model: OCRBase):
        """
        Args:
            ocr_model: 테스트할 OCR 모델 인스턴스
        """
        self.ocr_model = ocr_model

    def test_single(self, base64_image: str, ground_truth: str, sample_idx: int = None) -> Dict:
        """
        단일 이미지 테스트

        Args:
            base64_image: base64로 인코딩된 이미지 문자열
            ground_truth: 정답 텍스트
            sample_idx: 샘플 인덱스 (로깅용)

        Returns:
            테스트 결과 딕셔너리
        """
        idx_str = f"[Sample {sample_idx}] " if sample_idx is not None else ""

        # OCR 실행
        logging.info(f"{idx_str}OCR 텍스트 추출 시작...")
        prediction = self.ocr_model.extract_text(base64_image)
        logging.info(f"{idx_str}OCR 완료 - 추출된 텍스트: {prediction[:50]}{'...' if len(prediction) > 50 else ''}")

        # CER 계산
        logging.info(f"{idx_str}CER 계산 중...")
        cer, details = calculate_cer_detailed(prediction, ground_truth)
        logging.info(f"{idx_str}CER: {cer:.4f}")

        result = {
            "model_name": self.ocr_model.get_model_name(),
            "prediction": prediction,
            "ground_truth": ground_truth,
            "cer": cer,
            "details": details
        }

        return result

    def test_batch(self, test_data: List[Dict[str, str]]) -> Dict:
        """
        여러 이미지 배치 테스트

        Args:
            test_data: [{"image": base64_image, "ground_truth": text}, ...]

        Returns:
            배치 테스트 결과
        """
        logging.info(f"배치 테스트 시작 - 총 {len(test_data)}개 샘플")
        results = []
        total_cer = 0.0

        for idx, data in enumerate(test_data):
            logging.info(f"\n{'='*60}")
            logging.info(f"처리 중: {idx + 1}/{len(test_data)}")

            base64_image = data["image"]
            ground_truth = data["ground_truth"]
            logging.info(f"Ground Truth: {ground_truth[:50]}{'...' if len(ground_truth) > 50 else ''}")

            result = self.test_single(base64_image, ground_truth, sample_idx=idx)
            result["index"] = idx
            results.append(result)

            total_cer += result["cer"]

        average_cer = total_cer / len(test_data) if test_data else 0.0

        logging.info(f"\n{'='*60}")
        logging.info(f"배치 테스트 완료!")
        logging.info(f"총 샘플 수: {len(test_data)}")
        logging.info(f"평균 CER: {average_cer:.4f}")
        logging.info(f"{'='*60}\n")

        return {
            "model_name": self.ocr_model.get_model_name(),
            "total_samples": len(test_data),
            "average_cer": average_cer,
            "results": results
        }

    def print_result(self, result: Dict):
        """테스트 결과 출력"""
        print(f"\n{'='*60}")
        print(f"Model: {result['model_name']}")
        print(f"{'='*60}")
        print(f"Prediction:    {result['prediction']}")
        print(f"Ground Truth:  {result['ground_truth']}")
        print(f"CER:           {result['cer']:.4f}")
        print(f"Edit Distance: {result['details']['edit_distance']}")
        print(f"{'='*60}\n")

    def print_batch_result(self, batch_result: Dict):
        """배치 테스트 결과 출력"""
        print(f"\n{'='*60}")
        print(f"Batch Test Results - {batch_result['model_name']}")
        print(f"{'='*60}")
        print(f"Total Samples:  {batch_result['total_samples']}")
        print(f"Average CER:    {batch_result['average_cer']:.4f}")
        print(f"{'='*60}\n")

        for result in batch_result['results']:
            print(f"[Sample {result['index']}]")
            print(f"  Prediction:   {result['prediction']}")
            print(f"  Ground Truth: {result['ground_truth']}")
            print(f"  CER:          {result['cer']:.4f}")
            print()


def get_model_config(model_type: str) -> Dict:
    """
    모델별 설정 반환

    Args:
        model_type: 모델 타입

    Returns:
        모델 설정 딕셔너리
    """
    configs = {
        "easyocr": {
            'languages': ['ko', 'en'],
            'gpu': False
        },
        "paddle": {
            'lang': 'korean',
            'use_angle_cls': True,
            'use_gpu': False,
            'show_log': False
        },
        "deepseek": {
            'model_name': 'deepseek-ai/DeepSeek-OCR',
            'prompt': '<image>\nFree OCR. ',
            'base_size': 1024,
            'image_size': 640,
            'crop_mode': True,
            'use_gpu': False,
            'gpu_device': '0'
        }
    }
    return configs.get(model_type, {})


def print_comparison_result(all_results: List[Dict]):
    """
    여러 모델의 테스트 결과 비교 출력

    Args:
        all_results: 각 모델의 배치 테스트 결과 리스트
    """
    print(f"\n{'='*80}")
    print(f"{'모델 성능 비교 결과':^80}")
    print(f"{'='*80}\n")

    # 요약 테이블
    print(f"{'모델':<30} {'평균 CER':<15} {'총 샘플 수':<15} {'실행 시간':<15}")
    print(f"{'-'*80}")

    for result in all_results:
        model_name = result['model_name']
        avg_cer = result['average_cer']
        total_samples = result['total_samples']
        elapsed_time = result.get('elapsed_time', 0.0)

        print(f"{model_name:<30} {avg_cer:<15.4f} {total_samples:<15} {elapsed_time:<15.2f}초")

    print(f"{'='*80}\n")

    # 최고 성능 모델 찾기
    best_model = min(all_results, key=lambda x: x['average_cer'])
    print(f"최고 성능 모델: {best_model['model_name']} (CER: {best_model['average_cer']:.4f})")
    print(f"{'='*80}\n")


def main():
    """메인 실행 함수"""
    start_time = datetime.now()
    logging.info("="*60)
    logging.info("OCR 테스트 프로그램 시작")
    logging.info("="*60)

    # 테스트할 모델 리스트 설정
    model_types = ["easyocr", "paddle", "deepseek"]  # 원하는 모델들을 리스트로 설정
    logging.info("테스트할 모델: %s", ", ".join(model_types))

    # 테스트 모드 선택
    use_huggingface = True  # True: HuggingFace 데이터셋 사용, False: 로컬 이미지 사용
    logging.info("테스트 모드: %s", 'HuggingFace 데이터셋' if use_huggingface else '로컬 이미지')

    # 데이터셋 준비 (모든 모델이 동일한 데이터로 테스트)
    test_data = None
    if use_huggingface:
        logging.info("HuggingFace에서 Korean OCR 데이터셋 로드 중...")

        use_streaming = True
        loader = KoreanOCRDatasetLoader(split="train", streaming=use_streaming)
        loader.load()

        num_samples = 500
        logging.info("테스트 샘플 수: %s", num_samples if num_samples else '전체')

        test_data = loader.prepare_test_data(num_samples=num_samples)

    # 각 모델별로 테스트 실행
    all_results = []

    for model_type in model_types:
        try:
            logging.info("\n" + "="*60)
            logging.info("모델 테스트 시작: %s", model_type)
            logging.info("="*60)

            model_start_time = datetime.now()

            # 모델 설정 가져오기
            config = get_model_config(model_type)
            logging.info("모델 설정: %s", config)

            # OCR 모델 생성
            logging.info("OCR 모델 초기화 중...")
            ocr_model = OCRFactory.create_ocr(model_type, config)
            logging.info("OCR 모델 초기화 완료: %s", ocr_model.get_model_name())

            tester = OCRTester(ocr_model)

            if use_huggingface:
                # 배치 테스트 실행
                batch_result = tester.test_batch(test_data)
                tester.print_batch_result(batch_result)
            else:
                # 로컬 이미지로 단일 테스트
                image_path = "image.jpg"
                ground_truth = "정답 텍스트"
                logging.info("로컬 이미지 테스트: %s", image_path)

                if Path(image_path).exists():
                    logging.info("이미지를 base64로 변환 중...")
                    base64_image = image_to_base64(image_path)
                    logging.info("이미지 변환 완료")

                    result = tester.test_single(base64_image, ground_truth)
                    tester.print_result(result)
                    batch_result = {
                        "model_name": ocr_model.get_model_name(),
                        "total_samples": 1,
                        "average_cer": result["cer"],
                        "results": [result]
                    }
                else:
                    logging.error("이미지 파일이 없습니다: %s", image_path)
                    continue

            # 실행 시간 계산
            model_end_time = datetime.now()
            model_elapsed_time = (model_end_time - model_start_time).total_seconds()
            batch_result['elapsed_time'] = model_elapsed_time

            all_results.append(batch_result)

            logging.info("모델 테스트 완료: %s (실행 시간: %.2f초)", model_type, model_elapsed_time)

        except Exception as e:
            logging.error("모델 %s 테스트 중 오류 발생: %s", model_type, str(e))
            continue

    # 전체 결과 비교 출력
    if len(all_results) > 1:
        print_comparison_result(all_results)

    # 실행 시간 계산
    end_time = datetime.now()
    elapsed_time = (end_time - start_time).total_seconds()
    logging.info("="*60)
    logging.info("전체 실행 시간: %.2f초", elapsed_time)
    logging.info("OCR 테스트 프로그램 종료")
    logging.info("="*60)


if __name__ == "__main__":
    main()
