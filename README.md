![Status](https://img.shields.io/badge/Status-v0.1%20Engine%20Ready-brightgreen "Status") ![Python](https://img.shields.io/badge/Python-3.11%2B-blue "Python") ![3D](https://img.shields.io/badge/3D-Trimesh%20%2F%20SciPy-orange "3D") ![License](https://img.shields.io/badge/License-MIT-green "License")

# Dental_016

## 개요

`Dental_016`은 치과 3D 표면 메쉬(`.stl`, `.ply`, `.obj`) 간의 강체 정합(Rigid Registration) 및 정량적 형상 편차 분석을 수행하는 헤드리스(Headless) Python 엔진 모듈입니다.

GUI 툴(`3D Slicer` 등)에 종속되지 않도록 순수 Python(`trimesh`, `scipy`, `numpy`) 기반으로 재설계되었으며, 향후 `Dental_CBCT_Reader` 등 상위 3D 치과 영상 애플리케이션의 하위 부품으로 바로 조립할 수 있는 단일 Python API(`compare_meshes`) 및 CLI 인터페이스를 제공합니다.

- [주요 기능]:
  - 다중 포맷 로드 및 유연한 배치 페어링 (`PLY-STL`, `STL-STL`, `CSV/TSV` 매니페스트 지원)
  - 3점 이상 해부학적 랜드마크 기반 Kabsch 강체 정합 + Trimmed ICP 정밀 정합 (랜드마크 존재 시 중심점 강제 덮어쓰기 방지)
  - 양방향 대칭 Hausdorff 거리(`comp -> ref`, `ref -> comp`, `symmetric`), 부호 있는(Signed `+/-`) 및 부호 없는(Unsigned) 표면 거리, RMS, Mean, Median, 95th Percentile, 허용 오차(`±tolerance_mm`) 이내 정점 비율 산출
  - JSON 구조화 리포트, Excel(`.xlsx`)/CSV 배치 요약표, 정점 컬러맵이 입혀진 3D 히트맵 메쉬(`.ply`/`.glb`), 편차 분포 히스토그램 PNG 자동 생성

## 설치 및 실행 방법

### 1. 의존성 설치
```bash
pip install -r requirements.txt
```

### 2. 단일 메쉬 쌍 비교 (CLI)
```bash
python -m src.cli compare --reference ref.ply --comparison comp.stl --output-dir outputs --tolerance-mm 0.25
```

### 3. 폴더 배치 비교 (CLI)
```bash
python -m src.cli batch --input-dir ./mesh_pairs --ref-ext .ply --comp-ext .stl --output-dir outputs
```

### 4. Python 모듈 호출 예시
```python
from src import compare_meshes

result = compare_meshes(
    reference="ref.stl",
    comparison="comp.stl",
    signed=True,
    tolerance_mm=0.25,
    output_dir="outputs",
)
print(result.to_record())
```

### 5. 단위 테스트 실행
```bash
pytest tests/ -v
```

## 출처 및 라이선스

- 본 모듈의 소스 코드는 `MIT License` (`Copyright (c) 2026 Hyunchan An`)를 따릅니다.
- 3점 랜드마크 + ICP 기반 치과 3D 메쉬 배치 비교 워크플로우 설계는 Reymus et al. (2026, *Journal of Dentistry*, 175, 106864) 및 `mreymus/MeshComparisonTool` (`MIT License`)을 참고하여 헤드리스 순수 Python 아키텍처(양방향 대칭 Hausdorff, Signed Distance, Trimmed ICP, 3D 컬러 히트맵 출력 추가)로 재구현했습니다.
