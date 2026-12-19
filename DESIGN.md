---
name: 서명 매칭 분석
description: 원본 사진과 엔진 판정을 중심으로 한 로컬 분석 작업 화면
colors:
  primary: "#176342"
  rejected: "#a22e35"
  extra-stroke: "#246bab"
  foreground: "#202923"
  muted: "#58635b"
  background: "#f5f6f4"
  surface: "#ffffff"
  divider: "#d8ddd8"
typography:
  body:
    fontFamily: '-apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif'
    fontSize: "14px"
    lineHeight: 1.55
  title:
    fontFamily: '-apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif'
    fontSize: "21px"
    fontWeight: 650
    letterSpacing: "-0.025em"
rounded:
  control: "5px"
spacing:
  section: "26px"
  comparison-gap: "18px"
---

## Overview

밝고 절제된 작업 화면이다. 좌측 입력과 우측 사진 분석을 구분하며 판정, 원본 사진, 후보 비교가 시각적 중심이다. 아래 내용은 현재 HTML, CSS, JavaScript의 구현을 기록한다.

## Colors

**판정 색상 규칙.** 초록은 검색 동작과 승인 판정, 빨강은 거부 판정과 누락 획, 파랑은 추가 획에 사용한다. 판정은 색뿐 아니라 MATCH / NO_MATCH 문자열로도 표시한다. 중립 바탕과 흰 입력 영역은 얇은 구분선으로 나뉜다.

## Typography

운영체제 기본 sans-serif를 사용한다. 본문보다 작은 안내문과 표는 (12px), 섹션 제목은 (15px, 650), 판정은 (21px)이다. 처리 시간과 표의 값에는 tabular 숫자를 적용한다. JSON 진단만 기본 monospace로 표시한다.

## Layout

헤더 최소 높이는 (72px)이다. 본문 최대 너비는 (1800px), 기본 좌측 열은 (300px), 작업 영역 여백은 (26px 32px)이다. 사진은 중앙 정렬하며 표시 높이를 최대 (520px)로 제한하고 비율을 유지한다.

비교 영역은 기본 두 열, (1400px) 이상에서는 네 열이다. (850px) 이하에서는 좌측 열이 (230px)로 줄고 판정 헤더와 저장 필드가 세로로 쌓인다. (600px) 이하에서는 입력과 분석이 단일 열로 이어지며 비교 영역은 두 열을 유지한다. 모바일 작업 영역 좌우 여백은 (16px)이다.

## Elevation & Depth

그림자는 없다. 사진 바탕의 옅은 회녹색, 흰 이미지 영역, 얇은 테두리로 구획한다. 모달이나 떠 있는 도구 모음은 없다.

## Shapes

입력과 버튼은 작은 모서리 곡률을 사용한다. 사진과 비교 프레임은 직사각형이다. 후보 다각형은 원본 이미지 위 SVG로 표시하며 승인 시 실선, 거부 시 점선 (7px / 5px)이다. 외곽선 두께 (3px)는 화면 배율과 무관하게 유지된다.

## Components

검색 버튼은 전체 너비의 초록 기본 동작이다. 보조 버튼은 흰색 또는 투명 바탕과 테두리를 사용한다. hover에는 옅은 녹색 바탕, 기본 검색 버튼에는 더 짙은 초록을 적용한다. 비활성 버튼은 opacity (0.48), 키보드 초점은 (3px) 외곽선과 (3px) 간격이다.

업로드는 네이티브 파일 입력을 포함한 라벨이며 파일명과 기준 이미지 미리보기를 제공한다. 검색 중 입력 교체, 백엔드 변경, 초기화는 비활성화된다. 로딩과 오류는 텍스트 상태로 표시한다. 별도 애니메이션은 없다.

사진은 실제 업로드 이미지를 표시하고 엔진이 반환한 후보만 덧그린다. 후보 확대, 정렬 기준, 정렬 후보, 획 차이는 각각 고정 높이의 비교 프레임에 들어간다. 아직 실행하지 않은 비교에는 빈 상태 문구가 나타난다.

상세 진단은 네이티브 details / summary로 접는다. 내보내기는 예상 판정 select, 메모 textarea, JSON 저장 버튼으로 구성한다.

## Do's and Don'ts

- Do: 사진 비율과 원본 좌표 기반 후보 표시를 유지한다.
- Do: 거부 후보를 빨강 점선과 설명문으로 표시한다.
- Don't: 지표를 진위 확률로 표현하지 않는다.
- Don't: 작업 화면에 브랜드 홍보나 랜딩 구성을 추가하지 않는다.
