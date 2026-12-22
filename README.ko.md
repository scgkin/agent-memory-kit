# Agent Memory Kit 🧠

> 감사 가능한 로컬 우선 AI 에이전트 장기 메모리 및 컨텍스트 패킹. 의존성 0, SQLite 파일 하나, 모든 검색 결정 설명 가능.

🌐 [English](README.md) · [简体中文](README.zh-CN.md) · [Русский](README.ru.md) · [한국어](README.ko.md)

**절대 제약: 메모리는 로컬을 절대 떠나지 않음; 똑똑하고, 가볍고, 빠르고 정확하게.**

## 기능
- 세 가지 메모리(의미/일화/절차), 태그, 중요도, 출처, TTL, 고정
- 설명 가능한 하이브리드 검색: 어휘 + 선택적 로컬 의미 검색(fastembed, 오프라인), RRF 융합, `score_parts` 세부 점수
- 수정이 역사를 덮어쓰지 않음: supersede 체인, explain, restore
- 컨텍스트 패킹: 토큰 예산, 고정 상한, 신뢰할 수 없는 데이터 표시
- 중국어 검색: CJK unigram+bigram, 형태소 분석기 불필요
- 정직한 망각: 물리적 삭제, 가져오기 정확 중복 제거, 근사 중복은 보고만
- 뇌에서 착안한 결정적 메커니즘: 신규성 salience, 확인된 도움에만 강화되는 stability, 1홉 연상, consolidate 읽기 전용 보고
- CLI + 실험적 MCP 어댑터(stdio, namespace 필수, 삭제 미제공)
- 여러 에이전트가 같은 DB 공유; namespace는 분리이지 접근 제어가 아님

## 빠른 시작
```bash
git clone https://github.com/scgkin/agent-memory-kit
cd agent-memory-kit
python3 examples/demo.py
python3 -m unittest discover -s tests
```
선택적 의미 계층: `pip install -e ".[semantic]"` (클론 후 로컬 설치; PyPI 미게시).

에이전트 자동 설치: [AGENTS.md](AGENTS.md) 참조.

## 라이선스
PolyForm Noncommercial 1.0.0 — **상업적 사용 금지**. © scgkin.
