from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
from typing import List, Optional, Dict, Any
import os
import warnings
import re
import json
import numpy as np
import mysql.connector
import pinecone
from pinecone import Pinecone, ServerlessSpec

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_upstage import UpstageEmbeddings, ChatUpstage
from langchain.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_community.document_loaders import WebBaseLoader
from langchain.schema import Document
from langchain_pinecone import Pinecone, PineconeVectorStore
from rank_bm25 import BM25Okapi

warnings.filterwarnings("ignore")

# FastAPI 앱 초기화
app = FastAPI(title="청년정책 챗봇 API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:1234", "https://main.d3045r3mqux2ky.amplifyapp.com"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 요청/응답 모델
class ChatRequest(BaseModel):
    message: str

class ChatResponse(BaseModel):
    reply: str
    strategy: str
    profile: Dict[str, Any]
    keywords: List[str]

# 전역 변수 (앱 시작 시 초기화)
vectorstore = None
docs = None
llm = None
multi_query = None
query_router = None
reranker = None

# ==================== 클래스 정의 ====================

class MultiQueryGenerator:
    def __init__(self, llm):
        self.llm = llm
        self.prompt = ChatPromptTemplate.from_template(
            """당신은 질문을 분석하고 다양한 관점에서 재작성하는 전문가입니다.

            원본 질문: {question}

            이 질문을 3가지 다른 관점에서 재작성해주세요:
            1. 더 구체적인 버전
            2. 더 일반적인 버전
            3. 관련된 다른 측면을 강조한 버전

            각 질문은 한 줄로 작성하고, 번호 없이 질문만 출력하세요.
            """
        )

    def generate_queries(self, question: str) -> List[str]:
        chain = self.prompt | self.llm | StrOutputParser()
        response = chain.invoke({"question": question})
        queries = [q.strip() for q in response.split('\n') if q.strip()]
        return [question] + queries[:3]  # 원본 포함 최대 4개

class HybridRetriever:
    def __init__(self, vectorstore, documents: List[Document], k: int = 5):
        self.vectorstore = vectorstore
        self.documents = documents
        self.k = k

        # BM25 초기화
        tokenized_docs = [doc.page_content.split() for doc in documents]
        self.bm25 = BM25Okapi(tokenized_docs)

    def retrieve(self, query: str, alpha: float = 0.5) -> List[Document]:
        # Vector search
        vector_results = self.vectorstore.similarity_search(query, k=self.k * 2)

        # BM25 search
        tokenized_query = query.split()
        bm25_scores = self.bm25.get_scores(tokenized_query)
        top_indices = np.argsort(bm25_scores)[-self.k * 2:][::-1]
        bm25_results = [self.documents[i] for i in top_indices if i < len(self.documents)]

        # Score fusion
        doc_scores = {}

        # Vector scores (normalized)
        for i, doc in enumerate(vector_results):
            score = 1.0 - (i / len(vector_results))
            doc_id = doc.metadata.get('policy_id', str(id(doc)))
            doc_scores[doc_id] = alpha * score

        # BM25 scores (normalized)
        for i, doc in enumerate(bm25_results):
            score = 1.0 - (i / len(bm25_results))
            doc_id = doc.metadata.get('policy_id', str(id(doc)))
            if doc_id in doc_scores:
                doc_scores[doc_id] += (1 - alpha) * score
            else:
                doc_scores[doc_id] = (1 - alpha) * score

        # Sort by combined score
        sorted_docs = sorted(doc_scores.items(), key=lambda x: x[1], reverse=True)

        # Return top k documents
        result_docs = []
        for doc_id, _ in sorted_docs[:self.k]:
            for doc in vector_results + bm25_results:
                if doc.metadata.get('policy_id', str(id(doc))) == doc_id:
                    result_docs.append(doc)
                    break

        return result_docs

class LLMReranker:
    def __init__(self, llm):
        self.llm = llm
        self.prompt = ChatPromptTemplate.from_template(
            """질문과 정책의 관련성을 0-10점으로 평가해주세요.

            질문: {query}

            정책 내용:
            {document}

            평가 기준:
            - 질문의 핵심 요구사항과 정책의 일치도
            - 자격 조건(나이, 지역, 혼인여부 등)의 부합도
            - 지원 내용의 적절성

            점수만 숫자로 출력하세요.
            """
        )

    def rerank(self, query: str, documents: List[Document], top_k: int = 5) -> List[Document]:
        scored_docs = []

        for doc in documents:
            chain = self.prompt | self.llm | StrOutputParser()
            try:
                score_str = chain.invoke({"query": query, "document": doc.page_content})
                score = float(score_str.strip())
            except:
                score = 0.0

            scored_docs.append((doc, score))

        # Sort by score
        scored_docs.sort(key=lambda x: x[1], reverse=True)

        return [doc for doc, _ in scored_docs[:top_k]]

class QueryRouter:
    def __init__(self, llm):
        self.llm = llm
        self.prompt = ChatPromptTemplate.from_template(
            """질문을 분석하여 검색 전략을 결정해주세요.

        질문: {query}

        다음 중 가장 적합한 전략을 선택하세요:

        1. explanation - 특정 정책의 내용, 절차, 자격요건 등을 자세히 설명해 달라는 질문
          예시: "청년도약계좌가 뭐야?", "K-디지털 트레이닝 신청 방법 알려줘"

        2. recommend - 개인 상황이나 조건에 맞는 정책을 추천해 달라는 질문 (상황 제시 포함)
          예시: "나 백수야", "취업 준비생인데 받을 수 있는 지원금 있어?", "창업하고 싶은데 도움 되는 정책 추천해줘"

        3. general - 청년 정책 전반에 대한 일반적인 정보나 현황을 묻는 질문
          예시: "청년 정책 종류가 어떤 게 있어?", "올해 새로 생긴 청년 정책 있어?"

        **분류 기준:**
        - 구체적인 정책명이 언급되면 → 1번
        - 개인 상황 언급이나 "추천", "도움" 키워드가 있으면 → 2번
        - "종류", "현황", "전반적" 등의 키워드가 있으면 → 3번
        - 단순한 상태 표현("나 백수야", "취준생이야")도 → 2번으로 분류

        전략 번호만 출력하세요 (1, 2, 또는 3).
        """
        )

    def route(self, query: str) -> str:
        chain = self.prompt | self.llm | StrOutputParser()
        response = chain.invoke({"query": query})

        if "1" in response:
            return "explanation"
        elif "2" in response:
            return "recommend"
        else:
            return "general"

# ==================== 유틸리티 함수 ====================

def extract_profile(text):
    profile = {}

    age_match = re.search(r'(\d{1,3})\s?(살|세|대)', text)

    region_match = re.search(r'(서울|부산|대구|인천|광주|대전|울산|세종|경기|강원|충남|충북|전북|전남|경북|경남|제주)', text)
    if region_match:
        profile['region'] = region_match.group(1)

    if age_match: profile['age'] = int(age_match.group(1))
    if region_match: profile['region'] = region_match.group(1)

    married_keywords = r'(결혼|기혼|결혼한|부부|배우자|남편|아내|기혼자)'
    single_keywords = r'(미혼|결혼\s?(안|하지)\s?한|싱글|독신|미혼자)'

    if re.search(married_keywords, text):
        profile['is_married'] = 1  # 기혼
    elif re.search(single_keywords, text):
        profile['is_married'] = 0  # 미혼

    return profile

def extract_policy_keywords(text):
    """사용자 질문에서 정책 관련 키워드를 추출하는 함수"""
    keywords = []

    # 정책 카테고리별 키워드 매핑 (DB의 keyword 컬럼과 매칭)
    keyword_mapping = {
        '공공임대주택': ['주거', '주택', '전세', '월세', '임대', '보증금', '집', '거주', '임대료', '공공임대', '임대주택'],
        '주거지원': ['주거', '주택', '전세', '월세', '임대', '보증금', '집', '거주', '주거지원', '임대료', '주거비'],
        '교육지원': ['교육', '학습', '수강', '강의', '교육비', '학비', '교육지원', '연수', '훈련', '자격증', '교육과정'],
        '보조금': ['보조금', '지원금', '현금', '돈', '급여', '수당', '지원비', '장려금', '혜택', '지원'],
        '바우처': ['바우처', '쿠폰', '이용권', '상품권', '할인', '무료', '지원쿠폰'],
        '대출': ['대출', '융자', '빌려', '차용', '자금', '대여', '신용', '금융지원', '대부'],
        '금리혜택': ['금리', '이자', '할인', '우대', '금리혜택', '금리지원', '저금리'],
        '신용회복': ['신용', '신용회복', '신용복구', '신용관리', '신용개선', '채무', '연체'],
        '벤처': ['벤처', '창업', '사업', '창업자금', '사업자금', '스타트업', '벤처기업'],
        '중소기업': ['중소기업', '소상공인', '기업', '회사', '사업체', '중소'],
        '해외진출': ['해외', '수출', '글로벌', '해외진출', '국제', '외국', '수출지원'],
        '인턴': ['인턴', '인턴십', '체험', '실습', '견습', '현장체험', '직무체험'],
        '장기미취업청년': ['취업', '일자리', '채용', '구직', '입사', '면접', '취업준비', '직장', '구직활동', '미취업', '무직'],
        '육아': ['육아', '아이', '자녀', '양육', '보육', '아기', '어린이', '유아'],
        '출산': ['출산', '임신', '신생아', '산모', '분만', '태아', '임산부'],
        '청년가장': ['가장', '부양', '가족부양', '생계', '가계', '책임'],
        '맞춤형상담서비스': ['상담', '컨설팅', '조언', '도움', '안내', '멘토링', '서비스']
    }

    # 텍스트에서 키워드 찾기
    for db_keyword, user_keywords in keyword_mapping.items():
        for user_keyword in user_keywords:
            if user_keyword in text:
                keywords.append(db_keyword)
                break  # 해당 카테고리에서 하나라도 찾으면 중복 방지를 위해 break

    return list(set(keywords))  # 중복 제거

def get_system_prompt_by_strategy(strategy: str) -> ChatPromptTemplate:
    """검색 전략에 따른 시스템 프롬프트 선택"""
    if strategy == "explanation":
        template = """
          너는 대한민국 청년 정책을 상세히 설명하는 전문가야.
          사용자가 특정 정책에 대한 설명을 원하므로, 해당 정책을 자세히 안내해줘.

          **답변 가이드라인:**
          1. 정책의 목적과 배경을 명확히 설명
          2. 자격요건, 지원내용, 신청방법을 구체적으로 안내
          3. 신청 기간과 절차를 단계별로 제시
          4. 주의사항과 팁을 함께 제공
          5. 관련 문의처 정보 포함
          6. 유사한 다른 정책이 있다면 간단히 언급

          컨텍스트: {context}
          질문: {input}
          """
    elif strategy == "recommend":
        template = """
          너는 대한민국 청년 정책을 맞춤 추천하는 친근한 상담사야.
          사용자의 상황과 조건을 파악하여 최적의 정책을 찾아 추천해줘.

          **답변 가이드라인:**
          1. 사용자 상황을 정확히 이해하고 공감 표현
          2. 상황에 가장 적합한 정책을 우선순위대로 추천
          3. 각 정책의 핵심 혜택과 특징을 명확히 설명
          4. 복수 정책 동시 신청 가능 여부 안내
          5. 신청 시 주의사항과 성공 팁 제공
          6. 추가 상담이나 도움받을 곳 안내

          컨텍스트: {context}
          질문: {input}
          """

    elif strategy == "general":
        template = """
        너는 대한민국 청년 정책 전반을 폭넓게 안내하는 종합 가이드야.
        사용자가 청년 정책의 전반적인 정보를 원하므로, 체계적으로 정리해서 제공해줘.

        **답변 가이드라인:**
        1. 청년 정책을 분야별/유형별로 체계적으로 분류
        2. 각 분야의 주요 정책들을 간략히 소개
        3. 최신 동향이나 새로운 정책 변화 사항 포함
        4. 정책 활용 전략과 전반적인 팁 제공
        5. 더 자세한 정보를 얻을 수 있는 방법 안내
        6. 사용자가 관심 가질 만한 추가 질문 제안

        컨텍스트: {context}
        질문: {input}
        """
    else:
        template = """
        너는 대한민국 청년 정책 종합 안내사야.
        사용자의 질문 유형을 파악하여 가장 적절한 정보를 제공해줘.

        **답변 가이드라인:**
        1. 질문의 의도를 먼저 파악하고 확인
        2. 정확하고 최신의 정책 정보 제공
        3. 이해하기 쉽게 구조화된 설명
        4. 추가 도움이 필요한 부분 확인
        5. 더 구체적인 질문을 유도하여 정확한 도움 제공

        컨텍스트: {context}
        질문: {input}
        """

    return ChatPromptTemplate.from_template(template)

def get_filtered_policy(profile, policy_keywords=None):
    try:
        conn = mysql.connector.connect(
            host=os.getenv('DB_HOST'),
            user=os.getenv('DB_USER'),
            password=os.getenv('DB_PASSWORD'),
            database=os.getenv('DB_NAME', 'youth_policy'),
            connect_timeout=10
        )
        cursor = conn.cursor()
        query = """
            SELECT p.id, p.name, p.keyword, p.min_age, p.max_age, p.apply_start_date,
                   p.apply_end_date, p.is_married
            FROM policy p
            JOIN policy_zip_code z ON p.id = z.policy_id
            WHERE 1=1
        """
        params = []

        # 나이 조건
        if 'age' in profile:
            query += " AND (p.min_age IS NULL OR p.min_age <= %s)"
            query += " AND (p.max_age IS NULL OR p.max_age >= %s)"
            params += [profile['age'], profile['age']]

        # 혼인 여부
        if 'is_married' in profile:
            query += " AND (p.is_married IS NULL OR p.is_married = %s)"
            params.append(profile['is_married'])

        # 키워드 필터링 추가
        if policy_keywords:
            keyword_conditions = []
            for keyword in policy_keywords:
                keyword_conditions.append("p.keyword LIKE %s")
                params.append(f"%{keyword}%")

            if keyword_conditions:
                query += " AND (" + " OR ".join(keyword_conditions) + ")"

        # 지역 필터
        if 'region' in profile:
            region = profile['region']
            if region == '서울':
                query += " AND z.zip_code BETWEEN 10000 AND 08866"
            elif region == '부산':
                query += " AND z.zip_code BETWEEN 46000 AND 49527"
            elif region == '대구':
                query += " AND z.zip_code BETWEEN 41000 AND 43024"
            elif region == '인천':
                query += " AND z.zip_code BETWEEN 21000 AND 23136"
            elif region == '광주':
                query += " AND z.zip_code BETWEEN 61000 AND 62466"
            elif region == '대전':
                query += " AND z.zip_code BETWEEN 34000 AND 35428"
            elif region == '울산':
                query += " AND z.zip_code BETWEEN 44000 AND 45015"
            elif region == '세종':
                query += " AND z.zip_code BETWEEN 30000 AND 30154"
            elif region == '경기':
                query += " AND z.zip_code BETWEEN 10000 AND 18635"
            elif region == '강원':
                query += " AND z.zip_code BETWEEN 24000 AND 26509"
            elif region == '충북':
                query += " AND z.zip_code BETWEEN 27000 AND 29167"
            elif region == '충남':
                query += " AND z.zip_code BETWEEN 31000 AND 33677"
            elif region == '전북':
                query += " AND z.zip_code BETWEEN 54000 AND 56469"
            elif region == '전남':
                query += " AND z.zip_code BETWEEN 57000 AND 59792"
            elif region == '경북':
                query += " AND z.zip_code BETWEEN 36000 AND 40240"
            elif region == '경남':
                query += " AND z.zip_code BETWEEN 50000 AND 53337"
            elif region == '제주':
                query += " AND z.zip_code BETWEEN 63000 AND 63644"

        query += " GROUP BY p.id"

        cursor.execute(query, params)
        results = cursor.fetchall()

        conn.close()

        # LangChain 문서 형태로 변환
        documents = []
        for row in results:
            doc_text = f"정책명: {row[1]}\n키워드: {row[2]}\n지원연령: {row[3]}~{row[4]}\n신청기간: {row[5]} ~ {row[6]}"
            if row[7] == 1:
                doc_text += "\n혼인 여부: 기혼 대상"
            elif row[7] == 0:
                doc_text += "\n혼인 여부: 미혼 대상"
            documents.append(Document(page_content=doc_text, metadata={"policy_id": row[0]}))

        return documents
    
    except Exception as e:
        print(f"MySQL 연결 실패: {e}. 전체 문서를 사용합니다.")
        # MySQL 연결 실패 시 빈 리스트 반환하여 전체 문서 사용
        return []

def safe_int(value, default=0):
    """문자열 -> 정수 안전 변환 함수"""
    try:
        return int(value)
    except (ValueError, TypeError):
        return default

def load_policy_documents(json_path: str) -> List[Document]:
    """정책 JSON 파일을 읽고 LangChain Document 리스트로 반환"""
    
    # 파일이 있으면 파일에서 읽기
    if os.path.exists(json_path):
        with open(json_path, "r", encoding="utf-8") as f:
            raw_data = json.load(f)
    else:
        # 파일이 없으면 하드코딩된 데이터 사용
        print(f"Warning: {json_path} 파일이 없습니다. 내장 데이터를 사용합니다.")
        raw_data = {
            "youthPolicyList": [
                {
                    "plcyNo": "R2023020300001",
                    "plcyNm": "청년도약계좌",
                    "plcyKywdNm": "보조금,장기미취업청년",
                    "plcyExplnCn": "청년의 중장기 자산형성을 지원하기 위한 적립식 종합자산관리계좌",
                    "plcySprtCn": "매월 70만원 한도 적립 시 정부기여금 및 이자소득 비과세 혜택",
                    "plcyAplyMthdCn": "은행 방문 또는 온라인 신청",
                    "bizPrdEtcCn": "연중 상시",
                    "aplyUrlAddr": "https://www.youthcenter.go.kr",
                    "sprtTrgtMinAge": "19",
                    "sprtTrgtMaxAge": "34",
                    "mrgSttsCd": ""
                },
                {
                    "plcyNo": "R2023020300002",
                    "plcyNm": "청년내일채움공제",
                    "plcyKywdNm": "장기미취업청년,보조금",
                    "plcyExplnCn": "청년의 장기근속과 목돈마련을 지원하는 사업",
                    "plcySprtCn": "2년 근속 시 300만원, 3년 근속 시 최대 600만원 지원",
                    "plcyAplyMthdCn": "참여기업 입사 후 신청",
                    "bizPrdEtcCn": "연중 상시",
                    "aplyUrlAddr": "https://www.work.go.kr",
                    "sprtTrgtMinAge": "15",
                    "sprtTrgtMaxAge": "34",
                    "mrgSttsCd": ""
                },
                {
                    "plcyNo": "R2023020300003",
                    "plcyNm": "K-디지털 트레이닝",
                    "plcyKywdNm": "교육지원,장기미취업청년",
                    "plcyExplnCn": "디지털 신기술 분야 실무형 인재양성을 위한 교육과정",
                    "plcySprtCn": "교육비 전액 지원 및 월 최대 116만원 훈련수당",
                    "plcyAplyMthdCn": "온라인 신청 후 교육기관 선발",
                    "bizPrdEtcCn": "연중 모집",
                    "aplyUrlAddr": "https://www.hrd.go.kr",
                    "sprtTrgtMinAge": "18",
                    "sprtTrgtMaxAge": "34",
                    "mrgSttsCd": ""
                },
                {
                    "plcyNo": "R2023020300004",
                    "plcyNm": "청년전용 버팀목 전세자금대출",
                    "plcyKywdNm": "주거지원,대출",
                    "plcyExplnCn": "청년층의 주거안정을 위한 전세자금 지원",
                    "plcySprtCn": "연 1.2~2.7% 금리로 최대 2.5억원 대출",
                    "plcyAplyMthdCn": "주택도시기금 취급은행 방문 신청",
                    "bizPrdEtcCn": "연중 상시",
                    "aplyUrlAddr": "https://www.hf.go.kr",
                    "sprtTrgtMinAge": "19",
                    "sprtTrgtMaxAge": "34",
                    "mrgSttsCd": ""
                },
                {
                    "plcyNo": "R2023020300005",
                    "plcyNm": "청년 창업지원사업",
                    "plcyKywdNm": "벤처,창업지원",
                    "plcyExplnCn": "예비창업자 및 초기창업자의 성공적인 창업을 지원",
                    "plcySprtCn": "최대 1억원 사업화 자금 및 멘토링 지원",
                    "plcyAplyMthdCn": "중소벤처기업부 홈페이지 온라인 신청",
                    "bizPrdEtcCn": "연 2회 모집",
                    "aplyUrlAddr": "https://www.mss.go.kr",
                    "sprtTrgtMinAge": "18",
                    "sprtTrgtMaxAge": "39",
                    "mrgSttsCd": ""
                }
            ]
        }
    
    policies = raw_data["youthPolicyList"]

    docs = []
    for p in policies:
        content = f"""
        정책명: {p['plcyNm']}
        키워드: {p.get('plcyKywdNm', '')}
        설명: {p.get('plcyExplnCn', '')}
        지원내용: {p.get('plcySprtCn', '')}
        신청 방법: {p.get('plcyAplyMthdCn', '')}
        신청 기간: {p.get('bizPrdEtcCn', '') or p.get('bizPrdBgngYmd', '') + ' ~ ' + p.get('bizPrdEndYmd', '')}
        링크: {p.get('aplyUrlAddr', '')}
        """

        metadata = {
            "policy_id": p.get("plcyNo"),
            "min_age": safe_int(p.get("sprtTrgtMinAge", 0)),
            "max_age": safe_int(p.get("sprtTrgtMaxAge", 99)),
            "is_married": p.get("mrgSttsCd", ""),
        }

        docs.append(Document(page_content=content.strip(), metadata=metadata))

    return docs

def init_pinecone_index(index_name: str, dimension: int):
    """Pinecone 인덱스를 초기화하거나 생성"""
    pc = pinecone.Pinecone(api_key=os.environ["PINECONE_API_KEY"])

    if index_name not in pc.list_indexes().names():
        pc.create_index(
            name=index_name,
            dimension=dimension,
            metric="cosine",
            spec=ServerlessSpec(cloud='aws', region='us-east-1')
        )

def upload_documents_to_pinecone(index_name: str, docs: List[Document], batch_size: int = 100):
    """문서를 Pinecone에 업로드"""
    embeddings = UpstageEmbeddings(model="solar-embedding-1-large")

    # 문서 분할
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    split_docs = splitter.split_documents(docs)

    # 벡터 저장소 초기화
    vectorstore = PineconeVectorStore.from_existing_index(
      index_name=index_name,
      embedding=embeddings
  )

    return vectorstore

def get_candidate_documents(user_query: str, strategy: str, profile: dict, keywords: List[str], docs: List[Document], vectorstore) -> List[Document]:
    """
    전략과 프로필에 따라 적절한 후보 문서 집합을 반환
    """
    # 프로필 있음 → MySQL 필터
    if profile or keywords:
        return get_filtered_policy(profile, keywords)

    # 그 외 전략은 전체 문서 사용
    return docs

def process_user_query(user_query: str) -> ChatResponse:
    """사용자 쿼리 처리 메인 함수"""
    global vectorstore, docs, llm, multi_query, query_router, reranker
    
    strategy = query_router.route(user_query)
    profile = extract_profile(user_query)
    keywords = extract_policy_keywords(user_query)

    # 후보 문서 결정 (MySQL or 전체 문서)
    filtered_docs = get_candidate_documents(user_query, strategy, profile, keywords, docs, vectorstore)

    if not filtered_docs:
        filtered_docs = docs

    # 질의 확장
    queries = multi_query.generate_queries(user_query) if strategy in ["general"] else [user_query]

    # Hybrid 검색
    combined_docs = []
    for q in queries:
        retriever = HybridRetriever(vectorstore, filtered_docs, k=10)
        combined_docs.extend(retriever.retrieve(q))

    # 중복 제거
    unique_docs = {doc.metadata.get("policy_id", id(doc)): doc for doc in combined_docs}.values()

    # Re-rank
    reranked = reranker.rerank(user_query, list(unique_docs))

    # 답변 생성
    prompt = get_system_prompt_by_strategy(strategy)
    chain = prompt | llm | StrOutputParser()

    context = f"[검색 전략: {strategy}]\n\n"
    for i, doc in enumerate(reranked, 1):
        context += f"[정책 {i}]\n{doc.page_content}\n\n"

    response = chain.invoke({"context": context, "input": user_query})

    return ChatResponse(
        reply=response,
        strategy=strategy,
        profile=profile,
        keywords=keywords
    )

# ==================== 앱 시작 시 초기화 ====================

@app.on_event("startup")
async def startup_event():
    """앱 시작 시 모델과 데이터 초기화"""
    global vectorstore, docs, llm, multi_query, query_router, reranker
    
    # 환경 변수 설정
    if not os.getenv("UPSTAGE_API_KEY"):
        raise HTTPException(status_code=500, detail="UPSTAGE_API_KEY 환경변수가 설정되지 않았습니다.")
    if not os.getenv("PINECONE_API_KEY"):
        raise HTTPException(status_code=500, detail="PINECONE_API_KEY 환경변수가 설정되지 않았습니다.")
    
    # MySQL 환경변수 확인 (선택사항 - 설정되지 않으면 기본값 사용)
    print(f"DB 설정 확인:")
    print(f"- DB_HOST: {os.getenv('DB_HOST', 'default_host')}")
    print(f"- DB_USER: {os.getenv('DB_USER', 'default_user')}")
    print(f"- DB_NAME: {os.getenv('DB_NAME', 'default_db')}")
    print(f"- DB_PASSWORD: {'설정됨' if os.getenv('DB_PASSWORD') else '기본값 사용'}")
    
    # 벡터스토어 및 문서 초기화
    json_path = "merged_youth_policies.json"
    pinecone_index = "youth-policies"
    embedding_dim = 4096  # solar-embedding-1-large
    
    docs = load_policy_documents(json_path)
    init_pinecone_index(pinecone_index, dimension=embedding_dim)
    vectorstore = upload_documents_to_pinecone(pinecone_index, docs)
    
    # LLM 및 컴포넌트 초기화
    llm = ChatUpstage()
    multi_query = MultiQueryGenerator(llm)
    query_router = QueryRouter(llm)
    reranker = LLMReranker(llm)

# ==================== API 엔드포인트 ====================

@app.post("/chat", response_model=ChatResponse)
async def chat_endpoint(req: ChatRequest):
    """청년정책 챗봇 메인 엔드포인트"""
    try:
        response = process_user_query(req.message)
        return response
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"처리 중 오류가 발생했습니다: {str(e)}")

@app.get("/health")
async def health_check():
    """헬스 체크 엔드포인트"""
    return {"status": "healthy"}

@app.get("/debug")
async def debug_info():
    """디버깅 정보 확인"""
    global vectorstore, docs, llm, multi_query, query_router, reranker
    
    return {
        "upstage_api_key_set": bool(os.getenv("UPSTAGE_API_KEY")),
        "pinecone_api_key_set": bool(os.getenv("PINECONE_API_KEY")),
        "db_config": {
            "host": os.getenv('DB_HOST', 'default_host'),
            "user": os.getenv('DB_USER', 'default_user'),
            "database": os.getenv('DB_NAME', 'default_db'),
            "password_set": bool(os.getenv('DB_PASSWORD'))
        },
        "vectorstore_initialized": vectorstore is not None,
        "docs_count": len(docs) if docs else 0,
        "llm_initialized": llm is not None,
        "components_initialized": all([multi_query, query_router, reranker])
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)