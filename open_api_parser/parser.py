import json

# JSON 로드
with open('05.json', 'r', encoding='utf-8') as f:
    data = json.load(f)

def parse_policy(record):
    id = record.get("plcyNo")
    name = record.get("plcyNm", "").replace("'", "''")  # SQL escape
    keyword = record.get("plcyKywdNm", "").replace("'", "''") if record.get("plcyKywdNm") else None

    # 나이 제한
    if record.get("sprtTrgtAgeLmtYn") == "N":
        min_age = record.get("sprtTrgtMinAge")
        max_age = record.get("sprtTrgtMaxAge")
    else:
        min_age = max_age = None

    # 날짜 파싱
    apply_ymd = record.get("aplyYmd", "").strip().replace(" ", "")
    if "~" in apply_ymd:
        parts = apply_ymd.split("~")
        if len(parts) == 2:
            start, end = parts
            apply_start_date = f"'{start}'"
            apply_end_date = f"'{end}'"
        else:
            # 비정상 형식 (예: ~가 여러 개 있는 경우)
            apply_start_date = apply_end_date = "NULL"
    elif apply_ymd:
        apply_start_date = apply_end_date = f"'{apply_ymd}'"
    else:
        apply_start_date = apply_end_date = "NULL"

    # 결혼 여부
    is_married = "1" if record.get("mrgSttsCd") == "0055001" else (
                 "0" if record.get("mrgSttsCd") == "0055003" else "NULL")

    insert_policy = f"""INSERT INTO policy (id, name, keyword, min_age, max_age, apply_start_date, apply_end_date, is_married)
VALUES ('{id}', '{name}', {f"'{keyword}'" if keyword else 'NULL'}, 
        {min_age or 'NULL'}, {max_age or 'NULL'}, 
        {apply_start_date}, {apply_end_date}, {is_married});"""

    return insert_policy

def parse_zip_codes(plcyNo, zipCd_raw):
    zip_codes = [z.strip() for z in zipCd_raw.split(',') if z.strip()]
    insert_zip_codes = [
        f"INSERT INTO policy_zip_code (policy_id, zip_code) VALUES ('{plcyNo}', '{zip_code}');"
        for zip_code in zip_codes
    ]
    return insert_zip_codes

# SQL 파일에 쿼리 저장 (append 모드)
with open('output.sql', 'a', encoding='utf-8') as f:
    for record in data['result']['youthPolicyList']:
        f.write(parse_policy(record) + "\n\n")
        for zip_insert in parse_zip_codes(record['plcyNo'], record.get('zipCd', '')):
            f.write(zip_insert + "\n")