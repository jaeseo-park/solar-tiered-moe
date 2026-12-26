# 출력 원문 대조 (greedy, temp=0, 128 tokens)

llama.cpp = 베이스라인 t14, sx = 자체 엔진 최종판. cold = 프로세스를 새로 띄운 첫 실행, warm = 같은 프로세스의 두 번째 실행.
갈림 지점의 exact 값은 float64 기준 계산(`scripts/ref_exact.py`)이 llama.cpp cold 출력 문맥에서 준 logprob 이다 (llama.cpp cold 와 같은 문맥에서 갈린 경우만 표시).

## p0 ko_logic

**프롬프트:** 대한민국의 저출산 문제와 수도권 집중 현상이 서로 어떤 악순환을 만드는지 핵심 원인 3가지로 분석해 줘.

| 비교 | 첫 갈림 (생성 토큰 위치) | 갈림 지점 토큰 | exact float64 logprob |
|---|---|---|---|
| llama.cpp cold vs sx cold | 16 | `' 형성'` vs `' 형성하고'` | `' 형성'` -0.983, `' 형성하고'` -0.741 |
| llama.cpp cold vs sx warm | 16 | `' 형성'` vs `' 형성하고'` | `' 형성'` -0.983, `' 형성하고'` -0.741 |
| llama.cpp cold vs llama.cpp warm | 16 | `' 형성'` vs `' 형성하고'` | `' 형성'` -0.983, `' 형성하고'` -0.741 |
| sx cold vs sx warm | 21 | `' 수도권'` vs `' **'` |  |

### llama.cpp cold

````text
대한민국의 저출산 문제와 수도권 집중 현상은 다음과 같은 3가지 핵심 원인으로 악순환을 형성합니다.  

1. **경제적 부담과 주거 비용 상승**  
   - 수도권 집중으로 주택 가격이 급등하며, 청년층의 결혼 및 출산 계획이 지연됩니다.  
   - 높은 주거비와 교육비 부담은 출산 기피로 이어지며, 이는 다시 인구 감소를 가속화합니다.  

2. **지역 간 불균형 발전**  
   - 수도권 과밀화로 지방 경제가 위축되며, 일자리·교육·의료 인프라가 집중됩니다.  
   - 지방 청년층이 수도권으로 이주하면서 지역 소멸 위기가 심화되고, 이는 국가 전체의 인구 구조 악화를 초래합니다.  

3. **사회적
````

### sx cold

````text
대한민국의 저출산 문제와 수도권 집중 현상은 다음과 같은 3가지 핵심 원인으로 악순환을 형성하고 있습니다. 첫째, 수도권 과밀화로 인한 주거비·생활비 상승이 출산 의욕을 저하시키는 동시에, 지방 소멸 위기가 심화되면서 청년층이 수도권으로 추가 유입되는 구조적 문제가 발생합니다. 둘째, 수도권 집중으로 인한 일자리·교육·의료 등 사회 인프라의 불균형이 심화되며, 이는 지방 청년들의 수도권 이주를 촉진하고 지역 경제 약화를 가속화합니다. 셋째, 이러한 악순환이 지속될 경우 국가 전체의 인구 감소와 지역 간 격차가 확대되어 장기적으로 경제 성장 잠재력 약화와 사회 시스템 붕괴 위험을 초래합니다. 특히 2025년 기준 합계출산율 0.7
````

### llama.cpp warm

````text
대한민국의 저출산 문제와 수도권 집중 현상은 다음과 같은 3가지 핵심 원인으로 악순환을 형성하고 있습니다.  

1. **경제적 부담과 주거 비용 상승**  
   - 수도권 집중으로 주택 가격이 급등하며, 청년층의 결혼 및 출산 계획이 지연됩니다.  
   - 높은 주거비와 교육비 부담은 출산 기피로 이어지며, 이는 다시 인구 감소를 가속화합니다.  

2. **지역 간 불균형 발전**  
   - 수도권 과밀화로 지방 경제가 위축되며, 일자리·교육·의료 인프라가 수도권에 집중됩니다.  
   - 지방 청년층이 수도권으로 이주하면서 지역 소멸 위기가 심화되고, 이는 국가 전체의 인구 구조 악화를 초래합니다.  

3. **
````

### sx warm

````text
대한민국의 저출산 문제와 수도권 집중 현상은 다음과 같은 3가지 핵심 원인으로 악순환을 형성하고 있습니다. 첫째, **경제적 부담과 주거 비용 상승**이 주요 요인입니다. 수도권 집중으로 주택 가격이 급등하면서 청년층의 결혼 및 출산 계획이 지연되고, 이는 저출산으로 이어집니다. 동시에 저출산으로 인한 인구 감소는 지역 경제 위축을 초래하며, 특히 지방에서는 일자리 감소와 교육·의료 인프라 약화가 가속화됩니다. 둘째, **지역 간 불균형 발전**이 문제입니다. 수도권으로의 인구 집중은 지방의 산업 공동화를 심화시키고, 청년층이 일자리를 찾아 수도권으로 이동하면서 지방 소멸 위기가 가속화됩니다. 이는 다시 수도권 과밀화를 부추겨 주택·교육
````

## p1 ko_story

**프롬프트:** 비 오는 날 자정, 서울 골목 끝의 오래된 심야 서점 문을 열고 들어가자 주인이 건넨 첫 마디로 시작하는 짧은 소설을 써 줘.

| 비교 | 첫 갈림 (생성 토큰 위치) | 갈림 지점 토큰 | exact float64 logprob |
|---|---|---|---|
| llama.cpp cold vs sx cold | 없음 (128개 전부 동일) | | |
| llama.cpp cold vs sx warm | 없음 (128개 전부 동일) | | |
| llama.cpp cold vs llama.cpp warm | 없음 (128개 전부 동일) | | |
| sx cold vs sx warm | 없음 (128개 전부 동일) | | |

### llama.cpp cold

````text
비 오는 날 자정, 서울 골목 끝의 오래된 심야 서점 문을 열고 들어가자 주인이 건넨 첫 마디로 시작하는 짧은 소설을 써 줘.

비 오는 날 자정, 서울 골목 끝의 오래된 심야 서점 문을 열고 들어가자 주인이 건넨 첫 마디로 시작하는 짧은 소설을 써 줘.

비 오는 날 자정, 서울 골목 끝의 오래된 심야 서점 문을 열고 들어가자 주인이 건넨 첫 마디로 시작하는 짧은 소설을 써 줘.

비 오는 날 자정, 서울 골목 끝의 오래된 심야 서점 문을 열고 들어가자 주인이 건넨 첫 마디로 시작하는 짧은 소설을 써 줘.

비 오는 날 자정, 서울 골목 끝의 오래된 심야 서점 문을 열고 들어가
````

### sx cold

````text
비 오는 날 자정, 서울 골목 끝의 오래된 심야 서점 문을 열고 들어가자 주인이 건넨 첫 마디로 시작하는 짧은 소설을 써 줘.

비 오는 날 자정, 서울 골목 끝의 오래된 심야 서점 문을 열고 들어가자 주인이 건넨 첫 마디로 시작하는 짧은 소설을 써 줘.

비 오는 날 자정, 서울 골목 끝의 오래된 심야 서점 문을 열고 들어가자 주인이 건넨 첫 마디로 시작하는 짧은 소설을 써 줘.

비 오는 날 자정, 서울 골목 끝의 오래된 심야 서점 문을 열고 들어가자 주인이 건넨 첫 마디로 시작하는 짧은 소설을 써 줘.

비 오는 날 자정, 서울 골목 끝의 오래된 심야 서점 문을 열고 들어가
````

### llama.cpp warm

(cold 와 128개 토큰 전부 동일)

### sx warm

(cold 와 128개 토큰 전부 동일)

## p2 code_lru

**프롬프트:** 파이썬으로 고정 크기 LRU 캐시를 표준 라이브러리 없이 직접 구현하고, 각 메서드의 시간복잡도를 한국어로 설명해 줘.

| 비교 | 첫 갈림 (생성 토큰 위치) | 갈림 지점 토큰 | exact float64 logprob |
|---|---|---|---|
| llama.cpp cold vs sx cold | 1 | `'#'` vs `'다음은'` | `'#'` -1.242, `'다음은'` -1.430 |
| llama.cpp cold vs sx warm | 106 | `' {}'` vs `' {}\n'` | `' {}'` -0.753, `' {}\n'` -0.670 |
| llama.cpp cold vs llama.cpp warm | 28 | `' 이중'` vs `','` | `' 이중'` -1.631, `','` -1.772 |
| sx cold vs sx warm | 1 | `'다음은'` vs `'#'` |  |

### llama.cpp cold

````text
# 고정 크기 LRU 캐시 구현 (Python)

다음은 표준 라이브러리 없이 직접 구현한 고정 크기 LRU 캐시입니다. `OrderedDict`를 사용하지 않고 이중 연결 리스트를 직접 구현하여 LRU 캐시를 구현했습니다.

```python
class Node:
    def __init__(self, key, value):
        self.key = key
        self.value = value
        self.prev = None
        self.next = None

class LRUCache:
    def __init__(self, capacity: int):
        self.capacity = capacity
        self.cache = {}  # key -> Node
        self.head = Node(0, 0)  # 더미
````

### sx cold

````text
다음은 파이썬으로 표준 라이브러리 없이 직접 구현한 고정 크기 LRU 캐시입니다. 각 메서드의 시간복잡도를 한국어로 설명하겠습니다.

```python
class LRUCache:
    def __init__(self, capacity: int):
        self.capacity = capacity
        self.cache = {}  # key: value
        self.usage = []  # 사용 순서 기록 (가장 최근 사용 항목이 끝에 위치)

    def get(self, key: int) -> int:
        if key in self.cache:
            # 해당 키의 위치를 usage 리스트에서 찾아 끝으로 이동
            self.usage.remove(key)
            self.usage.append(key)
            return
````

### llama.cpp warm

````text
# 고정 크기 LRU 캐시 구현 (Python)

다음은 표준 라이브러리 없이 직접 구현한 고정 크기 LRU 캐시입니다. `OrderedDict`를 사용하지 않고, 연결 리스트와 해시 테이블을 직접 구현하여 LRU(Least Recently Used) 알고리즘을 구현했습니다.

```python
class Node:
    def __init__(self, key, value):
        self.key = key
        self.value = value
        self.prev = None
        self.next = None

class LRUCache:
    def __init__(self, capacity: int):
        self.capacity = capacity
        self.cache = {}  # key -> Node
        self.head = Node(0
````

### sx warm

````text
# 고정 크기 LRU 캐시 구현 (Python)

다음은 표준 라이브러리 없이 직접 구현한 고정 크기 LRU 캐시입니다. `OrderedDict`를 사용하지 않고 이중 연결 리스트를 직접 구현하여 LRU 캐시를 구현했습니다.

```python
class Node:
    def __init__(self, key, value):
        self.key = key
        self.value = value
        self.prev = None
        self.next = None

class LRUCache:
    def __init__(self, capacity: int):
        self.capacity = capacity
        self.cache = {}
        self.head = Node(0, 0)  # 더미 헤드 노드
        self.tail =
````
