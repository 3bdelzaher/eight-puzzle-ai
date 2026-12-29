# Intelligent 8-Puzzle Solver — AI Project (CSC 2105)

المشروع بيغطي المتطلبات التلاتة: **Searching + Learning + Optimization** مع واجهة تفاعلية.

## التشغيل
```
pip install -r requirements.txt
python gui.py            # الواجهة التفاعلية (بتفتح المتصفح على http://localhost:8000)
python main.py           # يعيد كل حاجة من الأول في الـ terminal (حوالي 4 دقايق)
python main.py --compare # المقارنة النهائية بس (بتستخدم الموديل المحفوظ، حوالي دقيقة)
```
الموديل المدرَّب (`models/`) والنتايج (`results/`) موجودين جاهزين، فـ `python gui.py` بيشتغل على طول.
> لازم تكون جوه فولدر المشروع: `cd /d D:\Project_Ai\eight_puzzle_ai` ثم الأمر.

## جدول المتطلبات ← الملف
| المتطلب | فين |
|---|---|
| BFS | `search_algorithms.py` → `bfs` |
| UCS | `search_algorithms.py` → `ucs` |
| A* مع Manhattan و Misplaced Tiles | `search_algorithms.py` → `astar` + `heuristics.py` |
| Greedy و Weighted A* | `search_algorithms.py` → `greedy` / `best_first` |
| فحص هل الـ puzzle قابل للحل | `puzzle.py` → `is_solvable` |
| Regression model لعدد الحركات المتبقية | `machine_learning.py` (Linear / Random Forest / MLP) |
| قياس الخطأ على states مش مستخدمة في التدريب | `machine_learning.py` → `build_dataset`, `error_report` |
| Genetic Algorithm و Hill Climbing لضبط أوزان Weighted A* | `optimization.py` |
| مقارنة Classical vs Learned vs Optimized | `comparison.py` + زرار "Compare all" في `gui.py` |
| طول الحل، nodes، الوقت، جودة الحل | `comparison.py` و `gui.py` |
| واجهة تفاعلية (إدخال / توليد puzzle + عرض الحركات) | `gui.py` + `static/index.html` |

## الملفات (ملف لكل مفهوم)
| الملف | الدور |
|---|---|
| `settings.py` | كل الأرقام اللي ممكن تتغير (حجم التدريب، إعدادات GA/HC، عدد puzzles الاختبار) |
| `puzzle.py` | الـ goal، الحركات، `is_solvable`، توليد puzzle عشوائي |
| `heuristics.py` | Misplaced، Manhattan، Linear Conflict |
| `search_algorithms.py` | BFS، UCS، A*، Greedy، Weighted A* |
| `machine_learning.py` | جدول المسافات الحقيقية، الـ Features، تدريب 3 موديلات، الـ MLP كـ heuristic |
| `optimization.py` | Genetic Algorithm + Hill Climbing |
| `comparison.py` | مقارنة كل الطرق + الـ charts |
| `main.py` | بيشغّل الـ pipeline كله بالترتيب |
| `gui.py` + `static/index.html` | الواجهة التفاعلية |

## الأجزاء بالتفصيل
**1) Search:** BFS, UCS, A* (Misplaced / Manhattan), Greedy, Weighted A*. قبل أي بحث بنتأكد إن الـ puzzle قابل للحل (عدد الـ inversions زوجي). الـ state space الكلي = 181,440 حالة.

**2) Learning:** عملنا BFS عكسي من الـ goal فطلعنا **المسافة المثلى الحقيقية** لكل حالة (ده الـ label). Features = one-hot لمكان كل رقم (81) + Manhattan + Misplaced + Linear Conflict. دربنا على 100,000 حالة وقيّمنا على 30,000 حالة **مش شافها الموديل**:

| Model | MAE (moves) | R² |
|---|---|---|
| Linear Regression | 1.87 | 0.52 |
| Random Forest | 1.55 | 0.67 |
| **MLP (128-64)** | **1.03** | **0.85** |

الـ MLP اتحط جوه A* كـ heuristic (Learned A*).

**3) Optimization:** Genetic Algorithm (tournament selection + blend crossover + gaussian mutation + elitism) وHill Climbing (random restarts) بيضبطوا 5 أوزان `[w, a, b, c, d]`.
الـ fitness = `nodes/nodes_A* + 10·(length/optimal − 1)` يعني بيوازن بين **وقت البحث** و**جودة الحل**.
الأوزان اتضبطت على 30 puzzle والتقييم على puzzles تانية.

## النتائج (56 puzzle غير مستخدمة في التدريب/الضبط، عمق 10 → 30)
| Algorithm | متوسط الطول | Nodes expanded | الوقت (ms) | Optimal % |
|---|---|---|---|---|
| BFS | 21.14 | 91,157 | 132 | 100% |
| UCS | 21.14 | 91,157 | 357 | 100% |
| A* Misplaced | 21.14 | 33,741 | 153 | 100% |
| A* Manhattan | 21.14 | 4,185 | 17.8 | 100% |
| Greedy (Manhattan) | 40.82 | 279 | 1.0 | 14% |
| Learned A* (MLP) | 21.18 | 156 | 8.4 | 98% |
| Optimized Weighted A* (GA) | 21.18 | **77** | 5.4 | 98% |

**الخلاصة:** الـ Learned/Optimized A* بيفتح nodes أقل بـ ~50 ضعف من A* Manhattan (و~1000 ضعف من BFS) بتكلفة صغيرة جدًا في الجودة (puzzle واحدة من 56 اتحلت بحركتين زيادة). الـ Greedy أسرع في الوقت بس حلوله أطول بحوالي الضعف، وده بيوضح ليه الـ g(n) مهم.
> الأوقات بتختلف حسب الجهاز، بس الترتيب بين الطرق ثابت. عدد الـ nodes ثابت.

## Challenges & Solutions
- **الـ heuristic المتعلَّم مش admissible** ← A* ممكن يطلع حل مش optimal. الحل: قسنا الجودة فعليًا مقابل المسافة المثلى، وحطينا جودة الحل جوه الـ fitness بتاع الـ GA.
- **سرعة الـ inference:** `sklearn.predict` لكل node بطيء. الحل: صدّرنا أوزان الـ MLP وعملنا forward pass بـ numpy.
- **تسرّب البيانات (data leakage):** الـ test states منفصلة عن الـ train، وpuzzles الـ benchmark مستبعد منها puzzles الضبط.
- **حالات غير قابلة للحل:** فحص parity قبل الحل ورسالة في الواجهة.
- **UCS = BFS** لأن كل حركة تكلفتها 1 (نفس عدد الـ nodes، UCS أبطأ بسبب الـ priority queue). ده متوقع.

## أسئلة متوقعة في المناقشة
1. **ليه A* مع Manhattan optimal؟** لأنه admissible و consistent (مش بيبالغ في تقدير المسافة).
2. **ليه الـ Learned A* ممكن مش optimal؟** الـ regression بيغلط وممكن يبالغ في التقدير (≈35% من الحالات)، فالـ admissibility مش مضمونة.
3. **إزاي عرفتوا الـ label؟** BFS عكسي من الـ goal على كل الـ 181,440 حالة.
4. **إيه الفرق بين BFS و UCS؟** لو التكلفة ثابتة = نفس النتيجة؛ UCS بيفرق لما التكاليف مختلفة.
5. **إيه المقصود بـ Weighted A*؟** `f = g + w·h` مع `w>1` بيفضّل الـ h فبيسرّع على حساب احتمال عدم optimality.
6. **ليه Greedy مش optimal؟** لأنه بيتجاهل g (`g_weight = 0`) ويبص على الـ heuristic بس.
7. **ليه GA و Hill Climbing؟** GA بيستكشف مساحة كبيرة وبيهرب من الـ local optima؛ HC أبسط بس بيعلق (شفنا ده في restart 1 و 2).
8. **إزاي عرفتوا إن الـ puzzle solvable؟** عدد الـ inversions لازم يكون زوجي (الـ grid عرضه فردي).

## تقسيم الشغل (7–10 أفراد)
1. `puzzle.py` + `heuristics.py`  2. BFS / UCS  3. A* / Greedy / Weighted A*  4. Features + Dataset  5. تدريب وتقييم الموديلات
6. Genetic Algorithm  7. Hill Climbing + الـ fitness  8. `gui.py`  9. `comparison.py` + Charts  10. العرض + التقرير
> كل فرد لازم يفهم الـ pipeline كله لأن الـ 5 درجات الفردية بتعتمد على فهمه.
