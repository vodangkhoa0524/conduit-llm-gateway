# Nhật ký Khoa - tuần 21/12/2026

Kế hoạch: [tasks.md](tasks.md). Chẩn đoán: [review-rag.md](review-rag.md). Runner của Hùng: [h3-integration-checklist.md](h3-integration-checklist.md).

## 26/12 - K1 (dữ liệu ba bộ)

**Chi phí API: 0 USD.** Không gọi LLM hay embedding. Tải thêm `train.json` của ConditionalQA (dữ liệu công khai).

| Việc | Kết quả | File | Hùng cần làm |
|---|---|---|---|
| K1 - ba kho cố định, dev/test | Xong, chạy offline, runner `eval_rag_product.load_dataset` và `check_knowledge_base` đọc được cả 6 tập | [prepare_k1.py](../../../experiments/rag/prepare_k1.py) | Đối chiếu số câu, SHA bên dưới; xem quyết định cỡ test |
| ConditionalQA giữ scenario, đáp án, điều kiện, câu not_answerable | `load_conditionalqa(path, full=True)`; mặc định cũ giữ nguyên để không đổi dữ liệu 76b | [prepare_data.py](../../../experiments/rag/prepare_data.py) | - |
| Câu hỏi dài hơn 500 ký tự | Nâng giới hạn retrieval-test 500 -> 2000 ở backend, form và openapi; test mới 3 ca | [RetrievalTestRequest.java](../../../backend-gateway/src/main/java/com/conduit/backendgateway/dto/agent/RetrievalTestRequest.java), [RetrievalTestRequestTest.java](../../../backend-gateway/src/test/java/com/conduit/backendgateway/dto/agent/RetrievalTestRequestTest.java) | Không cần ghi lỗi "câu dài" trong runner nữa |
| `eval_backend_e2e.py` (tuần 14/12) | Dừng, trùng việc với `eval_rag_product.py` (H3). Giữ trong lịch sử, không phát triển tiếp | - | - |

Test: `RetrievalTestRequestTest` 3/3, `RagRetrievalTestServiceTest` 7/7.

### Thiết kế dữ liệu

- **Mỗi bộ một kho cố định** = tài liệu của mọi câu dev và test (trừ bài nguồn của câu âm MLQA tự tạo). Dev và test dùng chung kho, nên mỗi cấu hình chỉ mục chỉ nạp một lần cho cả hai. Kho chỉ gồm tài liệu có câu hỏi, cùng một luật cho cả ba bộ.
- **Dev** = câu đã dùng (chỉ để chọn cấu hình). **Test** = câu chưa dùng, loại theo qid và câu chuẩn hóa (NFC, chữ thường, bỏ dấu câu) so với mọi qid trong `results/*/*.csv` đã commit (1.950 qid), task81, câu probe-answer-contract và câu dev. Với ConditionalQA so trên câu gốc, trước khi ghép tình huống.
- **Cỡ test 150 câu có đáp án + 50 câu không có đáp án mỗi bộ** (seed 42). Lý do: Hùng đề nghị tối đa 200 câu mỗi bộ cho H3; 50 câu âm đồng đều để Negative Rejection ba bộ có cùng cỡ mẫu. Đổi được bằng hằng số `N_TEST_ANS`, `N_TEST_UNANS`, `N_NEG`.
- Qasper giữ câu gốc; runner tự ghép tên bài (dòng `# ...` đầu tài liệu) khi `question_mode = "title+question"`. ConditionalQA: `question` = scenario + câu gốc, giữ `original_question`, `scenario`, `answers` và `conditions` cùng thứ tự.
- File nạp là `.txt` (backend chỉ nhận .pdf/.txt). Tên file: Qasper `<mã arXiv>.txt`, ConditionalQA `<đường dẫn gov.uk>.txt`, MLQA `<tên bài Wikipedia>.txt`. Ánh xạ tên file -> doc_id ở `files.json`, khai vào manifest mục `files`.

### Số liệu (đầu ra `experiments/rag/data/prepared-k1/<bộ>/`, gitignore, sinh lại bằng script)

| Bộ | Kho | Tài liệu dùng chung dev/test | Token kho (cl100k) | USD/lần lập chỉ mục | Dev | Test |
|---|---:|---:|---:|---:|---|---|
| Qasper | 375 bài | 97 | 1.820.766 | 0,036 | 400 có đáp án (76b) + 79 không (83) | 150 có đáp án + 50 không (unanswerable dev v0.3) |
| ConditionalQA | 219 trang | 0 | 358.902 | 0,007 | 271 có đáp án + 14 not_answerable (toàn bộ dev.json) | 150 + 50 (train.json) |
| MLQA tiếng Việt | 243 bài | 73 | 940.913 | 0,019 | 400 (76b) + 50 câu âm tự tạo | 150 + 50 câu âm tự tạo |

USD/lần lập chỉ mục là chi phí embedding nội dung gốc với text-embedding-3-small; K2b thêm tiền tố metadata sẽ tăng nhẹ. Ba bộ một lần lập chỉ mục khoảng 0,063 USD.

| Bộ | SHA-256 docs.jsonl | SHA-256 dev/questions.jsonl | SHA-256 test/questions.jsonl |
|---|---|---|---|
| Qasper | `f84c4eb654c30a55…` | `517b8273858ca6ba…` | `6bd28db30eadcf08…` |
| ConditionalQA | `3cbd06bc4c5de53d…` | `6f59609dbe9b7b34…` | `0d7ecf77c34e10f9…` |
| MLQA | `eab1db822bd45f06…` | `99ac5169a72b67db…` | `6ebbfe06cace0bb0…` |

SHA đầy đủ, nguồn, số câu bị loại theo lý do: `report.json` của từng bộ.

### Phát hiện quan trọng

- **ConditionalQA dev và train không chung tài liệu nào** (dev 59 trang, train 436 trang). Kho ConditionalQA vì vậy gồm hai nhóm tách biệt: câu test không bao giờ có bằng chứng ở tài liệu của dev và ngược lại. Câu dev vẫn tìm trên toàn kho (nhiều nhiễu hơn kho 59 trang của TASK-76b), nên Recall dev qua sản phẩm sẽ không bằng số offline trong review-rag.
- **8 câu dev ConditionalQA dài hơn 500 ký tự** (dài nhất 697). Review-rag ghi 7; khác 1 câu vì tôi gộp khoảng trắng trong tình huống. Test dài nhất 476. Đã nâng giới hạn lên 2000.
- `prepare_data.py` cũ không chỉ bỏ `scenario` mà còn bỏ `answers`, điều kiện và **loại hẳn câu not_answerable**. Bản mới giữ đủ.
- **Câu âm MLQA:** 321 câu chưa dùng có bài nguồn nằm ngoài kho, 207 câu qua sàng lọc (chuỗi đáp án chuẩn hóa không xuất hiện trong tài liệu nào của kho), lấy 100 (50 dev, 50 test). Sàng lọc chuỗi không bắt được căn cứ diễn đạt khác; **chưa kiểm tay**. Một số câu khá mơ hồ (vd. "Loại địa hình nào có nhiều trong đồi núi?") nên có thể có bài khác trả lời được theo nghĩa rộng.
- Kho Qasper lớn hơn tập offline của review-rag (375 so với 266 bài) vì thêm bài của câu test và câu không đáp án. Số offline cũ chỉ để đặt giả thuyết, cần đo lại trên kho này.

### Cần bàn cùng nhau

1. **Cỡ test 150 + 50 mỗi bộ**: đồng ý không? Tăng lên 200 + 50 thì Qasper vẫn còn 521 câu ứng viên, ConditionalQA 2.246, MLQA 1.576.
2. **Câu âm MLQA**: đề nghị Hùng hoặc tôi kiểm tay 50 câu test trước khi khóa (đọc câu, tìm bằng từ khóa trong kho). Dev để nguyên nhãn tự động.
3. Ba mục "Cần bàn" trong [log-khoa tuần 14/12](../2026-12-14/log-khoa.md) coi như đã đóng theo kế hoạch mới: dùng kho chung theo bộ thay pool 10 tài liệu; ngân sách theo bảng tasks.md mục 6; chạy thử 5 câu theo H3.

### Còn lại

- K2a, K2b: xong, xem các mục dưới. K3, K4, K5 chưa bắt đầu.
- Kiểm tay 50 câu âm MLQA của test.

## 26/12 - K2a (vector + BM25 qua RRF)

**Chi phí API: 2 lượt embedding, 25 token** (kiểm thử retrieval-test thật trên agent dev). Không gọi LLM.

| Việc | Kết quả | File | Hùng cần làm |
|---|---|---|---|
| BM25 Okapi tính trong PostgreSQL | Cột sinh tự động `lexical_tsv` (từ + vị trí) và `lexical_len` trên `kb_chunks`; điểm BM25 tính trong truy vấn, không dùng `ts_rank` | [V16__add_kb_chunks_bm25.sql](../../../backend-gateway/src/main/resources/db/migration/V16__add_kb_chunks_bm25.sql), [KnowledgeBaseRepository.java](../../../backend-gateway/src/main/java/com/conduit/backendgateway/repository/KnowledgeBaseRepository.java) | Flyway tự chạy V16 khi khởi động, không cần lập chỉ mục lại |
| Lựa chọn trong pipeline | `retrieve.params.bm25: true`, chỉ nhận khi `kb_type = vector` (graph/hybrid bị từ chối 400). `hybrid` cũ (vector + graph) giữ nguyên | [RagPipeline.java](../../../backend-gateway/src/main/java/com/conduit/backendgateway/service/RagPipeline.java), [AgentRagConfigService.java](../../../backend-gateway/src/main/java/com/conduit/backendgateway/service/AgentRagConfigService.java) | Dùng cấu hình R2 bên dưới |
| Gộp RRF giữ cosine thật | `RrfFusion.fuseKeepingDistance`: thứ tự theo RRF, `distance` của mỗi đoạn vẫn là cosine thật nên `filter_relevance` (0,67) so đúng ngưỡng cosine; khóa gộp = tệp + chỉ số đoạn + nội dung (tệp trùng tên không bị gộp) | [RrfFusion.java](../../../backend-gateway/src/main/java/com/conduit/backendgateway/rag/RrfFusion.java) | - |
| Giao diện | Công tắc "Add keyword search (BM25)" ở bước Retrieve | [pipeline-editor.tsx](../../../frontend/components/pipeline-editor.tsx) | - |
| Đối chiếu với offline | Script so điểm SQL với công thức Python trên đoạn K1 dev (structure-500), chạy trong transaction rồi rollback | [check_bm25_sql.py](../../../experiments/rag/check_bm25_sql.py) | Có thể chạy lại, không tốn phí |

### Giao diện cho runner (R2)

```json
{"kb_type": "vector",
 "chunking": {"method": "structure", "params": {"chunk_size": 500}},
 "pipeline": [
   {"step": "retrieve", "enabled": true, "params": {"context_chars": 5000, "bm25": true}},
   {"step": "filter_relevance", "enabled": true, "params": {"max_distance": 0.67, "gate_only": true}},
   {"step": "build_context", "enabled": true, "params": {}},
   {"step": "call_llm", "enabled": true, "params": {}}]}
```

- Mỗi nhánh lấy 50 ứng viên (`BM25_DEPTH`), RRF k = 60, hòa điểm giữ thứ tự xuất hiện (vector trước), giống `eval_retrieval_combo.py`. Sau gộp áp ngân sách 5000 ký tự, tối đa 20 đoạn (quy tắc 76b).
- Tách từ: chuẩn hóa NFC, chữ thường, chuỗi `[[:alnum:]_]+` (tương đương `\w+` của script). Từ trong câu hỏi tính một lần. k1 = 1,2; b = 0,75; IDF = ln(1 + (N - df + 0,5)/(df + 0,5)). N, df, độ dài trung bình tính trên kho của chính agent (tài liệu ready, không tính tệp đính kèm hội thoại). Bỏ đoạn điểm 0.
- API trả `distance` = cosine thật; điểm BM25 không trả ra. Truyền `top_k` khi gọi retrieval-test thì bỏ `context_chars` như trước.
- Chế độ đo truy hồi thuần (tasks.md mục 6): tắt `filter_relevance` hoặc đặt `gate_only` tùy R; nhớ ghi rõ khi báo cáo.

### Kiểm thử

- Toàn bộ test backend: **319 test, 0 lỗi** (`./mvnw -o test`). Mới: RrfFusionTest 3, RagPipelineTest 4 (gộp ở độ sâu 50 giữ cosine; lọc từng đoạn bỏ đoạn chỉ khớp từ khóa có cosine 0,8; `gate_only` từ chối khi cosine tốt nhất > 0,67; không bật bm25 thì không gọi nhánh BM25), AgentRagConfigServiceTest 3, KnowledgeRetrievalServiceTest 2. Frontend: eslint và `tsc --noEmit` sạch.
- **Khớp với công thức offline** (`check_bm25_sql.py`, 30 câu dev mỗi bộ, top-50):

| Bộ | Top-50 trùng hoàn toàn | Top-10 trùng hoàn toàn | Lệch điểm lớn nhất |
|---|---:|---:|---:|
| Qasper | 30/30 | 30/30 | 1,9e-4 |
| ConditionalQA | 30/30 | 30/30 | 7e-15 |
| MLQA | 28/30 | 30/30 | 0,04 |

  Lệch còn lại ở MLQA: ký tự ½ ² ³ là `\w` trong Python nhưng không là `[[:alnum:]]` trong PostgreSQL. Không ảnh hưởng top-10.
- **Chạy thật qua Hibernate** (agent dev "Agent Research", 11 đoạn tiếng Việt): câu "Phiếu nhận xét thực tập tải ở đâu?" cho vector 11, BM25 10 ứng viên; đoạn đúng (mục 2. PHIẾU NHẬN XÉT) đứng đầu, cosine 0,416. Câu tiếng Anh trên cùng kho cho BM25 0 ứng viên (đúng, không có từ chung). Cấu hình agent đã trả về như cũ sau khi thử.
- **Cách ly tenant trên SQL thật:** chạy đúng truy vấn của repository với agent A và từ khóa chỉ có trong kho agent B: A ra 0 đoạn, B ra 7. Unit test mock repository nên không phủ được điều này; chưa có test tích hợp DB tự động.

### Phát hiện quan trọng

- **Phiên bản đầu dùng `to_tsvector('simple', ...)` sai lệch nhiều**: parser của PostgreSQL tách `_` (Qasper có `x_a`, `__start__`) và không chuẩn hóa NFC (câu hỏi MLQA ở dạng NFD), Qasper chỉ 3/30 câu khớp top-50. Đã thay bằng hàm tách từ riêng `conduit_lexical_terms` để khớp script.
- Đoạn chỉ khớp từ khóa (cosine xa) vẫn bị bước lọc theo cosine loại nếu bật lọc từng đoạn; với `gate_only` thì giữ lại miễn đoạn tốt nhất qua ngưỡng. Đây là đúng thiết kế (review-rag mục gate 0,67), cần ghi khi so R1 và R2.
- Tồn tại từ trước: `PipelineState` lưu cosine theo khóa tệp + chỉ số đoạn, hai tệp trùng tên có thể ghi đè cosine của nhau ở nhánh hybrid vector + graph. Nhánh bm25 không dùng bảng này.
- Không thêm chỉ mục GIN: BM25 quét toàn bộ đoạn của một agent (cần N, df). Kho Qasper (1,8 triệu token) có thể tới hàng chục nghìn đoạn; đo thời gian truy vấn ở K3, chậm thì mới tính chỉ mục hoặc bảng thống kê df riêng.

### Cần bàn cùng nhau

1. Runner có cần điểm BM25 hay thứ hạng riêng từng nhánh trong phản hồi retrieval-test không? Hiện chỉ trả thứ tự sau gộp và cosine.

## 26/12 - K2b (tiền tố metadata: tên tài liệu và các cấp tiêu đề)

**Chi phí API: 2 lượt embedding** (1 lần nạp tệp luật mẫu 3 đoạn, 1 câu hỏi retrieval-test, đều chỉ vài trăm token). Không gọi LLM, không sinh mô tả đoạn bằng LLM.

Tên biến thể: **tiền tố metadata** (tên tài liệu + đường dẫn tiêu đề). Không gọi là "contextual retrieval" vì không có ngữ cảnh do LLM sinh.

| Việc | Kết quả | File | Hùng cần làm |
|---|---|---|---|
| Tạo tiền tố ở ai-service | `chunk_context.py`: tên tài liệu + `heading_path` của chunker structure, nối bằng " > ", tối đa 300 ký tự. Ví dụ `Luat Dat dai mau > Chương II > Điều 11. Hành vi bị nghiêm cấm...` | [chunk_context.py](../../../ai-service/chunk_context.py), [main.py](../../../ai-service/main.py) | - |
| Lưu riêng với nội dung gốc | V17 thêm `context_prefix`, `chunk_metadata` (heading, heading_path), `start_char`, `end_char`; `chunk_text` giữ nguyên nên trích dẫn và vị trí không đổi | [V17__add_kb_chunks_metadata.sql](../../../backend-gateway/src/main/resources/db/migration/V17__add_kb_chunks_metadata.sql), [KnowledgeBaseIngestionService.java](../../../backend-gateway/src/main/java/com/conduit/backendgateway/service/KnowledgeBaseIngestionService.java) | - |
| Bật/tắt trước embedding (lúc nạp) | `chunking.params.metadata_prefix: true`; ai-service embedding chuỗi "tiền tố + dòng trống + nội dung". Chỉ kho vector/hybrid. Ghi trong `chunking_used.params` nên `check_knowledge_base` của runner phân biệt được hai kho | [ChunkingParams.java](../../../backend-gateway/src/main/java/com/conduit/backendgateway/rag/ChunkingParams.java), [rag-config-form.tsx](../../../frontend/components/rag-config-form.tsx) | Thêm khóa này vào cấu hình R3/R4 |
| Bật/tắt cho BM25 (lúc hỏi) | `retrieve.params.bm25_metadata: true` (cần `bm25: true`): BM25 tìm trên tiền tố + nội dung (cột sinh `lexical_ctx_tsv`). Tiền tố luôn được lưu nên **không cần nạp lại, không tốn phí** | [KnowledgeBaseRepository.java](../../../backend-gateway/src/main/java/com/conduit/backendgateway/repository/KnowledgeBaseRepository.java), [pipeline-editor.tsx](../../../frontend/components/pipeline-editor.tsx) | Dùng cho nhánh "R2 chỉ thêm tiêu đề vào BM25" |

### Nguồn tên tài liệu

1. Dòng đầu văn bản là tiêu đề Markdown cấp 1 (`# Tên bài`): Qasper, ConditionalQA. Tiêu đề này cũng là `heading_path[0]` nên không lặp.
2. Không có thì lấy tên tệp nếu có chữ cái: MLQA (tên bài Wikipedia). Bỏ tên chỉ gồm số (mã arXiv `1601.02403`) hoặc giống UUID.
3. Không có cả hai thì tiền tố chỉ còn các cấp tiêu đề.

Chunker khác structure (fixed, recursive, semantic) không có `heading_path`, nên tiền tố chỉ còn tên tài liệu.

### Cấu hình cho runner

| Mã | `chunking.params` | `retrieve.params` |
|---|---|---|
| R1 | `{"chunk_size": 500}` | `{"context_chars": 5000}` |
| R2 | `{"chunk_size": 500}` | `{"context_chars": 5000, "bm25": true}` |
| R2 + tiêu đề trong BM25 (cùng kho R2) | `{"chunk_size": 500}` | `{"context_chars": 5000, "bm25": true, "bm25_metadata": true}` |
| R3 | `{"chunk_size": 500, "metadata_prefix": true}` | `{"context_chars": 5000}` |
| R4 (cùng kho R3) | `{"chunk_size": 500, "metadata_prefix": true}` | `{"context_chars": 5000, "bm25": true, "bm25_metadata": true}` |

Tất cả `"method": "structure"`, kho `vector`. R1 và R2 dùng chung một kho; R3 và R4 dùng chung một kho khác. Vậy chỉ cần **hai lần nạp** cho mỗi bộ.

### Ước lượng thêm chi phí nạp (offline, structure-500, không gọi API)

| Bộ | Số đoạn | Đoạn có tiền tố | Tiền tố trung bình | Ký tự embedding tăng |
|---|---:|---:|---:|---:|
| Qasper | 28.013 | 100% | 102 ký tự | +32,7% |
| ConditionalQA | 5.257 | 100% | 88 ký tự | +27,8% |
| MLQA | 5.546 | 100% | 16 ký tự | +4,5% |

Kho R3/R4 của Qasper khoảng 0,036 × 1,33 ≈ 0,048 USD. Số token chính xác sẽ đếm bằng tiktoken ở K3 trước khi xin duyệt.

### Kiểm thử

- ai-service: **198 test, 0 lỗi**. Mới có 11 test ở `tests/test_chunk_context.py`:
  - thiếu tên tài liệu hoặc thiếu tiêu đề;
  - tên tệp là mã số;
  - tiền tố quá dài;
  - đoạn giáp ranh hai mục lấy mục chứa nhiều nội dung hơn;
  - văn bản luật Chương/Điều;
  - `text[start_char:end_char] == chunk_text`;
  - endpoint: bật cờ chỉ đổi chuỗi đưa vào embedding, nội dung trả về giữ nguyên.
- Backend: **328 test, 0 lỗi**. Mới có 9 test:
  - Cấu hình (3): `metadata_prefix` nhận ở mọi phương pháp, phải là boolean, kho graph từ chối; `bm25_metadata` cần `bm25`.
  - Nạp (2): cờ gửi riêng, không lọt vào tham số chunker; metadata và vị trí ghi đúng; thiếu metadata thì ghi NULL.
  - Truy hồi (2): `bm25_metadata` truyền xuống nhánh BM25.
  - **Test trên PostgreSQL thật (2)**:
    - BM25 chỉ thấy đoạn của đúng agent và tệp đã ready, giữ cosine;
    - cột metadata lưu đúng; BM25 chỉ khớp tiền tố khi bật `bm25_metadata`, và vẫn trả nội dung gốc.

    Test thứ nhất cũng là test cách ly tenant tự động mà K2a còn thiếu.
- Frontend: eslint và `tsc --noEmit` sạch.
- **Chạy thật qua toàn hệ thống:** tài khoản creator tạm và agent nháp, cấu hình structure-500 với `metadata_prefix`, tải tệp luật mẫu 3 điều.
  - 3 đoạn có tiền tố dạng `Luat Dat dai mau > Chương II > Điều 11. ...`, có heading và vị trí 0-221, 223-430, 432-669.
  - Câu "Chương II có điều nào?" với `bm25` + `bm25_metadata`: đoạn Điều 11 đứng đầu, dù nội dung đoạn không chứa "Chương II" (chỉ khớp qua tiền tố).
  - Đã xóa tệp và đoạn. Agent nháp và tài khoản `k2b-check-creator@conduit.test` còn trong DB dev local vì chưa có API xóa agent.

### Phát hiện quan trọng

- **Tên chương ở dòng kế tiếp không vào tiêu đề**: "Chương II" rồi xuống dòng "QUYỀN CỦA NHÀ NƯỚC" cho tiền tố chỉ có "Chương II". Đây là cách trình bày phổ biến của văn bản luật Việt Nam. Sửa ở `chunking._heading` khi làm K4, trước khi nạp Luật Đất đai.
- Tên tệp người dùng tải lên có thể vô nghĩa (vd. "final_v2"). Vì vậy tiền tố là tùy chọn của creator, mặc định tắt.
- Đoạn nạp trước V17 không có tiền tố: `bm25_metadata` trên các đoạn này không có tác dụng. Kho K3 nạp mới nên không ảnh hưởng.
- Lỗi có sẵn, ngoài phạm vi: `DELETE /agents/{id}` (chưa có endpoint) trả 500 thay vì 405, vì `GlobalExceptionHandler` không xử lý `HttpRequestMethodNotSupportedException`.

### Cần bàn cùng nhau

1. Đồng ý tách hai công tắc (embedding lúc nạp, BM25 lúc hỏi) như bảng cấu hình trên không? Bảng R0-R4 của tasks.md coi R4 là "trước embedding và BM25", tương ứng bật cả hai.

## 26/12 - K3: đếm token trước khi xin duyệt (chưa chạy, chưa tốn phí)

Đếm bằng tiktoken `cl100k_base` (tokenizer của text-embedding-3-small, 0,02 USD/1 triệu token) trên đúng chunker structure-500 và tiền tố của ai-service. Script: [count_index_tokens.py](../../../experiments/rag/count_index_tokens.py).

| Bộ | Tệp | Đoạn | Kho R1/R2 (không tiền tố) | Kho R3/R4 (có tiền tố) |
|---|---:|---:|---:|---:|
| Qasper | 375 | 28.013 | 1.817.262 token, 0,0363 USD | 2.363.392 token, 0,0473 USD |
| ConditionalQA | 219 | 5.257 | 357.735 token, 0,0072 USD | 453.262 token, 0,0091 USD |
| MLQA | 243 | 5.546 | 941.232 token, 0,0188 USD | 980.642 token, 0,0196 USD |
| **Tổng** | 837 | 38.816 | 3.116.229 token, **0,062 USD** | 3.797.296 token, **0,076 USD** |

- **Nạp hai kho cho cả ba bộ: khoảng 0,14 USD**, 837 × 2 = 1.674 lượt tải tệp; mỗi tệp gọi embedding 1 request vì chưa tệp nào quá 2.048 đoạn. Đoạn dài nhất 286 token.
- **Đo truy hồi dev**: 1.214 câu × 5 cấu hình (R1, R2, R2 + tiêu đề BM25, R3, R4) = 6.070 lượt embedding câu hỏi. Ước khoảng 300 nghìn token, **dưới 0,01 USD**. Không gọi LLM vì retrieval-test bỏ qua build_context và call_llm; tắt rewrite_query.
- R0 (fixed-1000 hay cấu hình mặc định cũ) chưa tính, sẽ đếm khi chốt cấu hình R0.
- **Chưa chạy. Chờ Hùng duyệt** (D1: hơn 10 lượt).

## 26/12 - Sửa form thử truy hồi (K3), màn hình xem đoạn (K5), tên chương xuống dòng (K4)

**Chi phí API: 0 USD.**

| Việc | Kết quả | File | Hùng cần làm |
|---|---|---|---|
| K3: form thử truy hồi luôn gửi `top_k` | **Lỗi có thật.** Form lấy ô Top-k của cấu hình gửi kèm mọi lần thử, nên backend bỏ `context_chars`: giao diện thử theo top-k, còn chat và runner chạy theo ngân sách 5.000 ký tự. Nay có ô "top-k: saved" để trống mặc định, chỉ gửi khi creator tự ghi đè | [rag-config-form.tsx](../../../frontend/components/rag-config-form.tsx) | Không ảnh hưởng runner (runner đã không gửi top_k) |
| K5: thông tin từng đoạn khi thử truy hồi | Phản hồi thêm `rank`, `context` (tên tài liệu > tiêu đề), `heading_path`, `start_char`, `end_char`. Đầu phản hồi thêm `context_chars` (`top_k` null khi dùng ngân sách) và `distance_kind` (`cosine` / `graph` / `rrf`). Giao diện hiện thứ hạng, tệp, số đoạn, vị trí, loại khoảng cách và đường dẫn tiêu đề | [RagRetrievalTestService.java](../../../backend-gateway/src/main/java/com/conduit/backendgateway/service/RagRetrievalTestService.java), [RetrievalTestResponse.java](../../../backend-gateway/src/main/java/com/conduit/backendgateway/dto/agent/RetrievalTestResponse.java), openapi | Có thể dùng `start_char`/`end_char` để định vị bằng chứng thay vì tìm chuỗi (đoạn nạp từ V17) |
| K4: tên chương ở dòng kế tiếp | "Chương II" + dòng "QUYỀN CỦA NHÀ NƯỚC" thành tiêu đề "Chương II. QUYỀN CỦA NHÀ NƯỚC". Chỉ gộp dòng kế tiếp ngắn (≤150 ký tự), toàn IN HOA, không phải đầu mục | [chunking.py](../../../ai-service/chunking.py) | - |

- Metadata của đoạn lấy bằng **một truy vấn phụ** cho tối đa 20 đoạn, ghép theo tệp + số đoạn + md5 nội dung. Hai tệp trùng tên có cùng số đoạn vẫn không bị ghép nhầm. Đoạn từ đồ thị hoặc nạp trước V17 thì các trường này null.
- Ranh giới đoạn không đổi: đếm lại ba kho K1 ra đúng 28.013 / 5.257 / 5.546 đoạn và cùng số token, nên ước lượng chi phí K3 giữ nguyên. Thay đổi chỉ ảnh hưởng tiêu đề của văn bản luật.
- Kiểm thử:
  - Backend **331 test, 0 lỗi**. Mới có 3 test:
    - ngân sách được báo thay `top_k`, đoạn có thứ hạng, tiêu đề, vị trí, và đoạn trùng tệp + số đoạn nhưng khác nội dung không nhận metadata;
    - `top_k` ghi đè ngân sách;
    - test trên PostgreSQL thật: md5 của PostgreSQL trùng md5 UTF-8 của Java với tiếng Việt có dấu, và chỉ lấy đoạn của đúng agent.
  - ai-service **199 test, 0 lỗi**.
  - Frontend: eslint và `tsc --noEmit` sạch.

## 26/12 - K3: script nạp kho và ghi manifest (chưa chạy thật)

**Chi phí API: 0 USD.**

[k3_index.py](../../../experiments/rag/k3_index.py) có hai chế độ.

`count` (mặc định, không mạng) đếm token. Ba chỉ mục trên ba bộ:

| Chỉ mục | Mã dùng | Qasper | ConditionalQA | MLQA |
|---|---|---:|---:|---:|
| `r0` fixed-1000 | R0 | 0,0364 USD | 0,0072 USD | 0,0188 USD |
| `plain` structure-500 | R1, R2 | 0,0363 USD | 0,0072 USD | 0,0188 USD |
| `meta` structure-500 + `metadata_prefix` | R3, R4 | 0,0473 USD | 0,0091 USD | 0,0196 USD |

- `plain` + `meta`: **0,14 USD**, 1.674 lượt tải.
- Thêm `r0`: **0,20 USD**, 2.511 lượt tải, 10,0 triệu token.

`real` cần `--confirm-cost` và `--max-usd`, dừng nếu ước lượng vượt trần. Các bước:
1. Mỗi (bộ, chỉ mục) một agent tên `K3 eval <bộ> <chỉ mục>`.
2. Đặt cấu hình trước khi tải lên, vì `chunking_used` được chốt lúc tải lên.
3. Tải tệp, giữ tối đa 4 tệp đang processing. Hàng đợi backend đầy thì tệp failed ngay, không tốn phí.
4. Tệp failed được xóa rồi tải lại, tối đa 2 lần.
5. Dừng nếu kho có tệp lạ hoặc tệp nạp bằng cách cắt khác.
6. Ghi `product-manifest.json` (gitignore) cho runner: tệp → doc_id, agent của từng mã, `rag_config` R0-R4.

Chạy lại được: tệp đã ready thì bỏ qua.

Ghi chú:

- **Runner của Hùng dễ chạy R3 nhầm trên kho R1.** `check_knowledge_base` chỉ kiểm params của cấu hình là tập con của `chunking_used.params`, mà `CONFIGS` trong runner không có `metadata_prefix`.
  - Manifest do script ghi đặt `metadata_prefix: true` trong `rag_config.R3/R4.chunking.params`, nên runner từ chối R3/R4 trên kho không có tiền tố. Có test gọi đúng hàm của runner.
  - Hùng nên dùng manifest này thay vì `CONFIGS`.
- Runner còn `MAX_QUESTION_CHARS = 500`; backend đã nhận 2.000 (K1).
- Tên tệp tiếng Việt (MLQA) giữ nguyên qua upload multipart. Đã kiểm **miễn phí**: tải tệp chỉ có khoảng trắng tên `Chiến dịch Guadalcanal.txt`, ai-service trả 422 trước khi embedding, `file_name` trả về đúng từng ký tự. Đã xóa tệp thử.
- Test: [test_k3_index.py](../../../experiments/rag/test_k3_index.py), 6 test, dùng backend giả:
  - cấu hình R1-R4 và manifest;
  - runner từ chối R3 trên kho plain;
  - giới hạn số tệp đang processing, nạp lại tệp lỗi;
  - dừng khi có tệp lạ hoặc tệp lỗi mãi.
- Còn thiếu cho phần chat của runner: tài khoản buyer, agent published và đã mua, credit. Các bước này cần admin duyệt agent và thanh toán giả lập; chưa làm.

**Chờ Hùng duyệt:** nạp `plain` + `meta` (0,14 USD), có thêm `r0` không (0,06 USD), rồi đo truy hồi dev (dưới 0,01 USD).


## 26/12 - K4: dữ liệu case study Luật Đất đai (offline, chưa chạy qua sản phẩm)

**Chi phí API: 0 USD.**

| Việc | Kết quả | File | Hùng cần làm |
|---|---|---|---|
| Kho và bộ câu hỏi | Văn bản luật và câu hỏi theo đúng định dạng runner, chia `dev/` và `test/` giống K1 | [prepare_k4.py](../../../experiments/rag/prepare_k4.py) | Kiểm chéo đáp án (mục "Cần bàn") |
| Tên chương dài nhiều dòng | Nối tối đa 5 dòng IN HOA liền sau "Chương X" thành một tiêu đề. Cả 13 chương có tên đầy đủ, ví dụ "Chương X. ĐIỀU TRA, ĐÁNH GIÁ ĐẤT ĐAI; ... VÀ CƠ SỞ DỮ LIỆU QUỐC GIA VỀ ĐẤT ĐAI" (4 dòng). Bản trước chỉ nối một dòng | [chunking.py](../../../ai-service/chunking.py) | - |
| Kiểm thử | [test_prepare_k4.py](../../../experiments/rag/test_prepare_k4.py) 8 test trên luật tự soạn: tách điều dừng ở chương kế tiếp, khoản/điểm có "và", điểm "đ", dòng mở đầu khoản, căn cứ không tồn tại thì dừng, chia tập ổn định theo seed | | - |

### Nguồn (ngoài repo, script ghim SHA-256 và dừng nếu khác)

- Văn bản: **Luật Đất đai số 47/2026/QH16**, bản .docx `luat-47-2026-qh16_0612091542.docx`, tải ngày 19/12/2026. SHA-256 `008eec73a82596cc8ab95996ba4d02d3b4712ec59ea15dcf2ff907b564956bf7`. Phạm vi: toàn văn 13 chương, 112 điều, 233.407 ký tự sau khi bỏ dòng gạch "____" và chuẩn hóa như ai-service (sửa 27/12, xem mục K4 ngày 27/12).
- Câu hỏi: `golden_dataset_luat_dat_dai_2026.jsonl`, 120 câu nhóm soạn với trợ giúp AI ngày 08/12/2026, **chưa kiểm tay**. SHA-256 `fcc0b8e49ad13ccfe1c964249d7ebd29a0107a191576af86808717d4a2312468`.
- Chạy lại: `python prepare_k4.py --law <docx> --golden <jsonl>`. Đầu ra `experiments/rag/data/prepared-k4/luat-dat-dai/` (gitignore).

### Cách tách chương, điều, khoản

- Kho: một tệp `Luật Đất đai 47-2026-QH16.txt`, chunker `structure` của ai-service. Tiêu đề có dạng "Chương II. ... > Mục 1. ... > Điều 15. ...". Có 1 đoạn không có tiêu đề (phần mở đầu trước Chương I).
- Bằng chứng (`evidence`) lấy theo căn cứ trong câu hỏi gốc:
  - "Điều N": cả điều, đến đầu điều, chương hoặc mục kế tiếp;
  - "khoản 1, 3, 4 và 5 Điều 90": từng khoản;
  - "điểm a, b khoản 1 Điều 54": từng điểm, kèm dòng mở đầu của khoản (dòng này mang chủ thể mà các điểm không nhắc lại);
  - căn cứ không tìm thấy thì script dừng. 82/82 câu tìm đủ.

### Luật chọn câu

| Nhóm | Số câu | Xử lý |
|---|---:|---|
| `answer`, chỉ dẫn Luật 47/2026 | 75 | Câu có đáp án |
| `out_of_scope` | 4 | Câu âm, đúng là phải từ chối |
| `insufficient_legal_source` | 3 | Câu âm |
| `clarify` | 16 | Loại: sản phẩm chưa có hành vi hỏi lại |
| `reject_false_premise` | 3 | Loại: đúng là phải sửa tiền đề chứ không từ chối; chấm tay riêng nếu cần |
| Cần nghị định hoặc luật khác | 19 | Loại: kho chỉ có Luật 47 |

Chia tập (seed 42, phân tầng theo nhóm câu):

| Tập | Câu | Tra cứu điều | Tình huống | Hiệu lực, chuyển tiếp | Câu âm |
|---|---:|---:|---:|---:|---:|
| test | 50 | 14 | 21 | 8 | 7 |
| dev | 32 | 11 | 15 | 6 | 0 |

- Trong 43 câu test có đáp án, 7 câu dẫn từ hai căn cứ trở lên.
- Câu dài nhất 256 ký tự, dưới giới hạn 500 của runner.
- SHA-256 đầu ra: `test/questions.jsonl` `38caa040...26d0`, `dev/questions.jsonl` `8bcaf522...a3`, `test/docs.jsonl` `3a38d950...dfac` (bản 27/12).

### Ước lượng chi phí nạp (offline, tiktoken `cl100k_base`)

| Cách cắt | Đoạn | Không tiền tố | Có tiền tố |
|---|---:|---:|---:|
| structure-300 | 1.257 | 116.074 token, 0,0023 USD | 271.163 token, 0,0054 USD |
| structure-500 | 696 | 116.081 token, 0,0023 USD | 202.443 token, 0,0040 USD |
| structure-1000 | 328 | 116.092 token, 0,0023 USD | 156.491 token, 0,0031 USD |

- Tiền tố làm số token tăng mạnh hơn ba bộ K1 (+74% ở structure-500) vì tên chương luật dài (tối đa 300 ký tự).
- Nạp đủ R0, R1, R3 cho luật dưới 0,01 USD. **Vẫn chờ Hùng duyệt cùng đợt K3.**
- Đếm lại ba kho K1 sau khi sửa tên chương: vẫn 28.013 / 5.257 / 5.546 đoạn, cùng số token. Ước lượng K3 giữ nguyên.

### Kiểm thử

- ai-service **200 test, 0 lỗi** (thêm 1 test tên chương hai dòng).
- experiments: test_prepare_k4 + test_k3_index + test_h3_quality + test_eval_rag_product + test_eval_rag_e2e **84 test, 0 lỗi**.
- `eval_rag_product.load_dataset` nạp được `test/` (50 câu, 43 có đáp án) và `dev/` (32 câu).

### Phát hiện quan trọng

- **Bộ câu hỏi do AI soạn, chưa ai kiểm tay.** Đọc thử: 21 câu có đáp án trùng dưới 60% từ với đoạn bằng chứng. Đọc LDD-006, LDD-008, LDD-031: là diễn đạt lại, căn cứ đúng. Các câu còn lại chưa đọc. Mỗi câu có `manual_check: "pending"`.
- LDD-083 (tập dev) dẫn khoản 2, 4 Điều 109 và Điều 110-112: 5 đoạn bằng chứng, tổng 18.993 ký tự (đoạn dài nhất 11.312), vượt ngân sách 5.000 ký tự. Context Recall của câu này không thể đạt 100%. Câu ở dev nên không ảnh hưởng bảng test.
- Bản cũ chỉ nối một dòng tên chương, nên 7/13 chương bị cắt tên (Chương II, V, VI, VIII, X, XI, XII). Đã sửa trước khi nạp.

### Cần bàn cùng nhau

- **Lệch với tasks.md mục 4.** tasks.md muốn 5 nhóm x 10 câu: tra cứu trực tiếp, diễn đạt lại, áp dụng có điều kiện, nhiều điều khoản, ngoài phạm vi. Bộ hiện có theo nhóm của tệp golden:
  - chỉ có 7 câu âm (cần 10);
  - không có nhãn "diễn đạt lại", chỉ có 7 câu nhiều căn cứ;
  - tập dev không có câu âm nên không chỉnh được ngưỡng từ chối trên dev.
  - Đề xuất: giữ bộ này để chạy thử. Muốn đúng 5x10 thì cần soạn thêm và kiểm tay khoảng 3 câu âm cho test và vài câu âm cho dev. Hùng quyết.
- Hùng kiểm chéo đáp án 43 câu test có đáp án, ưu tiên 21 câu trùng từ thấp.
- Có nên commit văn bản luật (văn bản pháp luật, không có bản quyền) và tệp golden vào repo để người khác chạy lại được không? Hiện cả hai nằm ngoài repo.

## 27/12 - K1: kiểm 50 câu âm MLQA của tập test

**Chi phí API: 0 USD.** Câu âm MLQA là câu tự tạo: bài nguồn nằm ngoài kho, chuỗi đáp án gốc không xuất hiện trong kho. Phép kiểm này xem kho có trả lời được bằng cách diễn đạt khác không.

**Người đọc là AI (Claude), không mù, chưa có người kiểm lại.** Cách làm:
1. BM25 offline trên toàn kho 243 bài (cửa sổ 350 ký tự), đọc 3 đoạn khớp nhất của từng câu.
2. Tìm thực thể và từ khóa chính của câu trong kho. Với các bài cùng chủ đề (Núi lửa trên Io, Thượng viện Hoa Kỳ, Lịch sử Malaysia, Cá voi xanh, Sự kiện 11 tháng 9, Thụy Sĩ, Úc, Đế quốc Anh), đọc thẳng các đoạn liên quan.

Nhãn từng câu và lý do: [labels.csv](../../../experiments/rag/results/k1-mlqa-negatives-check-20261227/labels.csv), kèm các script tìm kiếm trong cùng thư mục.

| Nhãn | Số câu | Ý nghĩa |
|---|---:|---|
| A - không trả lời được | 28 | Câu nêu rõ thực thể, kho không có thông tin |
| B - mơ hồ, không trả lời được | 19 | Câu viết theo đoạn gốc nên thiếu chủ thể ("Phi đội bị ép làm gì...", "Ai là người đầu tiên thử vai?"); kho không có đoạn trả lời |
| C - kho trả lời được | **3** | Xem bên dưới |

Ba câu C:
- **#31 `813850bb`** "Anh đã tham chiến chống lại ai từ năm 1914 đến 1918?". Bài "Đế quốc Anh" có câu "Anh tuyên chiến với Đức và các đồng minh của họ". **Trả lời được, nhãn âm sai.**
- **#30 `7de53b18`** "Tổ chức chính phủ nào chịu trách nhiệm chọn thượng nghị sĩ?". Bài "Thượng viện Hoa Kỳ" ghi "mỗi thượng nghị sĩ được bầu bởi toàn thể người dân trong tiểu bang". Đáp án gốc (viện lập pháp tiểu bang) là cách chọn thời Lincoln. Kho trả lời được theo cách hiểu hiện tại.
- **#43 `d96e257c`** "Họ đã lên máy bay nào?". Bài "Sự kiện 11 tháng 9" nêu các chuyến bay bị không tặc. Trả lời được theo cách hiểu khác.

Ghi chú:
- **#7 `18a6c178`** (người đưa ra Chính sách Kinh tế Mới của Malaysia) vẫn là A. Bài "Lịch sử Malaysia" dừng ở 1957 với Tunku Abdul Rahman, nên model dễ trả lời nhầm tên này: câu thử bịa tốt.
- 14/200 câu MLQA test (5 câu âm) ở dạng Unicode tách dấu (NFD). BM25 trong backend chuẩn hóa NFC cả câu hỏi lẫn đoạn (`conduit_lexical_terms`), nên không ảnh hưởng. Embedding nhận nguyên văn như người dùng thật gõ.
- Tập dev giữ nhãn tự động, không kiểm (theo đề xuất K1).

### Cần bàn cùng nhau

1. **Ba câu C:** đề xuất thay bằng câu kế tiếp trong nhóm 107 câu đã qua sàng lọc chưa dùng (cùng seed), rồi kiểm lại ba câu thay. Hoặc giữ nguyên 50 câu và báo Negative Rejection trên 47 câu A+B. Cần chốt trước khi khóa tập test; tôi chưa đổi `prepare_k1.py`.
2. **19 câu B (38%)** mơ hồ do cách tạo câu âm (câu MLQA gốc viết theo một đoạn cụ thể). Negative Rejection của MLQA vì vậy chủ yếu đo "từ chối câu mơ hồ hoặc nói về thực thể không có trong kho". Khi trình bày nên tách số A và B.

## 27/12 - K4: sửa lệch offset và đo trước bằng BM25 offline trên dev

**Chi phí API: 0 USD.**

| Việc | Kết quả | File | Hùng cần làm |
|---|---|---|---|
| Lệch offset giữa kho và bằng chứng | **Lỗi có thật, đã sửa.** `normalize()` của ai-service bỏ khoảng trắng cuối dòng, nên văn bản luật nạp vào sản phẩm ngắn hơn bản `prepare_k4` dùng tính bằng chứng 16 ký tự (dòng tên chương có ngắt dòng trong docx). Offset từ chương II trở đi lệch, runner có thể không định vị được đoạn. Nay `prepare_k4` chuẩn hóa văn bản bằng chính hàm của ai-service trước khi tính bằng chứng. Ba bộ K1 đã kiểm: 0 tài liệu bị đổi | [prepare_k4.py](../../../experiments/rag/prepare_k4.py), test mới trong [test_prepare_k4.py](../../../experiments/rag/test_prepare_k4.py) | Không cần, dữ liệu sinh lại; tập câu giữ nguyên 50/32 |
| Đo trước cỡ đoạn và tiền tố cho luật | BM25 offline trên 32 câu dev có đáp án, cùng quy ước với `eval_chunking_size`/`eval_retrieval_combo` (5.000 ký tự, tối đa 20 đoạn, bằng chứng phủ ≥ 50%) | [k4_bm25_offline.py](../../../experiments/rag/k4_bm25_offline.py), [kết quả](../../../experiments/rag/results/k4-bm25-offline-dev-20261227/) | - |

Evidence Recall@5000c (BM25 offline, dev 32 câu, so với structure-500 không tiền tố, KTC 95% bootstrap ghép cặp):

| Cấu hình | Đoạn | Recall | Đủ bằng chứng | Chênh [KTC 95%] | Tra cứu điều | Tình huống | Hiệu lực, chuyển tiếp |
|---|---:|---:|---:|---|---:|---:|---:|
| fixed-1000 (R0) | 234 | 0,791 | 20/32 | -0,016 [-0,099; +0,078] | 0,818 | 0,761 | 0,817 |
| structure-300 | 1.256 | 0,763 | 19/32 | -0,044 [-0,109; +0,016] | 0,773 | 0,700 | 0,900 |
| structure-300 + tiền tố | 1.256 | 0,783 | 21/32 | -0,023 [-0,091; +0,044] | 0,909 | 0,678 | 0,817 |
| **structure-500 (R1)** | 696 | 0,807 | 21/32 | - | 0,909 | 0,694 | 0,900 |
| structure-500 + tiền tố (R3/R4) | 696 | 0,825 | 22/32 | +0,018 [-0,029; +0,073] | 0,955 | 0,700 | 0,900 |
| structure-1000 | 332 | 0,848 | 24/32 | +0,042 [-0,013; +0,102] | 1,000 | 0,717 | 0,900 |
| structure-1000 + tiền tố | 332 | 0,833 | 23/32 | +0,026 [-0,039; +0,094] | 1,000 | 0,717 | 0,817 |

- **Không cấu hình nào khác structure-500 có ý nghĩa** (mọi KTC chứa 0, mẫu 32 câu). Chỉ là hướng: đoạn lớn hơn giúp câu tra cứu điều; tiền tố giúp câu tra cứu ở đoạn nhỏ (0,773 lên 0,909 ở structure-300), gần như không đổi ở câu tình huống.
- Đây **không phải số của sản phẩm**: sản phẩm xếp hạng bằng vector (R0, R1, R3) hoặc vector + BM25 (R2, R4). Dùng để chọn cấu hình nạp thử cho luật, không đưa vào bảng kết quả.
- Hai câu mọi cấu hình đều trượt: LDD-047 (tình huống, 3 căn cứ ở Điều 43 và 45, chỉ tìm được 1/3) và LDD-083 (5 căn cứ, 18.993 ký tự, vượt ngân sách).
- Gợi ý cho K4: nạp R0 (fixed-1000), R1 (structure-500) và thêm structure-1000 làm ứng viên cấu hình luật. structure-1000 chỉ có 332 đoạn, khoảng 116 nghìn token, dưới 0,003 USD. Chốt bằng vector trên dev sau khi Hùng duyệt.

## 27/12 - Nhánh R2h và công cụ đo truy hồi dev (K3, chưa chạy thật)

**Chi phí API: 0 USD.**

| Việc | Kết quả | File | Hùng cần làm |
|---|---|---|---|
| Nhánh R2 thêm tiêu đề chỉ vào BM25 (tasks.md mục 3) | Mã **R2h** = kho `plain` (cùng kho R1/R2) + `bm25` + `bm25_metadata`. Tiêu đề chỉ vào phía BM25, embedding giữ nguyên nên **không phải nạp lại**: `context_prefix` đã lưu cho mọi đoạn, backend chỉ đòi `bm25=true` khi bật `bm25_metadata`. Chỉ dùng chẩn đoán trên dev, không vào bảng cuối | [k3_index.py](../../../experiments/rag/k3_index.py), [test_k3_index.py](../../../experiments/rag/test_k3_index.py) | Runner không chạy R2h (`--configs` chỉ nhận R0-R5); không cần đổi |
| Đo truy hồi dev không chat | [k3_retrieval_dev.py](../../../experiments/rag/k3_retrieval_dev.py) chỉ gọi retrieval-test (embedding câu hỏi, không LLM), dùng lại hàm của runner H3 (`check_knowledge_base`, `retrieve_both`, `locate`, `process`) và **cùng cache** `cache/product-eval.sqlite`, nên H3 dùng lại các lượt này | | Xem 2 chỗ khác runner bên dưới |

Khác runner (có chủ đích, đều là 2 lỗi đã ghi ở review 26/12):
- Giới hạn câu hỏi 2.000 ký tự như backend. Runner còn 500, làm rơi 8 câu ConditionalQA dev. Công cụ đặt lại giới hạn cũ khi xong.
- Định vị đoạn của R3/R4 bỏ `metadata_prefix` trước khi cắt lại (đoạn lưu `chunk_text` gốc). Runner hiện ném ValueError ở chỗ này.

An toàn chi phí:
- `--mode real` bắt buộc `--confirm-cost`, `--max-calls`, `--max-usd`, và manifest phải trỏ vào thư mục `dev`.
- Bộ đếm dừng **trước** lượt sẽ vượt trần; lượt lấy từ cache không tính.
- Cấu hình agent luôn được trả lại (kể cả khi dừng giữa chừng).
- Kiểm lại dấu vân tay kho sau mỗi (bộ, mã); kho đổi thì dừng.

`--mode count` (không mạng), R0-R4 + R2h trên toàn bộ dev:

| Bộ | Câu | Lượt retrieval-test tối đa (6 mã) |
|---|---:|---:|
| Qasper | 479 | 5.748 |
| ConditionalQA | 285 | 3.420 |
| MLQA | 450 | 5.400 |
| **Tổng** | 1.214 | **14.568**, 467.148 token, **tối đa 0,0093 USD** |

Trần tính 2 lượt mỗi câu mỗi mã (lượt sau gate + lượt thuần khi gate chặn hết); thực tế gần 1 lượt. 0 câu dài quá 2.000 ký tự. Số này thay cho ước lượng "6.070 lượt" ngày 26/12 (khi đó chưa tính R0 và trường hợp gate chặn).

Kiểm thử:
- [test_k3_retrieval_dev.py](../../../experiments/rag/test_k3_retrieval_dev.py) 8 test, backend giả:
  - bộ đếm dừng trước trần lượt và trần USD;
  - count đúng trần 2 lượt/câu/mã, bỏ mã chưa có kho;
  - chạy đủ 6 mã kể cả R3/R4 không lỗi, câu > 500 ký tự vẫn đo, định vị được mọi đoạn, đủ 6 so sánh;
  - chạy lại chỉ đọc cache (0 lượt gửi);
  - dừng ở trần vẫn trả cấu hình cũ;
  - `real` thiếu cờ duyệt hoặc manifest không phải dev thì từ chối.
- Chạy thử `--mode mock` trên 4 câu MLQA dev thật: 6 mã, 0 lỗi.
- experiments: 7 file test **110 test, 0 lỗi**.

## 27/12 - Đăng ký trước: K3 (truy hồi dev) và K4 (case study luật)

Ghi **trước khi chạy thật bất kỳ lượt nào**, theo tasks.md mục 2. Chưa nhìn số truy hồi của sản phẩm trên các tập này. Số BM25 offline của K4 (mục trên) đã xem và chỉ dùng để chọn ứng viên. **Đề xuất, chờ Hùng đồng ý.** Sửa sau khi đã chạy thì ghi rõ là sửa sau.

### K3 - truy hồi R0-R4 và R2h trên dev

**Tập câu.** Toàn bộ dev của K1. Qasper hỏi dạng tên bài + câu hỏi, như bảng cuối.

| Bộ | Câu | Có đáp án | Không có | Tài liệu | SHA-256 `questions.jsonl` / `docs.jsonl` |
|---|---:|---:|---:|---:|---|
| Qasper | 479 | 400 | 79 | 375 | `517b8273858c…` / `f84c4eb654c3…` |
| ConditionalQA | 285 | 271 | 14 | 219 | `6f59609dbe9b…` / `3cbd06bc4c5d…` |
| MLQA | 450 | 400 | 50 | 243 | `99ac5169a72b…` / `eab1db822bd4…` |

**Cấu hình.** R0-R4 theo tasks.md mục 3 và R2h, lấy từ `k3_index.code_configs()`.
- Ngân sách 5.000 ký tự, tối đa 20 đoạn, `gate_only=true`, ngưỡng cosine 0,67.
- Không rewrite, không gọi LLM.
- Phía backend:
  - BM25 Okapi (k1 = 1,2, b = 0,75);
  - mỗi nhánh lấy 50 ứng viên (`RagPipeline.BM25_DEPTH`);
  - RRF k = 60 (`RrfFusion.K`).
- Ba thông số này trùng `eval_retrieval_combo.py`.

**Chỉ số.** Mỗi câu × cấu hình, tính hai lần: truy hồi thuần (trước gate) và sau gate.
- **Chỉ số chính:** Context Recall theo `budget_recall` trước gate, trên câu có đáp án.
- Chỉ số phụ:
  - Context Precision;
  - tỷ lệ có đoạn đúng tài liệu;
  - số đoạn và số ký tự;
  - số câu thiếu bằng chứng (recall = 0);
  - số câu bị gate loại hết, tách câu có đáp án và câu không có;
  - số đoạn không định vị được.

**So sánh.** Trong từng bộ, chỉ mô tả, không hiệu chỉnh Holm. Kiểm định chính thuộc bảng test của H3.
- Các cặp: R2-R1, R2h-R1, R3-R1, R4-R2, R4-R2h, R1-R0.
- Cách tính: bootstrap ghép cặp theo câu, 10.000 lần, seed 42, báo chênh và KTC 95%.

**Dùng kết quả thế nào** (khóa trước):
1. **Điểm xuất phát của R5** mỗi bộ (tasks.md: "bắt đầu từ cấu hình có Context Recall tốt nhất"):
   - lấy mã có Context Recall trước gate cao nhất trong R0-R4;
   - nếu KTC 95% của chênh với R1 chứa 0, xuất phát từ R1 (mặc định, nạp rẻ hơn);
   - R2h không được chọn vì không có trong runner. Nếu R2h tốt nhất, ghi lại để Hùng quyết có thêm vào runner không.
2. **R2h dùng trả lời một câu hỏi:** tiêu đề có cần vào embedding không, hay chỉ cần vào BM25? Xem R4-R2h:
   - KTC chứa 0: ghi "chưa thấy cần nạp lại kho có tiền tố" cho bộ đó;
   - R4 hơn có ý nghĩa: ghi "tiêu đề trong embedding có ích".
3. **Báo lỗi riêng.** Câu bị gate loại hết mà có đáp án được ghi là lỗi do lọc, không phải lỗi truy hồi. Dùng cho hướng dẫn chọn cấu hình.

**Xử lý lỗi.**
- Kho sai danh sách tệp, chưa ready, cắt khác cấu hình, hoặc đổi giữa lúc đo: dừng. Bỏ kết quả của (bộ, mã) đó, không sửa tay.
- Lỗi API ở một câu: ghi `error`, không tính recall 0, báo số câu lỗi. Lỗi vượt 2% một ô thì chạy lại riêng phần lỗi (cache giữ phần đã có), ghi lịch sử.
- Không retry tự động ngoài lượt runner đã có. Dừng vì trần thì chạy tiếp phần thiếu, không chạy lại từ đầu.
- Đoạn không định vị được: báo số đếm. Vượt 1% đoạn của một ô thì dừng, tìm nguyên nhân trước khi dùng số.

**Dự toán** (theo `count`, chờ Hùng duyệt):

| Đợt | Lượt | USD ước tính | Trần đặt khi chạy |
|---|---:|---:|---|
| Nạp `plain` + `meta` (R1-R4, R2h) | 1.674 tệp | 0,14 | `--max-usd 0.16` |
| Nạp thêm `r0` (R0) | 837 tệp | 0,06 | `--max-usd 0.07` |
| Đo truy hồi dev, 6 mã | ≤ 14.568 | ≤ 0,0093 | `--max-calls 15000 --max-usd 0.02` |

Thứ tự:
1. MLQA trước, `--max-q 5` để đối chiếu với script offline trên cùng kho (H3).
2. Chạy đủ ba bộ.
3. Ghi chi phí thực từ log nhà cung cấp.

### K4 - case study Luật Đất đai

**Tập câu.** Một tài liệu: Luật 47/2026/QH16, 233.407 ký tự, docs SHA `3a38d95094c2…`.
- **Dev (chọn cấu hình):** 32 câu, đều có đáp án, questions SHA `8bcaf522c870…`. Không có câu âm nên **không chỉnh ngưỡng gate trên dev**; giữ 0,67 như R0-R4.
- **Test (chạy một lần):** 50 câu = 43 có đáp án + 7 câu âm, questions SHA `38caa04019b9…`. Nếu Hùng sửa đáp án khi kiểm chéo, ghi SHA mới **trước** khi chạy test.

**Ứng viên** (nạp cùng đợt, 0,011 USD):
- R0 = fixed-1000;
- R1 = structure-500;
- R3 = structure-500 + tiền tố;
- S1000 = structure-1000.

S1000 thêm vì BM25 offline cho hướng tốt nhất (+0,042, KTC chứa 0).

**Chọn cấu hình luật** (khóa trước):
1. Đo truy hồi thuần bằng vector (như sản phẩm) trên 32 câu dev cho R1, R3, S1000.
2. Chọn mã có Context Recall trước gate cao nhất.
3. Chênh dưới 0,02 thì ưu tiên theo thứ tự R1, S1000, R3 (mặc định trước, rồi ít token nạp hơn).
4. Không đổi gì khác (prompt, gate, ngân sách) theo dev.
5. Với 32 câu, gần như chắc không có chênh lệch có ý nghĩa: báo đúng như vậy, không gọi là "tốt hơn".

**Test.**
- Ba cấu hình chạy qua sản phẩm: R0, R1 và cấu hình đã chọn. Nếu chọn R1 thì cấu hình thứ ba là R3, để test vẫn tách được tác động của tiêu đề (tasks.md mục 4).
- Chạy một lần. Lỗi hạ tầng thì chỉ chạy phần thiếu.

**Chỉ số test.** Context Recall, Context Precision, Answer Correctness, Faithfulness, **Citation Accuracy**, Negative Rejection (7 câu), số lần từ chối nhầm, p95, USD/câu.
- Citation Accuracy theo đúng định nghĩa tasks.md mục 4: đúng **và đủ** điều/khoản hỗ trợ kết luận, chia cho 43.
- Người kiểm đối chiếu văn bản gốc. Ghi rõ người kiểm là ai; nhãn do AI đọc thì ghi là AI.
- R1 với cấu hình chọn (hoặc R3): chỉ mô tả, bootstrap ghép cặp, không Holm (một so sánh, n = 43).

**Ví dụ phân tích.** 3-5 câu, chọn **sau** khi chạy test nhưng theo luật định trước:
- ít nhất 1 câu cả ba cấu hình đều đúng;
- 1 câu cấu hình chọn đúng mà R1 sai, nếu có;
- 1 câu thất bại;
- 1 câu âm.

Mỗi ví dụ ghi lỗi nằm ở dữ liệu, truy hồi, lọc hay sinh. LDD-083 (dev) không dùng vì vượt ngân sách theo thiết kế.

**Dự toán:**
- nạp 4 kho (r0, plain, meta, s1000): 4 lượt tải, 550.751 token, **0,011 USD** (`k3_index.py --mode count`; trước ghi "dưới 0,01", sửa cùng ngày, trước khi chạy);
- truy hồi dev: tối đa 448 lượt, 0,0007 USD. Công cụ đo cả 7 mã (thêm R0, R2, R2h, R4 để mô tả, gần như không tốn thêm); luật chọn ở trên chỉ xét R1, R3, S1000;
- chat test: 3 × 50 = 150 lượt gpt-4o-mini, khoảng 0,15-0,20 USD (gồm gợi ý khi từ chối).

Chat cần tài khoản buyer, agent đã duyệt, đã mua và có credit (chưa dựng). Công cụ nạp và đo cho luật: xem mục kế tiếp.

## 27/12 - K4: công cụ nạp và đo cho kho luật (chưa chạy thật)

**Chi phí API: 0 USD.**

| Việc | Kết quả | File | Hùng cần làm |
|---|---|---|---|
| Nạp kho luật | `k3_index.py` nhận thêm bộ `luat-dat-dai` (dữ liệu ở `data/prepared-k4`) và kho `s1000` = structure-1000 (overlap 0, min_size 200), đúng tham số đã đo trước bằng BM25. Mặc định vẫn chỉ ba bộ K1 | [k3_index.py](../../../experiments/rag/k3_index.py) | - |
| R5 cho runner | `--r5 luat-dat-dai=S1000` (hoặc `=R3`, `=R1`) ghi agent và cấu hình của mã đã chọn vào R5 của manifest, để runner chạy bảng luật R0, R1, R5 mà không phải sửa runner. Chạy lại `real` trên kho đã ready không nạp gì, chỉ ghi manifest. Mã sai hoặc kho chưa có thì dừng **trước khi** gọi mạng | | Đồng ý cách đưa cấu hình luật vào R5 |
| Đo truy hồi dev | `k3_retrieval_dev.py --datasets luat-dat-dai` đo 7 mã (thêm S1000, so S1000-R1). Mặc định vẫn ba bộ K1, số lượt K1 không đổi | [k3_retrieval_dev.py](../../../experiments/rag/k3_retrieval_dev.py) | - |

`--mode count` cho kho luật:

| Kho | Mã | Đoạn | Token | USD |
|---|---|---:|---:|---:|
| r0 fixed-1000 | R0 | 234 | 116.136 | 0,0023 |
| plain structure-500 | R1, R2, R2h | 696 | 116.081 | 0,0023 |
| meta structure-500 + tiền tố | R3, R4 | 696 | 202.443 | 0,0040 |
| s1000 structure-1000 | S1000 | 332 | 116.091 | 0,0023 |
| **Tổng** | | | **550.751** | **0,011** |

- Tệp luật 320 KB, dưới giới hạn tải lên 5 MB. Kho có tiền tố là một request embedding khoảng 202 nghìn token, dưới trần 300 nghìn token mỗi request của OpenAI.
- Kiểm tham số khi nạp phân biệt được s1000 với plain (cỡ 500 và 1000) và với r0 (khác method). Có test gọi đúng hàm `check_knowledge_base` của runner: R1 bị từ chối trên kho s1000 và ngược lại.
- Chạy thử `--mode mock` trên 3 câu luật dev: 7 mã, 0 lỗi, 0 đoạn không định vị được.
- Kiểm thử: test_k3_index **11 test** (thêm 5: cấu hình S1000, runner không lẫn kho 500/1000, R5 trong manifest đọc đúng qua `rag_config_for` của runner, `--r5` sai dừng trước khi gọi mạng, nạp được `files.json` của luật). experiments: 7 file **115 test, 0 lỗi**.

Thứ tự chạy K4 khi được duyệt:
1. `k3_index.py --mode real --datasets luat-dat-dai --indexes r0 plain meta s1000 --split dev --confirm-cost --max-usd 0.02 --out product-manifest-k4-dev.json` (tên riêng, không ghi đè manifest K1).
2. `k3_retrieval_dev.py --mode real --manifest product-manifest-k4-dev.json --datasets luat-dat-dai --confirm-cost --max-calls 500 --max-usd 0.002`.
3. Chọn mã theo luật đã đăng ký, ghi kết quả vào log **trước** khi chạy test.
4. `k3_index.py --mode real ... --split test --r5 luat-dat-dai=<mã> --out product-manifest-k4-test.json` (không nạp lại), rồi runner H3 chạy R0, R1, R5 trên 50 câu test. Nếu mã chọn là R1 thì không dùng `--r5`, runner chạy R0, R1, R3 như đã đăng ký.

## 27/12 - Chạy thật đợt 1-4 (Hùng đã duyệt): nạp kho K3/K4, chọn cấu hình luật trên dev

**Chi phí API (ước tính bằng tiktoken, chưa đối chiếu log nhà cung cấp):** xem bảng cuối mục.

Môi trường: tài khoản creator riêng `k3-eval-creator@conduit.test` trên DB local, mật khẩu ngẫu nhiên trong `.env`. Mỗi (bộ, kho) một agent tên `K3 eval <bộ> <kho>`.

### K4 - chọn cấu hình luật theo luật đã đăng ký (ghi trước khi chạy test)

Nạp 4 kho luật, số đoạn trong DB khớp đếm offline: r0 234, plain 696, meta 696, s1000 332. Truy hồi dev: 32 câu × 7 mã = 224 lượt retrieval-test, 0 lỗi, 0 đoạn không định vị được, gate không loại câu nào. Kết quả: [results/k4-retrieval-dev-20261227/](../../../experiments/rag/results/k4-retrieval-dev-20261227/).

| Mã | Context Recall trước gate | Precision | Đoạn | Ký tự | Câu thiếu bằng chứng |
|---|---:|---:|---:|---:|---:|
| R0 fixed-1000 | 0,509 | 0,181 | 5,0 | 4.940 | 12 |
| **R1 structure-500** | **0,588** | 0,110 | 12,8 | 4.744 | 8 |
| R2 R1 + BM25 | 0,750 | 0,133 | 12,3 | 4.794 | 2 |
| R2h R1 + BM25 có tiêu đề | 0,775 | 0,135 | 12,3 | 4.784 | 2 |
| R3 R1 + tiền tố | 0,604 | 0,110 | 14,3 | 4.762 | 8 |
| R4 R3 + BM25 có tiêu đề | 0,791 | 0,135 | 12,9 | 4.801 | 3 |
| S1000 structure-1000 | 0,562 | 0,166 | 6,1 | 4.520 | 11 |

Chênh ghép cặp (bootstrap 10.000, seed 42, mô tả, không Holm):

| Cặp | Chênh | KTC 95% |
|---|---:|---|
| R2 - R1 | +0,161 | [+0,052; +0,286] |
| R2h - R1 | +0,188 | [+0,073; +0,318] |
| R3 - R1 | +0,016 | [-0,099; +0,130] |
| R4 - R2 | +0,042 | [-0,010; +0,099] |
| R4 - R2h | +0,016 | [-0,083; +0,115] |
| R1 - R0 | +0,079 | [-0,060; +0,221] |
| S1000 - R1 | -0,026 | [-0,141; +0,083] |

**Áp luật đã đăng ký:** ứng viên vector R1 0,588, R3 0,604, S1000 0,562. R3 cao nhất nhưng hơn R1 0,016 < 0,02, nên theo thứ tự ưu tiên **chọn R1**. Vì chọn R1, bảng test luật chạy **R0, R1, R3** (đúng như đăng ký), không dùng `--r5`.

**Phát hiện ngoài luật chọn (ghi là sau khi xem dev):**
- Trên luật, thêm BM25 tăng rõ Context Recall: R2 và R2h hơn R1 có KTC không chứa 0. Câu thiếu bằng chứng giảm từ 8 xuống 2.
- Tiêu đề (tiền tố) gần như không đổi gì khi chỉ dùng vector (R3 - R1 +0,016), và chỉ thêm một ít khi đã có BM25.
- structure-1000 tốt nhất trong BM25 offline nhưng kém R1 khi xếp hạng bằng vector. Số offline không thay được số sản phẩm.
- Luật chọn chỉ xét ba ứng viên vector vì tasks.md mục 4 đặt câu hỏi về tiêu đề (R1 với R3). **Đề xuất cho Hùng, không phải luật đã đăng ký:** thêm R2 (hoặc R4) vào bảng test luật. Runner chạy được ngay vì manifest test có sẵn agent của R2/R4; thêm khoảng 50 lượt chat mỗi mã, khoảng 0,05 USD. Nếu thêm thì báo rõ là bổ sung sau khi xem dev.

### Phát hiện quan trọng: chỉ mục HNSW làm rơi đoạn khi DB có nhiều kho

Khi đo MLQA dev, câu `ae3f55c5…` ("Hệ thống miễn dịch tấn công cái gì?") có **0 đoạn** ở R1 và R3, kho có 243 bài. Chạy lại đúng câu SQL `findNearestChunks` trong Postgres với embedding của câu này, trên kho R1 (pgvector 0.8.6, `hnsw.iterative_scan = relaxed_order` như backend):

| Cách tìm | Số đoạn (LIMIT 50) |
|---|---:|
| Chỉ mục HNSW, `ef_search` 40 (mặc định) | **0** |
| Như trên, `max_scan_tuples` 200.000 hoặc `work_mem` 64 MB | 0 |
| `ef_search` 200 | 50 |
| Quét chính xác (tắt chỉ mục) | 50, gần nhất 0,486 |

- DB hiện có 92.576 đoạn của 52 agent; mỗi bộ K3 có ba kho gần giống nhau (r0, plain, meta). Chỉ mục HNSW dùng chung cho mọi agent, lọc `agent_id` sau khi tìm, và quét lặp không cứu được trường hợp này.
- Mẫu 10 câu MLQA dev (seed 7), 20 đoạn đầu trên kho R1, so với quét chính xác. Đo không chạm sản phẩm.

  | `ef_search` | Trùng với quét chính xác | Thời gian truy vấn trung bình |
  |---:|---:|---:|
  | 40 (hiện tại) | 185/200 (92,5%) | 7,1 ms |
  | 100 | 189/200 | 6,9 ms |
  | 200 | 195/200 | 8,0 ms |
  | 400 | 200/200 | 10,6 ms |

- Ảnh hưởng:
  - Chất lượng truy hồi của một agent **phụ thuộc dữ liệu của agent khác**.
  - Số dev vừa đo của các cấu hình chỉ dùng vector (R0, R1, R3, S1000) có thể bị hạ một ít. Nhánh BM25 tìm chính xác nên R2/R2h/R4 ít bị ảnh hưởng hơn; khoảng cách giữa BM25 và vector có thể bị phóng đại một phần.
  - Kết quả không tái lập được nếu DB đổi (thêm hoặc xóa kho).
- Ngoài câu rỗng, không câu nào lấy được dưới 3.000 ký tự, nên lỗi chủ yếu là **thay đoạn gần bằng đoạn xa hơn**, không phải thiếu đoạn.
- Khóa cache của runner (`ret:` + agent, kho, cấu hình, phiên bản runner) **không gồm cấu hình backend**: sửa backend rồi chạy lại vẫn đọc kết quả cũ từ cache. Phải dùng store mới.
- Đề xuất sửa: thêm `SET hnsw.ef_search = 400` vào `connection-init-sql` (application.yml). Thời gian truy vấn tăng khoảng 3,5 ms. Kèm test hồi quy và ghi chú cạnh V5. Chưa sửa, chờ quyết định.

### Sửa `ef_search` và đo lại

- Hai lựa chọn đã đăng ký từ trước:
  - V5 (TASK-75) chọn `ef_search` 40 trên FiQA với 50 agent mô phỏng.
  - Lần này đổi thành 400 dựa trên bằng chứng mới ở trên. Đây là **sai lệch có lý do** so với đăng ký V5.
- Sửa ở `connection-init-sql` thành một câu `set_config` cho cả hai biến (commit `6507cb8`).
  - Test mới `HnswSessionSettingsTest` kiểm mọi kết nối của pool.
  - Test lưu đoạn và cách ly tenant trên DB thật vẫn qua: 15 test, 0 lỗi.
  - Không sửa chú thích trong `V5__…sql` vì Flyway kiểm checksum.
- Sau khi khởi động lại backend, câu `ae3f55c5…` nhận 13 đoạn, đoạn gần nhất 0,4862, trùng quét chính xác.
- Số trước khi sửa được giữ để đối chiếu, có hậu tố `efs40`:
  - cache: `cache/product-eval-efs40-20261227.sqlite`;
  - kết quả: `results/*-efs40-20261227/`.
- Cache mới bắt đầu trống, vì khóa cache của runner không gồm `application.yml`.
- Luật dev đo lại: gần như không đổi (chỉ số ký tự R1 4.744 thành 4.738), vì kho luật chỉ có 1 tài liệu và ít đoạn. Áp lại luật đã đăng ký vẫn **chọn R1**.

### K4 - test luật qua sản phẩm (đợt 5)

Runner H3 (`eval_rag_product.py`), 50 câu test × R0, R1, R3, `gpt-4o-mini`, mỗi câu một hội thoại. Kết quả: [results/k4-test-20261227-160053/](../../../experiments/rag/results/k4-test-20261227-160053/) (`tables.md`, `per_question.csv`, `raw.jsonl`).

Trước khi chạy:
- Buyer riêng `k3-eval-buyer@conduit.test` (mật khẩu trong `.env`) mua 3 agent luật (giá 0, 600.000 credit mỗi agent). Agent đã qua submit và admin duyệt trên DB local.
- `h3_preflight.py --live`: 0 mục trượt. Cần đặt `AI_SERVICE_BASE_URL=http://localhost:8001`, vì preflight mặc định gọi cổng 8000.
- Chạy thử 5 câu × 3 mã: 15 lượt, 0,00066 USD/lượt.
  - Mọi câu được trả lời có `sources_match = 1`; câu bị từ chối không có nguồn để đối chiếu.
  - LiteLLM không thử lại ngầm.

| Cấu hình | Context Recall | Context Precision | F1 | Answer Recall | Từ chối nhầm | Negative Rejection (7) | p95 (s) | USD/câu |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| R0 fixed-1000 | 48,0% | 16,3% | 0,382 | 57,4% | 32,6% | 100% | 5,77 | 0,00067 |
| **R1 structure-500** | 69,3% | 9,6% | 0,447 | 67,9% | 18,6% | 100% | 5,41 | 0,00069 |
| R3 R1 + tiền tố | 70,3% | 8,9% | 0,423 | 64,0% | 18,6% | 100% | 5,30 | 0,00068 |

Chênh ghép cặp trên 43 câu có đáp án (bootstrap 10.000, seed 42, mô tả):

| Cặp | Context Recall | Answer Recall | F1 |
|---|---|---|---|
| R1 - R0 | +0,213 [+0,078; +0,349] | +0,106 [+0,052; +0,169] | +0,065 [+0,025; +0,113] |
| R3 - R1 | +0,010 [-0,054; +0,085] | -0,040 [-0,086; +0,000] | -0,024 [-0,051; -0,001] |

- Cắt theo cấu trúc điều khoản (R1) tốt hơn rõ so với cắt cố định (R0) ở cả truy hồi lẫn câu trả lời; từ chối nhầm giảm từ 32,6% xuống 18,6%.
- Tiền tố tiêu đề (R3) không giúp truy hồi luật; F1 hơi giảm. Khớp với dev (R3 - R1 +0,016).
- 7/7 câu âm được từ chối đúng ở cả ba cấu hình.
- **Chưa đo:** Citation Accuracy (cần người kiểm 43 câu với văn bản gốc), Faithfulness, Answer Correctness theo nhóm câu. Số ở bảng là chấm tự động của runner, chưa ai kiểm tay.
- Chi phí: 150 câu trả lời, 0,102 USD thượng nguồn (`usage_logs`), cộng gợi ý câu hỏi khi từ chối và embedding câu hỏi (dưới 0,001 USD).
- DB có đúng 150 câu trả lời trong 150 hội thoại: **không lượt nào bị gửi trùng**, kể cả qua hai lần bị dừng.

Sự cố khi chạy, đã xử lý:
1. **Runner dừng ở R3:** `locate()` truyền `metadata_prefix` vào `chunk()` (lỗi đã nêu ở review K6). Sửa trong runner và `MockBackend` (commit `2ff26b6`, thêm `LocateTest`, experiments 116 test qua). Khóa cache không đổi (`code_version` chỉ băm 3 tệp Java), nên 10 lượt đã gửi không bị gửi lại.
2. **Máy hết bộ nhớ** (WinError 1455) khi chạy chat song song với 3 phép đo dev:
   - runner dừng lúc mở `docker exec` để đọc chi phí của lượt thứ 39 (đã gửi);
   - sau đó máy ảo WSL của Docker cũng sập.
   - Khởi động lại Docker, dữ liệu DB còn nguyên (92.576 đoạn). Chạy lại một mình: 111 lượt mới, lượt 39 được nhận lại từ trạng thái `pending`.
   - Từ đây chạy **lần lượt**, không song song.
- Đã xóa hai thư mục kết quả dở (`k4-test`, `k4-test-try5-20261227`); nội dung của chúng nằm trong lần chạy cuối.

### Chi phí đợt 1-5 (ước tính bằng tiktoken và `usage_logs`, chưa đối chiếu log OpenAI)

| Đợt | Lượt | USD |
|---|---:|---:|
| 1. Nạp kho K3 (r0, plain, meta × 3 bộ) | 2.511 tệp | 0,201 |
| 3. Nạp kho luật (4 kho) | 4 tệp | 0,011 |
| 2 + 4. Truy hồi dev trước khi sửa (efs40) | 7.519 | 0,005 |
| Chẩn đoán HNSW | 11 embedding | < 0,0001 |
| Truy hồi dev sau khi sửa (efs400) | ≤ 7.500 | ≤ 0,005 |
| 5. Chat luật test | 150 + 150 retrieval-test | 0,102 + gợi ý |
| **Tổng** | | **khoảng 0,33** |

## 27/12 - K4: bảng chấm Citation Accuracy và kịch bản demo (không tốn phí)

| Việc | Kết quả | File | Người kia cần làm |
|---|---|---|---|
| Bảng chấm trích dẫn | 43 câu có đáp án × R0, R1, R3, đọc từ `raw.jsonl` của đợt 5, không gọi API | [k4_citation_sheet.py](../../../experiments/rag/k4_citation_sheet.py), [citation_review.csv](../../../experiments/rag/results/k4-test-20261227-160053/citation_review.csv) | Chấm cột `cham_*` |
| Kịch bản demo | 2 cảnh trên agent đã nạp: đổi cách cắt (LDD-004, R0 với R1), bật BM25 trên giao diện (LDD-006) | [demo-k4.md](demo-k4.md) | Đọc, chạy thử cùng Khoa trước buổi họp |

Bảng chấm (`utf-8-sig`, mở được bằng Excel):
- Mỗi dòng có câu hỏi, căn cứ chuẩn (điều, khoản), ý bắt buộc. Mỗi cấu hình có câu trả lời, trạng thái, **các điều mà đoạn nguồn thật sự bao phủ** (tính từ vị trí ký tự của đoạn) và một cột gợi ý.
- Cột gợi ý chỉ để đọc nhanh, **không phải điểm**: "trả lời: khớp / thiếu / thêm / không nêu điều nào | nguồn: đủ căn cứ / THIẾU Điều X / không có".
- Người chấm ghi `cham_*` = 1 (trích đúng căn cứ), 0 (sai hoặc thiếu), R (từ chối, tính là trượt). `--score` từ chối tính khi còn ô trống. Script không ghi đè tệp đã có, để không xóa phần đã chấm.
- 3 test (`test_k4_citation_sheet.py`).

Gợi ý tự động (chưa ai kiểm):

| | Nguồn bao phủ căn cứ chuẩn | Câu trả lời nêu số điều | Từ chối |
|---|---:|---:|---:|
| R0 | 23/43 | 8 (+1 một phần) | 14 |
| R1 | 31/43 | khoảng 15 | 8 |
| R3 | 31/43 | khoảng 15 | 8 |

- Khoảng 20/43 câu trả lời **không nêu số điều nào**, dù nguồn có chứa điều đúng. Chat chỉ hiện nguồn dạng "tệp (đoạn …)", không có tên điều. Vì vậy Citation Accuracy theo nghĩa "câu trả lời dẫn đúng điều" sẽ thấp hơn nhiều so với độ phủ nguồn.

### Cần bàn cùng nhau
- Citation Accuracy chấm theo **câu trả lời** (dẫn đúng điều) hay theo **nguồn** (đoạn có chứa căn cứ)? Đăng ký trước (tasks.md mục 4) ghi "đúng **và đủ** điều/khoản hỗ trợ kết luận" nhưng không nói rõ là ở câu trả lời hay ở nguồn. Cần chốt **trước khi** chấm. Nếu chấm theo câu trả lời, báo cáo phải nói rõ prompt hiện không yêu cầu nêu số điều.
- Ai chấm: cần người đọc văn bản luật gốc, không dùng LLM.

## 27/12 - K4: bảng kiểm tay đáp án chuẩn và kiểm cách cắt văn bản luật (không tốn phí)

| Việc | Kết quả | File | Hùng cần làm |
|---|---|---|---|
| Bảng kiểm đáp án | 43 câu test có đáp án. Mỗi dòng có câu hỏi, căn cứ, đáp án, ý bắt buộc, lỗi nghiêm trọng và **nguyên văn đoạn luật** của căn cứ, cắt theo `evidence`, kèm tên điều. Không có câu trả lời của hệ thống, để người kiểm không bị dẫn dắt | [k4_answer_sheet.py](../../../experiments/rag/k4_answer_sheet.py), [answer_review.csv](../../../experiments/rag/results/k4-answer-check-test/answer_review.csv) | Kiểm cột `dap_an_dung`, `can_cu_dung` |
| Kiểm cách cắt luật | structure-500 không có đoạn nào chứa hai điều, nhưng có mảnh vụn (bên dưới) | - | - |

Bảng kiểm:
- Ký hiệu: `dap_an_dung`, `can_cu_dung` = 1 (đúng), 0 (sai), ? (chưa chắc). Ghi nội dung sửa vào `sua_dap_an`, `sua_can_cu`. `--summary` đếm và liệt kê câu cần sửa. Script không ghi đè bảng đã có. 3 test.
- Dòng xếp theo `trung_tu` (tỷ lệ từ của đáp án có trong đoạn căn cứ) tăng dần. Có 4/43 câu dưới 60%: LDD-021, 033, 023, 061.
  - Log 26/12 ghi 21 câu. Số đó đo **trước** khi sửa lệch offset 16 ký tự, có thể đoạn căn cứ lúc đó bị cắt sai. Chưa kiểm lại, dùng số mới.
- Cột `canh_bao` còn đánh dấu 8 câu phụ thuộc thời điểm (`future_case_from_snapshot`, `dated_case`) và 1 câu có đáp án nhắc điều ngoài căn cứ (LDD-081).

**Phát hiện quan trọng: đáp án chuẩn LDD-003 sai.**
- Đáp án ghi ba nhóm đất là "nông nghiệp, phi nông nghiệp và **chưa sử dụng**". Điều 9 Luật 47/2026 ghi nhóm thứ ba là "**Nhóm đất dự trữ phát triển**". "Đất chưa sử dụng" có vẻ lấy từ luật cũ.
- Câu này vẫn trùng từ 87% với đoạn căn cứ. **Độ trùng từ không bắt được đáp án sai**, nên phải đọc đủ 43 câu, không chỉ các câu trùng thấp.
- Trên bảng test, R1 trả lời "hai nhóm" (cũng sai, dù đã lấy đủ Điều 9) nhưng vẫn được Answer Recall 0,37 do trùng chữ với một đáp án sai.
- Hệ quả: số K4 hiện tại **chưa dùng để kết luận** được cho tới khi kiểm xong đáp án. Sửa đáp án thì chấm lại offline từ `raw.jsonl`, không phải gọi lại API.

**Cách cắt văn bản luật (structure-500, 696 đoạn)**
- Tách theo Phần > Chương > Mục > Điều. Tên chương nhiều dòng IN HOA được nối vào tiêu đề. Không đoạn nào chứa hai điều. 13/112 điều nằm gọn trong một đoạn. Điều dài bị cắt nhỏ bên trong điều, nhiều nhất Điều 110 với 38 đoạn.
- Khoản và điểm **không** là ranh giới đoạn. Điều dài hơn 500 ký tự được cắt theo dấu xuống dòng, rồi dấu ". ", rồi dấu cách.
- **Điểm yếu:** 29/696 đoạn là mảnh vụn dưới 30 ký tự (tổng 236 ký tự), ví dụ "8.", "2.", "cho cả thời gian thuê.".
  - Nguyên nhân: khoản dài hơn 500 ký tự bị cắt ở ". ", nên số khoản "8. " tách khỏi nội dung, và đuôi câu đứng riêng.
  - Ngoài ra 42 đoạn bắt đầu giữa câu.
  - Ảnh hưởng tới bảng test: **không đoạn vụn nào vào prompt** ở cả 50 câu R1. Nhưng đoạn nội dung mất số khoản, nên khó dẫn "khoản 8 Điều 27".
  - Hướng sửa sau, cần nạp lại và đo lại: coi đầu khoản ("1.", "a)") là dấu tách ưu tiên, và gộp mảnh dưới `min_size` vào đoạn liền kề trong cùng điều. Không sửa bây giờ vì bảng test đã chạy với chunker hiện tại.

## 27/12 - K4: cắt tới khoản, điểm (phương pháp `legal`)

Khoa yêu cầu sau khi xem cách cắt luật: `structure` chỉ bám tới cấp Điều, khoản và điểm bị cắt theo độ dài.
**Thêm sau khi đã chạy test K4, nên đây là đề xuất cải tiến, chọn trên dev.** Không đổi hành vi của `structure`; các kho và số liệu đã có giữ nguyên.

| Việc | Kết quả | File |
|---|---|---|
| Chunker `legal` | Như `structure` (Phần > Chương > Mục > Điều), rồi cắt tiếp trong điều theo khoản ("1. ") và điểm ("a) "), nhận theo đúng thứ tự (năm "2026." hay khoản trích dẫn bắt đầu lại từ 1 không bị nhận nhầm). Khoản vừa `size` không bao giờ bị cắt; khoản dài hơn tách thành câu dẫn + từng điểm; gộp tham lam các đơn vị liền nhau trong cùng điều; số khoản/chữ điểm luôn dính với câu đầu. `heading_path` thêm cấp khoản, đoạn chỉ có điểm mang câu dẫn của khoản: "Khoản 1, điểm d - khoản 3: Các trường hợp chuyển mục đích … bao gồm:". Văn bản không có điều thì cắt giống hệt `structure` | [chunking.py](../../../ai-service/chunking.py) `chunk_legal`, 5 test mới trong [test_chunking.py](../../../ai-service/tests/test_chunking.py) (ai-service 205 test qua) |
| Đưa lên sản phẩm | Backend nhận `legal` (`RagConfigOptions`, `ChunkingParams`), form có "legal (article, clause, point)" kèm giải thích, OpenAPI cập nhật | Java, [types.ts](../../../frontend/lib/api/types.ts), [rag-config-form.tsx](../../../frontend/components/rag-config-form.tsx) |
| Công cụ đo | Kho `legal` (cắt 500) cho luật, mã RL (vector) và RL2 (vector + BM25), so với R1 và R2 | [k3_index.py](../../../experiments/rag/k3_index.py), [k3_retrieval_dev.py](../../../experiments/rag/k3_retrieval_dev.py) (experiments 123 test qua) |

Trên văn bản luật (cắt 500):

| | structure-500 | legal-500 |
|---|---:|---:|
| Số đoạn | 696 | 691 |
| Mảnh dưới 30 ký tự | 29 | 5 |
| Đoạn bắt đầu giữa dòng | 71 | 52 |
| Đoạn chứa hai điều | 0 | 0 |
| Dài nhất | 500 | 500 |

5 mảnh còn lại là đuôi câu của một khoản hoặc điểm dài hơn 500 ký tự mà đoạn bên cạnh đã đầy.

BM25 offline trên 32 câu dev (0 USD, cùng quy ước mục 27/12 ở trên, [kết quả](../../../experiments/rag/results/k4-bm25-offline-dev-legal-20261227/)):

| Cấu hình | Recall | Đủ bằng chứng | Chênh với structure-500 [KTC 95%] |
|---|---:|---:|---|
| structure-500 | 0,807 | 21/32 | - |
| legal-500 | 0,822 | 22/32 | +0,016 [0,000; +0,047] |
| legal-500 + tiền tố | 0,802 | 21/32 | -0,005 [-0,052; +0,047] |
| legal-1000 | 0,838 | 23/32 | +0,031 [-0,034; +0,102] |

- Chênh nhỏ. Thước đo này tính bằng chứng là "tìm thấy" khi phủ 50%, nên gần như không thấy lợi ích chính của `legal`: đoạn trọn khoản và có nhãn khoản.
- Khoa báo đã duyệt nạp kho `legal` cho luật (0,0023 USD, 116.092 token) và đo bằng vector trên dev. Kết quả ở mục sau.

### Kết quả `legal` bằng vector trên dev (đã chạy thật)

- Nạp kho `legal` cho luật: 691 đoạn trong DB, đều có embedding, dài nhất 500 ký tự, 5 mảnh dưới 30 ký tự. Khớp với số đo offline. Ước tính 0,0023 USD (116.092 token). Các kho cũ có sẵn, không nạp lại. Manifest: `experiments/rag/product-manifest-k4-dev-legal.json`.
- Đo 32 câu dev: 64 lượt truy hồi mới (RL, RL2), khoảng 0,0001 USD. Các mã cũ lấy từ cache; R1 vẫn ra 0,588, trùng lần đo trước. [Kết quả](../../../experiments/rag/results/k4-retrieval-dev-legal-20261227/).

| Mã | Kho | Recall | Thiếu bằng chứng | Đoạn TB |
|---|---|---:|---:|---:|
| R1 | structure-500 | 0,588 | 8 | 12,8 |
| RL | legal-500 | 0,604 | 8 | 13,5 |
| R2 | structure-500 + BM25 | 0,750 | 2 | 12,3 |
| RL2 | legal-500 + BM25 | 0,744 | 3 | 12,8 |

| Cặp | Chênh | KTC 95% |
|---|---:|---|
| RL - R1 | +0,016 | [-0,052; +0,099] |
| RL2 - R2 | -0,005 | [-0,099; +0,094] |

- Mỗi cặp chỉ khác nhau ở 4 câu, 2 câu tốt hơn và 2 câu kém hơn:
  - RL so với R1: LDD-013 (0 lên 1), LDD-055 (0,33 lên 0,67); LDD-017 (0,5 xuống 0), LDD-028 (0,67 xuống 0,33).
  - RL2 so với R2: LDD-013, LDD-055 tốt hơn; LDD-017, LDD-057 (1 xuống 0) kém hơn.
- **Kết luận: trên dev, cắt tới khoản/điểm không cải thiện truy hồi đo được**, bằng vector cũng như khi thêm BM25. Không đề xuất đưa RL/RL2 vào test 50 câu, nên không cần xin thêm khoảng 0,035 USD mỗi mã.
- Vẫn giữ `legal` trong sản phẩm làm một tùy chọn. Lợi ích của nó là mỗi đoạn trọn một khoản và có nhãn khoản, giúp trích dẫn dễ hơn. Context Recall không đo được lợi ích này. Nếu muốn chứng minh thì phải đo bằng bảng Citation, việc này chưa làm.

## 27/12 - K3: kết quả truy hồi dev sau khi sửa `ef_search` (đã chạy thật)

Số chính thức là bản `efs400`. Bản `efs40` giữ để đối chiếu. Kết quả: [Qasper](../../../experiments/rag/results/k3-retrieval-dev-qasper-efs400-20261227/), [ConditionalQA](../../../experiments/rag/results/k3-retrieval-dev-conditionalqa-efs400-20261227/), [MLQA](../../../experiments/rag/results/k3-retrieval-dev-mlqa-efs400-20261227/).

### Sự cố: cache bị nhiễm, đã đo lại

- Lần đo đầu cho ra hai ô bất thường:
  - Qasper R1: 405/479 câu bị tính là "gate loại hết", recall sau gate chỉ còn 0,017;
  - ConditionalQA R2: 222/285 câu có truy hồi rỗng.
- Nguyên nhân:
  - Đợt chạy lúc 15:43 bị dừng giữa chừng vì máy thiếu bộ nhớ (HTTP 500 lúc 15:54).
  - Khi truy hồi lỗi, backend nuốt lỗi và trả danh sách rỗng (`KnowledgeRetrievalService`, cố ý để chat vẫn trả lời được). Danh sách này trông giống hệt trường hợp cổng chặn hết.
  - Runner lưu danh sách rỗng vào cache, nên lần đo sau dùng lại.
  - Có 926 bản ghi rỗng. Log backend từ 16:00 đến lúc đo xong không có lần truy hồi lỗi nào.
- Cách xử lý:
  - Sao lưu cache, xoá 926 bản ghi rỗng, chuyển kết quả hỏng sang `results/_stale-20261227/`.
  - Đo lại Qasper (313 lượt) và ConditionalQA (234 lượt). Các phần khác lấy từ cache.
  - MLQA không phải đo lại: chạy lúc 16:10, sau khi backend khởi động lại.
- Sửa gốc: `retrieve_all` trong `eval_rag_product.py` (file của Hùng) không lưu danh sách rỗng nữa. Câu bị cổng chặn thật chỉ tốn thêm 1 lượt embedding mỗi lần chạy. Có test `RetrievalCacheTest`.
- Đã kiểm các kết quả khác:
  - dev luật (15:43): 0 lỗi, 0 câu bị gate, số liệu trùng lần đo 19:31;
  - test luật 50 câu: chạy 16:00:53 qua chat, không qua cache `ret:`.
  - Hai kết quả này không bị ảnh hưởng.

### Context Recall trước gate (chỉ số chính), efs400

Mọi ô: 0 lỗi, 0 đoạn không định vị được. Câu có đáp án bị gate loại hết: Qasper 0, ConditionalQA 0, MLQA 1 câu mỗi mã (R0 thêm 1 câu không có đáp án).

| Mã | Qasper (400) | ConditionalQA (271) | MLQA (400) |
|---|---:|---:|---:|
| R0 | 0,236 | 0,847 | 0,510 |
| R1 | 0,284 | 0,847 | 0,682 |
| R2 | 0,274 | 0,800 | 0,802 |
| R2h | 0,370 | 0,840 | 0,797 |
| R3 | **0,516** | **0,926** | 0,655 |
| R4 | 0,452 | 0,881 | **0,805** |

Chênh (bootstrap ghép cặp, 10.000 lần, seed 42, chỉ mô tả, không hiệu chỉnh Holm):

| Cặp | Qasper | ConditionalQA | MLQA |
|---|---|---|---|
| R2 - R1 | -0,010 [-0,040; +0,019] | -0,047 [-0,076; -0,018] | +0,120 [+0,083; +0,158] |
| R2h - R1 | +0,086 [+0,051; +0,119] | -0,007 [-0,034; +0,020] | +0,115 [+0,077; +0,152] |
| R3 - R1 | +0,232 [+0,185; +0,278] | +0,079 [+0,050; +0,110] | -0,028 [-0,058; +0,000] |
| R4 - R2 | +0,178 [+0,132; +0,223] | +0,081 [+0,052; +0,111] | +0,003 [-0,020; +0,028] |
| R4 - R2h | +0,083 [+0,043; +0,121] | +0,041 [+0,016; +0,068] | +0,007 [-0,015; +0,030] |
| R1 - R0 | +0,048 [+0,004; +0,092] | -0,000 [-0,035; +0,036] | +0,172 [+0,128; +0,217] |
| R4 - R1 (thêm, cho luật 1) | +0,168 [+0,121; +0,214] | +0,034 [+0,001; +0,069] | +0,122 [+0,085; +0,160] |

Cặp R4 - R1 không có trong danh sách đã đăng ký. Tôi tính thêm bằng cùng hàm `rag_stats.paired`, vì luật 1 cần chênh của mã tốt nhất so với R1, mà ở MLQA mã tốt nhất là R4.

### So với efs40

- Qasper và ConditionalQA: mọi mã đổi không quá 0,003. Các kho này ít đoạn trên mỗi agent nên HNSW gần như không rơi đoạn.
- MLQA: R1 tăng 0,013 (0,669 lên 0,682), R3 tăng 0,026 (0,629 lên 0,655). Các mã có BM25 gần như không đổi, vì BM25 bù được đoạn mà vector bỏ sót.
- Không kết luận nào đổi. Riêng MLQA: ở efs40, R2, R2h và R4 bằng nhau (0,800); ở efs400, R4 cao nhất nhưng chỉ hơn R2 0,003.

### Áp luật đã khóa trước

1. **Điểm xuất phát R5:**
   - Qasper: **R3** (R3 - R1 +0,232, KTC không chứa 0);
   - ConditionalQA: **R3** (+0,079, KTC không chứa 0);
   - MLQA: **R4** (R4 - R1 +0,122, KTC không chứa 0). Lưu ý R4 và R2 gần như bằng nhau (+0,003 [-0,020; +0,028]), còn R2 không cần kho `meta`. Luật chọn mã cao nhất nên ghi R4. Hùng xem có muốn coi R2 là tương đương không.
   - R2h không cao nhất ở bộ nào, nên không cần thêm vào runner.
2. **Tiêu đề có cần vào embedding không (R4 - R2h):**
   - Qasper: R4 hơn có ý nghĩa, **tiêu đề trong embedding có ích**;
   - ConditionalQA: R4 hơn có ý nghĩa, **tiêu đề trong embedding có ích**;
   - MLQA: KTC chứa 0, **chưa thấy cần nạp lại kho có tiền tố**.
3. **Lỗi do lọc:** gần như không có. Gate chỉ loại hết 0-1 câu có đáp án mỗi ô, nên `gate_only` với ngưỡng 0,67 không làm mất câu.

- Đọc thêm: BM25 chỉ có ích khi đi kèm tiêu đề ở Qasper và ConditionalQA (R2 không hơn R1, nhưng R2h và R4 hơn). Ở MLQA, BM25 thuần đã có ích (+0,120). Lý do có thể là ở Qasper và ConditionalQA, câu hỏi nêu tên tài liệu, còn đoạn văn không chứa tên đó.

### Chi phí đợt efs400

Lượt truy hồi mới:
- MLQA 2.066;
- Qasper 2.321 + 121 + 313 (lần đầu, lần bị ngắt, lần đo lại);
- ConditionalQA 866 + 234;
- tổng **5.921 lượt**, chỉ embedding câu hỏi, dưới 0,005 USD theo dự toán.

Không có lượt LLM.

## 27/12 - K3: đối chiếu giao diện với backend; K4: ứng viên ví dụ

### Đối chiếu retrieval-test kiểu giao diện với kết quả runner (K3)

- Không có trình duyệt, nên đối chiếu ở mức request:
  - Form "Test retrieval" (`rag-config-form.tsx`) gửi `POST /agents/{id}/rag-config/retrieval-test` với `{question}`, chỉ thêm `top_k` khi người dùng ghi đè. Runner gửi đúng body này.
  - Tôi gọi lại đúng request đó cho 5 agent kho luật (R0, plain, meta, s1000, legal) × 5 câu dev đầu, trên cấu hình đang lưu, không đổi cấu hình. Sau đó so với kết quả runner đã ghi trong cache.
  - Script: `scratchpad/ui_vs_backend.py`, không commit. 50 lượt truy hồi, khoảng 0,00003 USD.
- Kết quả:
  - Cả 25 cặp đều có bản ghi của runner, tức cấu hình đang lưu đúng là cấu hình đã đo.
  - Khoảng cách cosine lệch tối đa 0,0012, do embedding của OpenAI không cho ra đúng từng bit mỗi lần gọi.
  - Lệch này có khi đổi thứ tự hai đoạn sát nhau, hoặc thay đoạn ở hạng cuối sát ngân sách ký tự. Lần chạy 2 có 1/25 câu đổi 1 đoạn (R0, LDD-007, hạng 5). Lần chạy 1 có 3/25 câu đổi 1 đoạn.
- **Kết luận:** giao diện và runner gọi cùng một đường, cho cùng kết quả trong mức nhiễu của embedding. Phần nhìn bằng mắt (thứ hạng, tiêu đề, cosine hiện đúng) kiểm khi tập demo.

### Ứng viên ví dụ K4

- [k4-vi-du-ung-vien.md](k4-vi-du-ung-vien.md): 8 câu từ test 50 câu, mỗi câu có bảng R0/R1/R3 (trạng thái, hạng bằng chứng, câu trả lời) và nhận xét lỗi nằm ở dữ liệu, cắt, truy hồi hay sinh.
- Đề xuất 5 câu:
  - LDD-005: thành công nhờ cắt cấu trúc;
  - LDD-048: tiêu đề giúp, R3 so với R1;
  - LDD-025: điểm tách khỏi khoản;
  - LDD-089: có căn cứ vẫn từ chối;
  - LDD-031: khác từ ngữ, mọi cấu hình đều trượt.
  - Dự phòng: LDD-004, LDD-003, LDD-111.
- Hai điểm đã kiểm lại bằng chuỗi trong ngữ cảnh:
  - LDD-003 R1 có đủ "3. Nhóm đất dự trữ phát triển" (cùng đoạn với khoản 2, hạng 5) mà vẫn trả lời "hai nhóm". Đây là lỗi sinh, không phải truy hồi.
  - LDD-004 R0: đoạn 0 kết thúc đúng ở "1. Bồi", nên định nghĩa bị cắt đứt.
- Người kiểm vẫn phải đối chiếu văn bản gốc và chọn câu cuối cùng.

## 27/12 - Tổng kết trạng thái phần Khoa (cuối ngày)

Mục này thay dòng trạng thái ở đầu log (ghi ngày 24/12, khi K3 và K4 chưa bắt đầu).

| Việc | Trạng thái | Ở đâu |
|---|---|---|
| K1 kho và bộ câu | Xong | các mục 24-26/12 |
| K2a BM25, K2b tiêu đề (metadata) | Xong | các mục 25-26/12 |
| K3 truy hồi dev R0-R4, R2h | **Xong**, đo lại sau khi sửa `ef_search` và sau sự cố cache | mục "K3: kết quả truy hồi dev…" |
| K3 sửa form `top_k`, đối chiếu giao diện với backend | Xong | mục "K3: đối chiếu giao diện…" |
| K4 case study luật | Test 50 câu (R0/R1/R3) xong. **Để sau theo quyết định 27/12:** kiểm tay đáp án, chấm Citation, chọn ví dụ, R2 trên test | các mục K4 |
| K5 màn hình kiểm thử | P1 xong (thứ hạng, tiêu đề, cosine). P2 (PCA, graph) để sau | - |
| K6 review H2/H3 | Xong (26/12) | `log-hung.md` |
| Hướng dẫn chọn cấu hình, phần truy hồi | **Bản nháp** | [huong-dan-chon-cau-hinh.md](huong-dan-chon-cau-hinh.md) |

**Kiểm thử ngày 27/12:**
- Backend: **332 test, 0 lỗi**, toàn bộ `./mvnw -o test`.
  - Máy thiếu bộ nhớ nên Mockito không tự gắn agent được. Phải chạy với `-DargLine="-javaagent:<byte-buddy-agent-1.17.7.jar>"`.
- ai-service: 205 test, 0 lỗi.
- experiments: 124 test, 0 lỗi.
- Frontend: `tsc --noEmit` và eslint không báo lỗi.

**Đã push** `dangkhoa` lên origin (`f1e8aca`).

**Cần Hùng:**
1. Khóa R5 và chạy H3 (ba bảng cuối trên test). Điểm xuất phát R5: Qasper R3, ConditionalQA R3, MLQA R4.
2. Quyết có coi R2 là tương đương R4 ở MLQA không (chênh +0,003 [-0,020; +0,028]).
3. Xem việc tôi sửa `eval_rag_product.py`: không lưu truy hồi rỗng vào cache.
4. Review K2 và K3 (K6), ghi vào cuối log này.

### Bảng chỉ số dùng trong đánh giá RAG

| Chỉ số | Đo gì | Cách tính | Chiều tốt | Nguồn | Đã đo |
|---|---|---|---|---|---|
| Context Recall | Bằng chứng có vào ngữ cảnh không | Số đoạn bằng chứng được ngữ cảnh phủ ≥ 50% ký tự / số đoạn bằng chứng | cao | Nhóm định nghĩa (cùng ý RAGAS, không dùng LLM chấm) | Dev 3 bộ + luật; test luật |
| Context Precision | Phần có ích của ngữ cảnh | Số đoạn chạm bằng chứng / số đoạn trong ngữ cảnh | cao | Nhóm định nghĩa | Như trên |
| Đúng tài liệu | Ngữ cảnh có đoạn thuộc đúng tài liệu | 0/1, trung bình | cao | Nhóm định nghĩa | Như trên |
| Answer Recall | Câu trả lời chứa bao nhiêu từ của đáp án | Token chung (tính lặp) / token đáp án, lấy max qua các đáp án | cao | Nhóm định nghĩa | Test luật |
| F1, EM | Trùng từ, khớp tuyệt đối | Như SQuAD, lấy max qua các đáp án | cao | SQuAD (Rajpurkar và cộng sự, 2016) | Test luật |
| False Refusal | Từ chối câu có đáp án | Số câu có đáp án mang trạng thái `INSUFFICIENT_EVIDENCE` / số câu có đáp án | **thấp** | Nhóm định nghĩa | Test luật |
| Negative Rejection | Từ chối đúng câu ngoài phạm vi | Số câu không có đáp án bị từ chối / số câu không có đáp án | cao | RGB (Chen và cộng sự, AAAI 2024) | Test luật (7 câu) |
| Faithfulness | Bám ngữ cảnh, không bịa | Chấm từng nhận định | cao | RAGAS (Es và cộng sự, 2024) | **Chưa đo** |
| Citation Accuracy | Dẫn đúng và đủ căn cứ | Số câu đúng và đủ / số câu có đáp án, người chấm | cao | Nhóm định nghĩa (đăng ký trước) | **Chưa đo** |
| p95 | Độ trễ đầu-cuối | Phân vị 95 của thời gian một lượt chat | thấp | Chuẩn chung | Test luật |
| USD/câu | Chi phí trả lời | Chi phí trong `usage_logs`, chưa gồm embedding câu hỏi và lượt gợi ý khi từ chối | thấp | Nhóm định nghĩa | Test luật |

- **Ba bảng cuối (Qasper, ConditionalQA, MLQA trên test) chưa có.** Đó là H3. Số K3 là số truy hồi trên dev, dùng để chọn cấu hình, không thay được bảng cuối.
