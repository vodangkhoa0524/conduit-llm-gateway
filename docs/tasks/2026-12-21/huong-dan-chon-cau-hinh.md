# Hướng dẫn chọn cấu hình RAG trong Conduit (bản nháp, phần truy hồi)

> **Trạng thái:** bản nháp từ kết quả K3, truy hồi trên dev.
> - Các cột chất lượng trả lời, p95 và USD/câu chưa có. Hùng bổ sung sau H3 (test đầu-cuối).
> - Case study Luật Đất đai để sau.
> - Số trong tài liệu này dùng để **chọn**, không phải kết quả cuối.

**Nguồn số:** `experiments/rag/results/k3-retrieval-dev-{qasper,conditionalqa,mlqa}-efs400-20261227/`. Cách đo ghi ở `log-khoa.md`, mục "K3: kết quả truy hồi dev sau khi sửa `ef_search`".

## Cách đọc

**Thiết lập chung:**
- Mặc định của Conduit là **R1**: cắt theo cấu trúc, đoạn 500 ký tự, chỉ tìm bằng vector, ngân sách 5.000 ký tự ngữ cảnh, cổng `gate_only` ở ngưỡng cosine 0,67.
- **Chất lượng** đo bằng Context Recall trước gate: tỷ lệ bằng chứng của đáp án có trong ngữ cảnh gửi model.
- **Chênh** là hiệu của cấu hình được xét trừ cấu hình so sánh. Dấu ngoặc vuông là khoảng tin cậy 95% (bootstrap ghép cặp theo câu, 10.000 lần, seed 42). Khoảng tin cậy không chứa 0 thì coi là chênh có thật.

**Các bộ dữ liệu:**

| Bộ | Nội dung | Số câu có đáp án |
|---|---|---:|
| Qasper | Bài báo khoa học tiếng Anh, dài, có mục rõ | 400 |
| ConditionalQA | Trang hướng dẫn chính sách tiếng Anh (gov.uk), nhiều mục ngắn | 271 |
| MLQA | Wikipedia tiếng Việt, đoạn ngắn, nhiều tên riêng | 400 |

**Chi phí:**
- Chi phí nạp là tiền embedding khi lập chỉ mục, giá text-embedding-3-small 0,02 USD cho 1 triệu token.
- Ở mọi cấu hình, lúc hỏi chỉ thêm 1 lượt embedding cho câu hỏi.

## Bảng tóm tắt

| Loại tài liệu | Nên chọn | Lý do chính |
|---|---|---|
| Tài liệu dài có tiêu đề rõ (bài báo, báo cáo) | **Cắt cấu trúc + tiêu đề trong embedding** (R3) | Qasper +0,232 so với R1 |
| Tài liệu hướng dẫn, chính sách, nhiều mục ngắn | **Cắt cấu trúc + tiêu đề trong embedding** (R3). **Không bật BM25** | ConditionalQA +0,079; BM25 làm giảm 0,047 |
| Văn bản tiếng Việt nhiều tên riêng, số liệu, đoạn ngắn | **Cắt cấu trúc + BM25** (R2). Tiêu đề không cần | MLQA +0,120 |
| Chưa rõ loại | Mặc định **R1**, rồi dùng màn hình kiểm thử truy hồi để thử R2 và R3 trên vài câu thật | Không có cấu hình tốt nhất chung |

## Từng khuyến nghị

### 1. Cắt theo cấu trúc thay vì cắt cố định (đã là mặc định)

- **Thay đổi so với mặc định:** không có, R1 đã cắt theo cấu trúc. Ở đây so R1 với R0 (cắt cố định 1.000 ký tự).
- **Chênh chất lượng (R1 - R0):**
  - MLQA **+0,172** [+0,128; +0,217];
  - Qasper **+0,048** [+0,004; +0,092];
  - ConditionalQA **0,000** [-0,035; +0,036]: **chưa thấy lợi ích**.
- **Chi phí:** tương đương. Cùng văn bản, không chồng lấn, nên số token nạp gần như bằng nhau.
- **Còn thất bại:**
  - Qasper vẫn chỉ đạt 0,284, vì bằng chứng rải ở nhiều đoạn của bài dài.
  - ConditionalQA không đổi, vì trang ngắn và mục nhỏ, cắt kiểu nào cũng gần như trọn mục.

### 2. Bật tiêu đề trong embedding (`metadata_prefix`, R3)

- **Thay đổi so với mặc định:** bật "đưa tiêu đề vào đoạn khi lập chỉ mục". **Phải nạp lại kho.**
- **Chênh chất lượng (R3 - R1):**
  - Qasper **+0,232** [+0,185; +0,278], mức tăng lớn nhất trong thí nghiệm;
  - ConditionalQA **+0,079** [+0,050; +0,110];
  - MLQA **-0,028** [-0,058; +0,000]: **không có lợi, có thể hơi kém**.
- **Chi phí nạp tăng theo độ dài tiêu đề:**

  | Bộ | Không tiêu đề | Có tiêu đề | Tăng |
  |---|---:|---:|---:|
  | Qasper | 1,82 triệu token | 2,36 triệu | +30% |
  | ConditionalQA | 0,36 triệu | 0,45 triệu | +27% |
  | MLQA | 0,94 triệu | 0,98 triệu | +4% |

  Ở mức giá trên, nạp lại toàn bộ Qasper có tiêu đề tốn khoảng 0,047 USD. Lúc hỏi không thêm phí.
- **Còn thất bại:**
  - Qasper tốt nhất cũng chỉ 0,516, nghĩa là gần một nửa bằng chứng chưa vào ngữ cảnh. Chưa tách được phần nào do ngân sách 5.000 ký tự, phần nào do xếp hạng.
  - MLQA không có tiêu đề có ích (đoạn Wikipedia ngắn), nên bật lên chỉ thêm nhiễu.

### 3. Bật BM25 (tìm từ khóa, gộp với vector bằng RRF, R2)

- **Thay đổi so với mặc định:** bật "Add keyword search (BM25)". **Không cần nạp lại kho.**
- **Chênh chất lượng (R2 - R1):**
  - MLQA **+0,120** [+0,083; +0,158]. Tỷ lệ ngữ cảnh có đoạn thuộc đúng tài liệu cũng tăng, từ 79,2% lên 88,7%;
  - Qasper **-0,010** [-0,040; +0,019]: **không có lợi**;
  - ConditionalQA **-0,047** [-0,076; -0,018]: **có hại**.
- **Chi phí:** không thêm lượt gọi API. BM25 chạy trong backend trên kho đã có. Độ trễ tăng thêm **chưa đo**, chờ p95 của H3.
- **Còn thất bại:**
  - ConditionalQA: BM25 kéo vào đoạn sai. Giả thuyết, chưa kiểm: văn bản chính sách lặp lại nhiều từ chung giữa các trang.
  - MLQA: vẫn khoảng 11% câu không có đoạn nào thuộc đúng tài liệu.

### 4. BM25 kèm tiêu đề (R2h: chỉ BM25 đọc tiêu đề; R4: cả embedding lẫn BM25 đọc tiêu đề)

- **Chênh chất lượng:**

  | So sánh | Qasper | ConditionalQA | MLQA |
  |---|---|---|---|
  | R2h - R1 | +0,086 [+0,051; +0,119] | -0,007 [-0,034; +0,020] | +0,115 [+0,077; +0,152] |
  | R4 - R2 | +0,178 [+0,132; +0,223] | +0,081 [+0,052; +0,111] | +0,003 [-0,020; +0,028] |
  | R4 - R2h | +0,083 [+0,043; +0,121] | +0,041 [+0,016; +0,068] | +0,007 [-0,015; +0,030] |

- **Đọc kết quả:**
  - Nếu đã bật BM25 cho tài liệu tiếng Anh có tiêu đề, nên bật luôn tiêu đề trong embedding (R4 hơn R2h).
  - Nhưng **R4 vẫn kém R3** ở Qasper (0,452 so với 0,516) và ConditionalQA (0,881 so với 0,926). Với hai loại tài liệu này, chỉ dùng tiêu đề, không thêm BM25.
  - Ở MLQA, R4 ngang R2 (+0,003). Bật thêm tiêu đề chỉ tốn công nạp lại kho.

### 5. Cổng lọc `gate_only`, ngưỡng 0,67 (giữ mặc định)

- **Kết quả:**
  - Trên cả 3 bộ, cổng chỉ chặn hết ngữ cảnh ở **0-1 câu có đáp án** mỗi cấu hình. Qasper và ConditionalQA không chặn câu nào; MLQA chặn 1 câu.
  - Context Recall trước và sau gate gần như bằng nhau.
- **Khuyến nghị:** giữ mặc định. Cổng không làm mất câu có đáp án ở các loại dữ liệu này.
- **Chưa đo:** khả năng cổng giúp từ chối câu ngoài phạm vi (Negative Rejection) trên 3 bộ này. Chờ H3.

## Các lựa chọn đã thử, chưa thấy lợi ích

| Lựa chọn | Kết quả | Kết luận |
|---|---|---|
| Đoạn 1.000 ký tự thay vì 500 (cắt cấu trúc) | Luật dev: -0,026 [-0,141; +0,083] | Giữ 500 |
| Cắt theo khoản, điểm (`legal`) | Luật dev: vector +0,016 [-0,052; +0,099]; kèm BM25 -0,005 [-0,099; +0,094] | Chưa thấy lợi ích về truy hồi. Giữ làm tùy chọn cho văn bản luật, chờ đo bằng Citation |

## Còn thiếu (Hùng bổ sung sau H3)

- Chất lượng trả lời trên test: Answer Recall, F1, từ chối nhầm, Negative Rejection, Faithfulness.
- p95 đầu-cuối và USD/câu, gồm mọi lời gọi lúc hỏi.
- Cấu hình R5 đã khóa cho từng bộ, với các bước pipeline bật hoặc tắt (`detect_language`, `rewrite_query`…).
- Kiểm tra: khuyến nghị dựa trên truy hồi ở trên có còn đúng khi đo đầu-cuối không. Nếu truy hồi tăng mà trả lời không tăng, phải ghi rõ.
