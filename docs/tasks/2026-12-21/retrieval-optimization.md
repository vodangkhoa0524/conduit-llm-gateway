# P0.5: tối ưu truy hồi trên DEV

Tiếp theo [retrieval-diagnostics.md](retrieval-diagnostics.md). Chỉ dùng dev, báo riêng từng bộ, không có lượt sinh câu trả lời.

**Cập nhật 29/12:** đã đủ vector của 814 câu hỏi. Có C2, có Recall@50/@100 và nơi mất bằng chứng cho cả ba bộ.

## 1. Đăng ký trước khi chạy (28/12, viết trước khi xem các số đánh dấu "chưa xem")

Chỉ số chính giữ nguyên định nghĩa K3: **Context Recall trước cổng**, ngân sách 5.000 ký tự, tối đa 20 đoạn. Mọi chỉ số khác là phụ. So cặp theo câu bằng bootstrap 10.000 lần (seed 42), hiệu chỉnh Holm trong từng họ so sánh của từng bộ.

### 1.1 Truy hồi theo tài liệu (Qasper)

Ba yếu tố, mỗi yếu tố hai mức: câu hỏi đưa đi embedding **có** hay **bỏ** tên bài; tìm **toàn kho** hay **trong bài nhận diện được**; vector đoạn **thường** hay **có tiền tố metadata**.

| So sánh (họ Holm) | Trả lời câu hỏi gì | Đã xem số chưa |
|---|---|---|
| C1: bỏ tên, trong bài, metadata - bỏ tên, toàn kho, metadata | Giới hạn phạm vi có tác dụng không | Chưa xem vế phải |
| C2: bỏ tên, trong bài, metadata - có tên, trong bài, metadata | Bỏ tên bài có tác dụng không | Chưa xem vế phải |
| C3: bỏ tên, trong bài, metadata - bỏ tên, trong bài, thường | Metadata còn giúp khi đã đúng bài không | Đã xem (+5,8 điểm), chỉ để mô tả |
| C4: bỏ tên, trong bài, metadata - R3 của K3 | Hiệu quả gộp so với cấu hình tốt nhất hiện có | Đã xem một phần |

- Nhận diện tài liệu chỉ dùng chữ trong câu hỏi và tên tài liệu trong kho, không đọc nhãn. Không khớp hoặc khớp nhiều hơn một tên: chạy như cấu hình gốc trên toàn kho, câu vẫn nằm trong mẫu.
- Đo thêm độ an toàn của luật nhận diện trên ConditionalQA và MLQA: bao nhiêu câu bị khoanh vào sai tài liệu.
- **Giữ** khi KTC 95% của C4 nằm trên 0 sau Holm, và số câu bị khoanh sai ở hai bộ kia không làm Context Recall giảm.

### 1.2 Cổng liên quan

- Dữ liệu: khoảng cách của đoạn gần nhất trong ngữ cảnh. Ba nhóm: có đáp án và ngữ cảnh có bằng chứng; có đáp án nhưng ngữ cảnh thiếu bằng chứng; không có đáp án.
- Chia dữ liệu: kiểm định chéo 5 phần **theo tài liệu** (câu cùng tài liệu luôn cùng phần), seed 42. Ngưỡng chọn trên 4 phần, chấm trên phần còn lại.
- Luật chọn ngưỡng: ngưỡng nhỏ nhất chặn không quá 5% số câu có bằng chứng trong ngữ cảnh ở phần hiệu chỉnh.
- Ứng viên: (a) 0,67 hiện tại; (b) ngưỡng riêng theo chiến lược truy hồi; (c) hồi quy logistic trên khoảng cách hạng 1, trung bình 5 đoạn đầu và độ chênh giữa hai số đó.
- Khả năng phân biệt đo bằng AUC giữa nhóm có bằng chứng và nhóm không có đáp án, không phụ thuộc ngưỡng.
- **Đổi cổng** khi recall sau cổng tăng với KTC 95% trên 0 và tỷ lệ chặn câu không có đáp án giảm không quá 5 điểm. Nếu chỉ đạt vế đầu thì báo là đánh đổi, không tự đổi.
- Cổng chặn ở đây chưa phải Negative Rejection: chỉ số đó tính trên câu trả lời của mô hình.

### 1.3 Reranker

- Đo trần trước: chọn đoạn theo nhãn từ N ứng viên đầu (20, 50, 100), cùng ngân sách. Trần này đọc nhãn nên chỉ là dư địa, không phải kết quả.
- Chỉ thử reranker thật ở bộ có dư địa từ 10 điểm trở lên với N = 50.
- **Đáng làm** khi KTC 95% của chênh lệch nằm trên 0 sau Holm ở ít nhất một bộ, không bộ nào giảm có ý nghĩa, và độ trễ thêm trên máy này dưới 1 giây mỗi câu.

## 2. Kết quả từng bộ

Các ô K3 đọc lại từ kết quả của Khoa (backend, HNSW `ef_search` 400). Các ô khác tính offline bằng cosine chính xác trên cùng vector. Đơn vị chênh lệch là điểm phần trăm. "Tốt hơn/kém hơn" là số câu. **Đây là chất lượng truy hồi, chưa phải chất lượng câu trả lời.**

**Đối chiếu với K3** (số câu có Context Recall trùng khít):

| Bộ | R1 | R2 | R3 | R4 |
|---|---:|---:|---:|---:|
| Qasper | 400/400 | - | 399/400 | 400/400 |
| ConditionalQA | 271/271 | - | 271/271 | 271/271 |
| MLQA-vi | 398/400 | 399/400 | 400/400 | 400/400 |

### 2.1 Qasper (400 câu có đáp án, 79 câu không có)

| Cấu hình | Recall trước cổng | Recall sau cổng | Precision | MRR | Recall@50 ứng viên | Câu recall 0 | Chặn nhầm câu có bằng chứng |
|---|---:|---:|---:|---:|---:|---:|---:|
| R1 (Automatic hiện tại) | 0,284 | 0,284 | 0,042 | 0,092 | 0,481 | 267 | 0 |
| **R3 (tốt nhất của K3)** | 0,516 | 0,516 | 0,068 | 0,199 | 0,879 | 167 | 0 |
| R4 | 0,452 | 0,452 | 0,058 | 0,136 | 0,843 | 195 | 0 |
| **Luật chặt của sản phẩm** (`document_scope`, 407/479 câu được khoanh) | **0,707** | 0,618 | 0,110 | 0,426 | 0,945 | 95 | 37 |
| Luật lỏng (479/479 câu được khoanh) | 0,743 | 0,635 | 0,118 | 0,477 | 0,960 | 83 | 46 |

Ma trận đầy đủ (Context Recall trước cổng / Recall@20 / @50 / @100 của ứng viên, luật lỏng):

| Câu hỏi đem đi embedding | Phạm vi | Vector thường | Vector có metadata |
|---|---|---|---|
| Có tên bài | Toàn kho | 0,284 / 0,331 / 0,481 / 0,562 (= R1) | 0,517 / 0,554 / 0,879 / 0,989 (= R3) |
| Có tên bài | Trong bài | 0,414 / 0,562 / 0,917 / 0,983 | 0,517 / 0,554 / 0,881 / 0,994 |
| Bỏ tên bài | Toàn kho | 0,150 / 0,170 / 0,244 / 0,301 | 0,176 / 0,205 / 0,291 / 0,341 |
| Bỏ tên bài | Trong bài | 0,685 / 0,776 / 0,958 / 0,997 | **0,743** / 0,796 / 0,960 / 0,998 |

| So sánh, trước cổng | Chênh | KTC 95% | p Holm | Tốt hơn/kém hơn |
|---|---:|---|---:|---:|
| C1: trong bài so với toàn kho (cùng bỏ tên, metadata) | +56,6 | [+51,9; +61,2] | 0,0008 | 246/0 |
| **C2: bỏ tên so với có tên (cùng trong bài, metadata)** | **+22,5** | [+18,1; +27,0] | 0,0008 | 124/13 |
| C3: metadata so với vector thường (cùng bỏ tên, trong bài) | +5,8 | [+2,7; +8,9] | 0,0008 | 58/17 |
| C4: gộp cả ba so với R3 | +22,6 | [+18,3; +27,1] | 0,0008 | 125/13 |
| X1: luật chặt so với R3 (thăm dò) | +19,0 | [+14,9; +23,3] | - | 107/13 |
| X3: luật lỏng so với luật chặt (thăm dò) | +3,6 | [+2,0; +5,4] | - | 18/0 |
| X4: trong bài so với R3, câu vẫn có tên bài (thăm dò) | +0,1 | [0,0; +0,4] | - | 1/0 |

| So sánh, sau cổng 0,67 | Chênh | KTC 95% | Tốt hơn/kém hơn |
|---|---:|---|---:|
| C1 | +45,8 | [+41,1; +50,5] | 200/0 |
| C2 | +11,7 | [+6,7; +16,8] | 104/43 |
| C3 | -2,7 | [-6,8; +1,3] | 55/51 |
| C4 | +11,9 | [+6,8; +16,9] | 105/43 |
| X1 (thăm dò) | +10,2 | [+5,6; +14,9] | 89/36 |

- **Tác động nằm ở việc bỏ tên bài, không nằm ở việc giới hạn phạm vi.** Khi câu hỏi còn tên bài và vector có metadata, tìm trong bài không thêm gì (0,517 cả hai): R3 vốn đã luôn tìm đúng bài. Cách giải thích hợp lý nhưng chưa kiểm: tên bài lấn át câu hỏi nên khó phân biệt các đoạn trong cùng bài.
- Giới hạn phạm vi vẫn bắt buộc: bỏ tên mà tìm toàn kho thì recall còn 0,176. Hai phần phải đi cùng nhau.
- X1, X3 và X4 là thăm dò: luật chặt được viết sau khi thấy luật lỏng nhận nhầm ở MLQA.
- Con số đại diện cho sản phẩm là luật chặt, **0,707** trước cổng và **0,618** sau cổng. 72 câu không được luật chặt nhận thì chạy như R3.
- Lợi ích này phụ thuộc vào cách đặt câu "tên bài + câu hỏi" của bộ đo. Người dùng không nêu tên tài liệu thì không được hưởng.

### 2.2 ConditionalQA (271 câu có đáp án, 14 câu không có)

| Cấu hình | Recall trước = sau cổng | Precision | MRR | Đúng tài liệu ở hạng 1 | Recall@20 ứng viên | @50 | @100 | Câu recall 0 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| R1 | 0,847 | 0,118 | 0,669 | 0,845 | 0,885 | 0,938 | 0,962 | 18 |
| **R3** | **0,926** | 0,127 | 0,727 | 0,904 | 0,949 | 0,980 | 0,988 | 8 |
| R4 | 0,881 | 0,127 | 0,692 | 0,919 | 0,920 | 0,976 | 0,985 | 13 |

| So sánh (mô tả) | Chênh | KTC 95% | Tốt hơn/kém hơn |
|---|---:|---|---:|
| R3 so với R1 | +7,9 | [+5,0; +11,0] | 47/8 |
| R4 so với R3 | -4,5 | [-7,2; -1,9] | 14/39 |
| R4 so với R1 | +3,4 | [+0,1; +6,9] | 45/29 |

- Luật chặt nhận 0 câu, nên bật `document_scope` không đổi kết quả. Luật lỏng nhận 23 câu, cả 23 đúng tài liệu, chỉ thêm 0,4 điểm khi giữ nguyên câu hỏi.
- **Không chạy reranker:** R3 đạt 0,926 nên dư địa tối đa 7,4 điểm, dưới mức 10 đã đăng ký.
- Nhóm không có đáp án chỉ có 14 câu, không đủ để kết luận về cổng.

### 2.3 MLQA-vi (400 câu có đáp án, 50 câu không có)

| Cấu hình | Recall trước cổng | Recall sau cổng | Precision | MRR | Recall@20 ứng viên | @50 | @100 | Câu recall 0 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| R1 | 0,683 | 0,680 | 0,053 | 0,479 | 0,728 | 0,793 | 0,830 | 127 |
| R2 | 0,803 | 0,800 | 0,063 | 0,593 | 0,838 | 0,888 | 0,910 | 79 |
| R3 | 0,655 | 0,653 | 0,050 | 0,443 | 0,700 | 0,770 | 0,830 | 138 |
| **R4** | **0,805** | 0,803 | 0,063 | 0,569 | 0,848 | 0,898 | 0,915 | 78 |
| R4 + khoanh tài liệu, luật lỏng | 0,788 | 0,785 | 0,062 | 0,562 | 0,830 | 0,885 | 0,900 | 85 |

Recall@20/50/100 tính offline; các cột khác của R1-R4 lấy từ K3.

| So sánh | Chênh | KTC 95% | Tốt hơn/kém hơn |
|---|---:|---|---:|
| R4 so với R1 (mô tả) | +12,3 | [+8,5; +16,0] | 58/9 |
| R4 so với R2 (mô tả) | +0,3 | [-2,0; +2,8] | 12/11 |
| R3 so với R1 (mô tả) | -2,8 | [-5,8; 0,0] | 11/22 |
| X2: khoanh theo luật lỏng so với R4 (thăm dò) | -1,8 | [-3,3; -0,5] | 1/8 |

- **Luật lỏng bị loại.** Nó khoanh 33 câu, 6 câu sai tài liệu vì câu chỉ nhắc tới "Trái Đất", "Thụy Điển" hay "Benjamin Franklin". Luật chặt nhận 0 câu nên kết quả bằng R4.

## 3. Bằng chứng mất ở đâu

Tỷ lệ trên số đoạn bằng chứng bị thiếu. Mỗi bằng chứng có đúng một nơi mất. "Dấu hiệu" đứng riêng, có thể trùng nhau và không chứng minh nguyên nhân.

| Bộ, cấu hình | Ngoài 100 ứng viên | Có ứng viên nhưng xếp thấp | Hết ngân sách | Dấu hiệu: sai tài liệu | Dấu hiệu: đoạn kề có bằng chứng |
|---|---:|---:|---:|---:|---:|
| Qasper, R3 | 2% | **90%** | 7% | 0% | 45% |
| Qasper, `document_scope` (luật chặt) | 2% | **81%** | 17% | 0% | 50% |
| ConditionalQA, R1 | 27% | 48% | 25% | 0% | 52% |
| ConditionalQA, R3 | 9% | **59%** | 32% | 0% | 55% |
| ConditionalQA, R4 | 9% | 56% | 35% | 0% | 57% |
| MLQA, R1 | **54%** | 33% | 13% | 26% | 15% |
| MLQA, R2 | **45%** | 36% | 19% | 16% | 20% |
| MLQA, R4 | **44%** | 35% | 22% | 21% | 15% |

**167 câu Qasper có recall 0 ở R3:**

- Cả 167 câu đều có đúng bài ở hạng 1. Lỗi không phải là nhầm bài mà là chọn nhầm đoạn trong bài.
- 62 câu đã chạm một phần bằng chứng nhưng chưa đủ 50%.
- Bằng chứng gần như luôn có trong ứng viên, chỉ đứng quá thấp. Số câu có đoạn bằng chứng đầu tiên nằm trong N hạng đầu:

| Cấu hình | 5 | 10 | 20 | 50 | 100 |
|---|---:|---:|---:|---:|---:|
| R3 | 15 | 37 | 72 | 150 | 163 |
| Trong bài, câu còn tên bài | 15 | 37 | 72 | 151 | 166 |
| `document_scope` (luật chặt) | 66 | 93 | 124 | 159 | 166 |
| Luật lỏng | 76 | 104 | 135 | 163 | 167 |

- Luật chặt cứu được 84/167 câu trước cổng, luật lỏng 96.

## 4. Cổng liên quan

| Bộ, cấu hình | AUC tách câu có bằng chứng và câu không có đáp án | Cổng 0,67 chặn (có bằng chứng / không đáp án) | Ngưỡng riêng, kiểm định chéo: recall sau cổng | Ngưỡng riêng chặn (có bằng chứng / không đáp án) |
|---|---:|---:|---|---:|
| Qasper R3 | 0,628 | 0 / 0 trên 79 | -2,5 [-4,0; -1,1] | 12 / 14 |
| Qasper bỏ tên, trong bài, metadata | 0,594 | 46 / 18 trên 79 | **+7,4 [+5,0; +10,0]** | 15 / 10 |
| Qasper `document_scope` | 0,593 | 37 / 14 trên 79 | **+5,3 [+3,1; +7,5]** | 15 / 6 |
| ConditionalQA R3 | 0,793 | 0 / 0 trên 14 | -3,9 [-6,3; -1,9] | 14 / 2 |
| ConditionalQA R4 | 0,797 | 0 / 0 trên 14 | -3,2 [-5,4; -1,5] | 12 / 3 |
| MLQA R2 | 0,751 | 1 / 0 trên 50 | -4,3 [-6,3; -2,5] | 18 / 6 |
| MLQA R4 | 0,736 | 1 / 0 trên 50 | -3,8 [-5,8; -2,0] | 16 / 9 |

- Ở mọi cấu hình K3, cổng 0,67 gần như không làm gì: chặn 1 câu trên 1.214 và không chặn được câu không có đáp án nào.
- Khi khoanh trong một bài, câu hỏi không còn tên bài nên khoảng cách lớn hơn. Cổng chặn nhầm 46 câu có bằng chứng.
- Ngưỡng khoảng 0,71-0,74 lấy lại 7,4 điểm recall nhưng chặn câu không có đáp án giảm từ 18 xuống 10 (-10,1 điểm), vượt mức 5 điểm đã đăng ký. **Theo luật, đây là đánh đổi, không tự đổi cổng.**
- Hồi quy logistic không tốt hơn ngưỡng đơn. Khoảng cách cosine không tách được hai nhóm đủ rõ, nên không có ngưỡng nào giải quyết việc từ chối. Phần này cần đo ở mô hình trả lời.

## 5. Reranker

Dư địa khi chọn đoạn theo nhãn từ 50 ứng viên, cùng ngân sách: Qasper +21,7 điểm (0,743 lên 0,960), MLQA +9,3 điểm (0,805 lên 0,898), ConditionalQA +5,4 điểm (R3 0,926 lên 0,980).

**MLQA dưới mức 10 điểm đã đăng ký nên đúng ra không được thử.** Tôi vẫn chạy, vì vậy kết quả MLQA là thăm dò.

Xếp lại 50 ứng viên bằng cross-encoder đa ngữ chạy trên máy, rồi đóng gói cùng ngân sách:

| Bộ | Mô hình | Recall trước cổng | Chênh | KTC 95% | p Holm | Tốt hơn/kém hơn | MRR | Recall sau cổng |
|---|---|---:|---:|---|---:|---:|---:|---:|
| Qasper | Không xếp lại | 0,743 | - | - | - | - | 0,477 | 0,635 |
| Qasper | mMiniLM | 0,687 | -5,6 | [-9,4; -1,7] | 0,011 | 36/68 | 0,460 | 0,575 |
| Qasper | bge-reranker-v2-m3 | 0,712 | -3,0 | [-6,8; +0,7] | 0,119 | 37/61 | 0,468 | 0,611 |
| MLQA | Không xếp lại | 0,805 | - | - | - | - | 0,574 | 0,803 |
| MLQA | mMiniLM | 0,868 | +6,3 | [+3,3; +9,3] | 0,0004 | 32/7 | 0,739 | 0,865 |
| MLQA | bge-reranker-v2-m3 | **0,890** | **+8,5** | [+5,5; +11,5] | 0,0004 | 36/2 | 0,790 | 0,880 |

| Mô hình, phần cứng (50 đoạn mỗi câu) | p50 | p95 | RAM cao nhất |
|---|---:|---:|---:|
| mMiniLM, RTX 3050 6 GB | 340-348 ms | 474-576 ms | 1,3 GB |
| bge-reranker-v2-m3, RTX 3050 6 GB | 678-696 ms | 784-902 ms | 2,1 GB |
| mMiniLM int8, CPU (chỉ 8 câu) | 766 ms | 933 ms | 0,7 GB |

- bge-reranker-v2-m3 gần chạm trần ở MLQA (0,890 so với 0,898) nhưng không giúp Qasper.
- Xếp lại không giúp câu không có đáp án: ở MLQA cổng chặn 1/50 câu âm (không xếp lại: 0/50).
- Cache điểm nay gắn với đúng câu hỏi và đúng 50 đoạn. Đổi danh sách ứng viên hoặc thiếu câu thì dừng, không dùng nhầm điểm cũ. 50 câu âm MLQA đã được chấm bổ sung.
- mMiniLM bị loại: làm Qasper giảm có ý nghĩa.
- bge-reranker-v2-m3 đạt đủ ba điều kiện về số (có một bộ tăng, không bộ nào giảm có ý nghĩa, p95 dưới 1 giây), nhưng bộ tăng là bộ thăm dò, còn ConditionalQA không được thử vì thiếu dư địa. **Chưa đủ để đưa vào sản phẩm.**
- Chưa đo: chất lượng bản int8, bge-reranker-v2-m3 trên CPU (bản fp16 không nạp được trên CPU). Máy triển khai không có GPU thì chưa có số.

## 6. Tính năng đã đưa vào sản phẩm

`document_scope`, mặc định **tắt**, dùng chung cho mọi agent:

- Nhận diện bằng tên tài liệu trong ngoặc kép, sau từ gợi ý, hoặc đứng đầu câu. Không khớp hoặc khớp nhiều tên thì tìm toàn kho như cũ.
- Khi nhận diện được: chỉ tìm trong tài liệu đó, bỏ tên khỏi câu đem đi embedding. Không dùng BM25 trong phạm vi này, đúng như phần đã đo.
- Màn hình thử truy hồi có ô chọn tài liệu. Tài liệu không thuộc agent trả 404.
- **Đã sửa 29/12:** câu nhắc hai tài liệu mà tên này nằm trong tên kia (ví dụ "Luật A" và "Luật A sửa đổi") trước đó bị khoanh vào tài liệu tên dài. Nay coi là mơ hồ và tìm toàn kho. Số câu dev được nhận diện không đổi (407, 0, 0).
- **Đã kiểm trên trình duyệt (Edge)** với nhà cung cấp mô hình giả, không gọi API trả phí:

| Tình huống | Kết quả |
|---|---|
| Bật tùy chọn, lưu, tải lại trang | Giữ đúng trạng thái |
| Nêu tên một tài liệu trong ngoặc kép | Chỉ lấy tài liệu đó |
| Nhắc hai tài liệu | Tìm toàn kho |
| Tên trùng ở hai tài liệu | Tìm toàn kho |
| Tên tài liệu của agent khác | Tìm trong kho của mình, không lộ gì |
| Chọn tay từng tệp trùng tên | Lấy đúng tệp; ô chọn nay hiện giờ tải và mã để phân biệt |
| Gửi mã tài liệu của agent khác qua API | 404 |
| Creator khác gọi thử trên agent của mình | 403 |
| Người mua chat và nêu tên tài liệu | `rag_sources` chỉ có tài liệu đó; mô hình vẫn nhận câu hỏi gốc |

- Đối chiếu: câu SQL thật của sản phẩm cho cùng ngữ cảnh với bản offline ở 477/479 câu, cùng Context Recall 0,743. Luật nhận diện Java và Python cho kết quả giống nhau trên cả 1.214 câu dev.
- Độ trễ SQL trên máy này: tìm tên p50 21 ms, tìm đoạn p50 47 ms, p95 49 ms (28.013 đoạn). Chưa đo toàn tuyến qua chat.
- **Backlog, chưa làm:** cho người mua chọn tài liệu trong chat, do creator bật, mặc định tắt (Hùng quyết 29/12).
  - Review `rag_sources`: tên tệp hiện **đã** trả cho người mua ở sự kiện `sources`, trong lịch sử tin nhắn và trên giao diện chat, kèm số đoạn và khoảng cách cosine. Chỉ những tệp được dùng trong câu trả lời mới lộ; câu bị từ chối thì không có nguồn.
  - Vì vậy ô chọn không tạo ra loại thông tin mới, nhưng làm lộ **toàn bộ** danh sách tệp cùng lúc.
  - Khi làm nên có hai công tắc riêng: cho chọn tài liệu, và cho hiện tên tệp thật. Nếu ẩn tên thật thì `rag_sources` cũng phải trả tên hiển thị, nếu không công tắc thứ hai vô nghĩa.
  - Giao diện hiện chưa báo cho creator biết người mua thấy tên tệp.

## 7. Giữ hay bỏ

| Kỹ thuật | Quyết định | Căn cứ |
|---|---|---|
| Khoanh tài liệu, luật chặt | **Giữ, mặc định tắt** | Qasper +19,0 trước cổng, +10,2 sau cổng; hai bộ kia không đổi |
| Khoanh tài liệu, luật lỏng | Bỏ | MLQA -1,8 |
| Tiền tố metadata | Giữ dạng tùy chọn | Qasper +23,2, ConditionalQA +7,9; MLQA không giúp khi chỉ dùng vector |
| BM25 | Giữ dạng tùy chọn | MLQA +12,3 (R4 so với R1); hại Qasper và ConditionalQA khi thêm vào R3 |
| Đổi cổng 0,67 | Không đổi mặc định | Vượt giới hạn mất chặn đã đăng ký |
| Thêm đoạn kề (E1a, E1b), bỏ qua đoạn vượt ngân sách (E5) | Bỏ | KTC chứa 0 |
| Reranker | Chưa đưa vào; bge-reranker-v2-m3 là ứng viên cho kho tiếng Việt | Mục 5 |

## 8. Trả lời 8 câu hỏi

1. **Nút thắt lớn nhất.** Qasper: xếp hạng đoạn trong đúng bài (90% bằng chứng thiếu ở R3 có trong 100 ứng viên nhưng đứng thấp). ConditionalQA: cũng là xếp hạng (59%), rồi ngân sách (32%), nhưng chỉ còn 8 câu recall 0. MLQA: bằng chứng không vào 100 ứng viên (44%), rồi xếp hạng (35%).
2. **E3 hiệu quả nhờ đâu.** Nhờ bỏ tên bài khỏi câu đem đi embedding (C2: +22,5 điểm). Giới hạn trong bài một mình không thêm gì khi đã có metadata, nhưng là điều kiện để bỏ tên an toàn.
3. **Metadata cùng khoanh tài liệu.** Trước cổng có cộng thêm, +5,8 điểm. Sau cổng 0,67 thì không còn lợi rõ, -2,7 [-6,8; +1,3], vì cổng chặn nhầm nhiều hơn.
4. **Đổi cổng.** Không đổi mặc định. Creator bật khoanh tài liệu có thể đặt `max_distance` khoảng 0,72 và chấp nhận chặn được ít câu không có đáp án hơn.
5. **Reranker.** Có triển vọng cho MLQA (+8,5 điểm với bge-reranker-v2-m3, thăm dò), không đáng cho Qasper. Nên xác nhận trên một tập tiếng Việt khác trước khi đưa vào.
6. **Đủ điều kiện vào sản phẩm.** Khoanh tài liệu theo luật chặt (đã làm, mặc định tắt), tiền tố metadata và BM25 (đã có, tùy chọn).
7. **Căn cứ cho P0.4b.** Đủ để đề xuất đổi mặc định, chưa đủ để tự chọn theo tài liệu. Xem mục 9.
8. **H3 chạy thử.** Mã đã sẵn sàng, còn thiếu điều kiện vận hành. Xem mục 10.

## 9. Đề xuất cho P0.4b (chưa triển khai)

**Bước 1: đổi mặc định Automatic từ R1 sang R4.** Chưa thay ngay.

| Bộ | R4 so với R1 | KTC 95% | Tốt hơn/kém hơn | R4 so với cấu hình K3 tốt nhất |
|---|---:|---|---:|---:|
| Qasper | +16,8 | [+12,1; +21,4] | 115/27 | -6,4 (R3) |
| ConditionalQA | +3,4 | [+0,1; +6,9] | 45/29 | -4,5 (R3) |
| MLQA-vi | +12,3 | [+8,5; +16,0] | 58/9 | 0 (chính là R4) |

- Vì sao R4: là cấu hình duy nhất hơn R1 ở cả ba bộ. R3 thấp hơn R1 ở MLQA (0,655 so với 0,683). R2 thấp hơn R1 ở Qasper (0,274 so với 0,284) và ConditionalQA (0,800 so với 0,847). R2h thấp hơn R1 ở ConditionalQA (0,840 so với 0,847).
- Đánh đổi: R4 kém R3 ở hai bộ tiếng Anh. ConditionalQA chỉ vừa đủ trên 0.
- Luật đề xuất để đổi, cần khóa trước khi xem kết quả: trên H3, R4 không kém R1 có ý nghĩa ở bộ nào về Context Recall và Token F1, và hơn có ý nghĩa ở ít nhất một bộ.
- Khi đổi: agent cũ giữ cấu hình đã chụp. Metadata chỉ áp dụng cho tài liệu nạp sau đó.

**Bước 2: chưa tự chọn R3 hay R4 theo tài liệu.** Bằng chứng gợi ý BM25 giúp MLQA và hại hai bộ kia, nhưng ngôn ngữ, loại tài liệu và cách đặt câu hỏi thay đổi cùng lúc. Viết luật "tiếng Việt thì bật BM25" từ ba kho là đoán. Muốn làm cần thêm kho tách được các yếu tố, ví dụ một kho tiếng Anh dạng bách khoa và một kho tiếng Việt dạng văn bản quy định.

**Bước 3: `document_scope` vẫn là tùy chọn, chưa đưa vào Automatic.** Nó cộng được với R4 ở Qasper (0,452 lên 0,677 trước cổng, 0,589 sau cổng, thăm dò) và không đổi gì ở hai bộ kia. Còn thiếu: đo trên câu hỏi thật có nêu tên tài liệu, và xử lý việc cổng 0,67 chặn nhầm.

**Không đưa vào P0.4b:** đổi cổng, reranker, E1, E5.

## 10. Mức sẵn sàng cho H3

**Đã sẵn sàng:** runner, preflight, khôi phục cấu hình agent, phát hiện truy hồi lỗi, vector câu hỏi dev, `e2e_test.sh` 124/124 trên mã hiện tại.

**Còn phải làm trước lượt chạy thử:**

1. Commit mã. Dấu vân tay truy hồi đổi theo từng lần sửa mã.
2. Nạp kho K1 của Khoa (tài liệu, đoạn, vector) vào DB của máy chạy, rồi chạy preflight.
3. **Dùng cấu hình LiteLLM không retry riêng cho H3.** Đo bằng máy chủ giả: cấu hình hiện tại gửi một yêu cầu embedding lỗi 500 tới 3 lần, lỗi 429 tới 9 lần, dù yêu cầu đặt `num_retries: 0`. Chưa đo với lượt chat, nhưng cùng cơ chế nên số lượt thật có thể vượt dự toán.
4. Hùng duyệt chi phí, chạy 5 câu dev mỗi bộ, đối chiếu ngữ cảnh với bản offline.

## 11. Giới hạn

- Tất cả là dev. Các con số chọn cấu hình ở đây phải được xác nhận trên test.
- Runner không đọc được biến môi trường thật của tiến trình backend. Người chạy phải đảm bảo khớp.
- Các phép so R4 với R1 là mô tả, chọn sau khi đã xem số K3.
- Nhóm không có đáp án của ConditionalQA chỉ có 14 câu.
- Kiểm giao diện dùng embedding giả, nên chỉ chứng minh luồng chạy đúng, không nói gì về chất lượng.

## 12. Chạy lại

Trong `experiments/rag`. Vector và cache nằm trong `cache/` (không đưa lên Git). Chi phí API của cả P0.5: **7 yêu cầu embedding, 29.040 token, 0,000581 USD** (theo token nhà cung cấp trả về và giá niêm yết), không có lượt sinh văn bản. Phiên bản mã và seed ghi trong `run_info.json` của từng bộ.

```
python retrieval_matrix.py --datasets qasper   # tương tự conditionalqa, mlqa
python retrieval_analysis.py                   # tests.csv, gate.csv
python rerank_pairs.py qasper mlqa
cache/rerank/venv/Scripts/python.exe rerank_score.py mminilm qasper
python rerank_eval.py qasper mlqa
python embed_questions.py                    # chỉ đếm; cần --confirm-cost và LiteLLM chạy bằng litellm-embed-once.yaml
```

Kết quả: [results/retrieval-optimization-20261229](../../../experiments/rag/results/retrieval-optimization-20261229).
