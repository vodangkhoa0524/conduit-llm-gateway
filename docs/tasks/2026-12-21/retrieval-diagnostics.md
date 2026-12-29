# P0.5: chẩn đoán và cải thiện truy hồi (DEV)

> **Đợt đo đầu, 28/12. Kết luận mới nhất ở [retrieval-optimization.md](retrieval-optimization.md).** Đã sửa sau kiểm tra độc lập:
> - Câu "469/479 khớp tên" là sai: cả 479 câu khớp đúng bài. 10 câu bị bỏ do script cắt khoảng trắng cuối câu nên trượt khóa cache.
> - Nhãn `CHUNK_BOUNDARY` đã bỏ. "Thêm đoạn kề thì đủ" chỉ là dấu hiệu, không chứng minh nguyên nhân là biên cắt.
> - Không cần embedding lại kho. Vector kho đã có đủ từ bản Khoa xuất; 814 câu hỏi dev còn thiếu đã bổ sung ngày 29/12.

Runner: [retrieval_diagnostics.py](../../../experiments/rag/retrieval_diagnostics.py) (đo từng bước), [retrieval_experiments.py](../../../experiments/rag/retrieval_experiments.py) (so kỹ thuật). Cả hai không có mã gọi mạng. Chỉ dùng dev, báo riêng từng bộ.

## 1. Đăng ký trước khi chạy (28/12)

Đã biết trước khi đăng ký: bảng chẩn đoán ở mục 2 (gồm kết quả cận trên Qasper khi biết trước tài liệu đúng). Chưa xem: mọi số của E1, E3, E5 dưới đây.

| Mã | Thay đổi so với E0 | Giả thuyết |
|---|---|---|
| E1a | Thêm đoạn liền kề (+-1, cùng tài liệu, cùng mục) cho 3 đoạn đầu, trong cùng ngân sách 5.000 | Cứu các câu CHUNK_BOUNDARY |
| E1b | Như E1a nhưng cho mọi đoạn | Như trên, đánh đổi nhiều đoạn chính hơn |
| E3 | Câu hỏi chứa NGUYÊN VĂN tên của đúng một tài liệu trong kho: chỉ tìm trong tài liệu đó, bằng phần câu hỏi còn lại. Không khớp thì như E0. Không đọc nhãn tài liệu đúng | Tên bài trong câu hỏi làm lệch thứ hạng trong bài |
| E5 | Đoạn làm vượt ngân sách thì bỏ qua và xét đoạn kế, thay vì dừng; bỏ đoạn trùng nguyên văn | Cứu các câu CONTEXT_BUDGET_EXCEEDED |

- E0 là cấu hình chạy được offline: MLQA R2, Qasper R1. E3 chỉ có nghĩa ở Qasper (MLQA không ghép tên bài). Với Qasper, E1/E5 đo trên nền E3 vì vector câu hỏi ghép tên bài chưa có.
- Chỉ số chính: Context Recall (định nghĩa K3), trước cổng. Phụ: Precision, Evidence Coverage, số câu tốt lên/xấu đi, câu bị cổng chặn.
- Giữ một kỹ thuật khi KTC 95% (bootstrap cặp theo câu) của chênh lệch Context Recall nằm hoàn toàn trên 0 sau hiệu chỉnh Holm trong từng bộ.

## 2. Runner có khớp K3 không, và dữ liệu nào đã dùng

- Truy hồi offline dùng cosine chính xác thay HNSW. Trên MLQA dev (400 câu có đáp án), Context Recall trùng K3 theo từng câu ở 99,3% (R0), 98,8% (R1), 99,0% (R2). Trung bình: 0,513/0,510; 0,695/0,683; 0,808/0,803 (offline/K3).
- Kho MLQA offline có 219/243 bài, thiếu 24 bài nhiễu chưa có vector, nên số offline hơi cao hơn K3. 50 câu âm MLQA chưa có vector nên chưa đo cổng trên câu âm.
- ConditionalQA **chưa đo**: câu hỏi K1 có thêm tình huống, chưa có vector.
- Dữ liệu K1 dựng lại trên máy Hùng, SHA-256 của docs và câu hỏi dev trùng log Khoa ở cả ba bộ.
- API: 0 lượt, 0 USD.

**Lỗi tái lập:** chạy `prepare_k1.py` ở HEAD cho MLQA khác K1 (233 bài thay vì 243, tập test khác). Script loại câu "đã dùng" theo file kết quả đã commit, và số này tăng từ 1.950 lên 2.146 qid. Phải chạy ở commit `92d4337`. **Không dựng lại K1 ở HEAD trước H3**, nếu không tập test MLQA sẽ khác tập đã đăng ký.

## 3. Bằng chứng mất ở đâu

### MLQA (dev, 400 câu có đáp án)

| Cấu hình | Recall@5 | @10 | @20 | @50 | @100 | Context Recall | Precision | Đúng tài liệu hạng 1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| R0 | 0,510 | 0,610 | 0,683 | 0,755 | 0,808 | 0,513 | 0,104 | 0,520 |
| R1 | 0,603 | 0,670 | 0,733 | 0,803 | 0,833 | 0,695 | 0,053 | 0,600 |
| R2 | 0,720 | 0,793 | 0,840 | 0,893 | 0,910 | 0,808 | 0,064 | 0,683 |

Nơi mất bằng chứng (đo lại trên đủ 243 bài): xem mục 3 của [retrieval-optimization.md](retrieval-optimization.md). Bảng nguyên nhân cũ ở đây đã bỏ vì gán nhầm dấu hiệu thành nguyên nhân.

### Qasper (dev, 400 câu có đáp án): tên bài trong câu hỏi làm lệch thứ hạng

Giao thức K3 ghép tên bài vào câu hỏi. Tên bài giúp tìm đúng bài (R3: 400/400 ở hạng 1, 99,7% đoạn thuộc đúng bài), nhưng cùng vector đó lại xếp hạng các đoạn **trong** bài.

| Cách truy hồi | Context Recall |
|---|---:|
| K3 R1 (tên bài + câu hỏi, toàn kho) | 0,284 |
| K3 R3 (như trên, có tiền tố metadata) | 0,516 |
| Cận trên: biết trước bài đúng, chỉ dùng câu hỏi gốc, kho R1 | 0,685 |

Ở cận trên này, Recall@20 là 0,776, @50 là 0,958, @100 là 0,997: khi đã đúng bài, phần mất còn lại chủ yếu do thứ hạng.

## 4. So kỹ thuật (theo đăng ký ở mục 1)

| Bộ | So sánh | Context Recall | Chênh, KTC 95% | p Holm | Tốt lên/xấu đi | Precision | Quyết định |
|---|---|---|---|---:|---|---|---|
| Qasper | **E3** với K3 R3 | 0,685 / 0,516 | +0,168 [+0,125; +0,214] | 0,001 | 106/28 | 0,103 / 0,068 | **Đạt luật giữ** |
| Qasper | E3 với K3 R1 | 0,685 / 0,284 | +0,400 [+0,350; +0,451] | 0,001 | 206/15 | 0,103 / 0,042 | Đạt luật giữ |
| Qasper | E1a với E3 | 0,707 / 0,685 | +0,023 [-0,007; +0,053] | 0,35 | 36/27 | 0,107 / 0,103 | Chưa đủ bằng chứng |
| Qasper | E1b với E3 | 0,715 / 0,685 | +0,031 [-0,008; +0,070] | 0,35 | 62/43 | 0,111 / 0,103 | Chưa đủ bằng chứng |
| Qasper | E5 với E3 | 0,686 / 0,685 | +0,001 [0,000; +0,003] | 0,35 | 2/0 | 0,088 / 0,103 | Bỏ |
| MLQA | E1a với R2 | 0,813 / 0,808 | +0,005 [-0,018; +0,028] | 1,00 | 12/10 | 0,063 / 0,064 | Bỏ |
| MLQA | E1b với R2 | 0,778 / 0,808 | -0,030 [-0,063; +0,003] | 0,22 | 15/27 | 0,059 / 0,064 | Bỏ |
| MLQA | E5 với R2 | 0,810 / 0,808 | +0,003 [0,000; +0,008] | 1,00 | 1/0 | 0,059 / 0,064 | Bỏ |

Giới hạn khi đọc E3:

- E3 không đọc nhãn tài liệu đúng: nó tìm tên bài trong câu hỏi. Cả 479 câu khớp đúng bài; bảng tính trên đủ 400 câu có đáp án. Bảng MLQA vẫn là kho 219 bài của đợt đầu.
- Kết quả đại diện cho tình huống người dùng **nêu rõ hoặc chọn tài liệu**. Với câu không nêu tên tài liệu (MLQA), E3 không làm gì.
- E3 đổi cách hiểu câu hỏi ở giao thức Qasper, nên phải là cấu hình mới, không ghi đè R0-R5.
- Mới có số truy hồi, chưa biết câu trả lời có tốt lên không.
- E3 chặn nhầm 15 câu có đáp án ở cổng 0,67. Ngưỡng này hiệu chỉnh cho câu hỏi khác, cần xem lại nếu dùng E3.

## 5. Kết luận

Chuyển sang [retrieval-optimization.md](retrieval-optimization.md) mục 8.
