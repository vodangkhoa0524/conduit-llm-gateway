## luat-dat-dai

| Cấu hình | Context Recall | Context Precision | F1 | Answer Recall | Faithfulness (n) | False Refusal | Negative Rejection | p95 (s) | USD/câu | Lỗi |
|---|---|---|---|---|---|---|---|---|---|---|
| R0 | 60.0% | 20.0% | 0.445 | 49.9% | chưa đo | 40.0% | chưa đo | 5.58 | 0.000657 | 0 |
| R1 | 80.0% | 7.4% | 0.620 | 72.6% | chưa đo | 0.0% | chưa đo | 3.86 | 0.000689 | 0 |
| R2 | chưa đo | chưa đo | chưa đo | chưa đo | chưa đo | chưa đo | chưa đo | chưa đo | chưa đo | - |
| R3 | 80.0% | 6.5% | 0.538 | 59.6% | chưa đo | 20.0% | chưa đo | 4.84 | 0.000644 | 0 |
| R4 | chưa đo | chưa đo | chưa đo | chưa đo | chưa đo | chưa đo | chưa đo | chưa đo | chưa đo | - |
| R5 | chưa đo | chưa đo | chưa đo | chưa đo | chưa đo | chưa đo | chưa đo | chưa đo | chưa đo | - |

- Context Recall/Precision tính trên đoạn thực sự vào prompt (sau cổng). USD/câu là usage_logs của câu trả lời, chưa gồm embedding, gợi ý khi từ chối và rewrite.

## Phân tích phụ (heuristic, không dùng để chọn cấu hình, không kết luận bịa)

| Bộ | Cấu hình | Có đáp án | n | STATUS từ chối | Nội dung từ chối | Lệch STATUS/nội dung | Đúng bài @1 | Đúng bài @5 | Thiếu bằng chứng chuẩn | Đủ bằng chứng mà từ chối | Nghi không căn cứ | Thứ hạng bằng chứng (trung vị) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| luat-dat-dai | R0 | có | 5 | 40.0% | 40.0% | 0.0% | 100.0% | 100.0% | 40.0% | 0.0% | 0.0% | 3 |
| luat-dat-dai | R1 | có | 5 | 0.0% | 20.0% | 20.0% | 100.0% | 100.0% | 20.0% | 0.0% | 0.0% | 2 |
| luat-dat-dai | R3 | có | 5 | 20.0% | 20.0% | 0.0% | 100.0% | 100.0% | 20.0% | 0.0% | 0.0% | 1 |
