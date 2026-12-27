## luat-dat-dai

| Cấu hình | Context Recall | Context Precision | F1 | Answer Recall | Faithfulness (n) | False Refusal | Negative Rejection | p95 (s) | USD/câu | Lỗi |
|---|---|---|---|---|---|---|---|---|---|---|
| R0 | 48.0% | 16.3% | 0.382 | 57.4% | chưa đo | 32.6% | 100.0% | 5.77 | 0.000671 | 0 |
| R1 | 69.3% | 9.6% | 0.447 | 67.9% | chưa đo | 18.6% | 100.0% | 5.41 | 0.000689 | 0 |
| R2 | chưa đo | chưa đo | chưa đo | chưa đo | chưa đo | chưa đo | chưa đo | chưa đo | chưa đo | - |
| R3 | 70.3% | 8.9% | 0.423 | 64.0% | chưa đo | 18.6% | 100.0% | 5.30 | 0.000682 | 0 |
| R4 | chưa đo | chưa đo | chưa đo | chưa đo | chưa đo | chưa đo | chưa đo | chưa đo | chưa đo | - |
| R5 | chưa đo | chưa đo | chưa đo | chưa đo | chưa đo | chưa đo | chưa đo | chưa đo | chưa đo | - |

- Context Recall/Precision tính trên đoạn thực sự vào prompt (sau cổng). USD/câu là usage_logs của câu trả lời, chưa gồm embedding, gợi ý khi từ chối và rewrite.

## Phân tích phụ (heuristic, không dùng để chọn cấu hình, không kết luận bịa)

| Bộ | Cấu hình | Có đáp án | n | STATUS từ chối | Nội dung từ chối | Lệch STATUS/nội dung | Đúng bài @1 | Đúng bài @5 | Thiếu bằng chứng chuẩn | Đủ bằng chứng mà từ chối | Nghi không căn cứ | Thứ hạng bằng chứng (trung vị) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| luat-dat-dai | R0 | có | 43 | 32.6% | 41.9% | 9.3% | 100.0% | 100.0% | 39.5% | 4.7% | 9.3% | 2 |
| luat-dat-dai | R0 | không | 7 | 100.0% | 100.0% | 0.0% | 100.0% | 100.0% | - | - | 0.0% | - |
| luat-dat-dai | R1 | có | 43 | 18.6% | 23.3% | 14.0% | 100.0% | 100.0% | 11.6% | 4.7% | 7.0% | 1 |
| luat-dat-dai | R1 | không | 7 | 100.0% | 100.0% | 0.0% | 100.0% | 100.0% | - | - | 0.0% | - |
| luat-dat-dai | R3 | có | 43 | 18.6% | 18.6% | 9.3% | 100.0% | 100.0% | 14.0% | 2.3% | 4.7% | 2 |
| luat-dat-dai | R3 | không | 7 | 100.0% | 100.0% | 0.0% | 100.0% | 100.0% | - | - | 0.0% | - |
