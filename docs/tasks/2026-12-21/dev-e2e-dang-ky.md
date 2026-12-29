# Đánh giá đầu-cuối trên DEV: đăng ký trước

Viết ngày 29/12, **trước khi có bất kỳ câu trả lời nào** của các cấu hình dưới đây. Sửa sau khi đã thấy câu trả lời thì phải ghi rõ là sửa sau.

## 1. Câu hỏi cần trả lời

Nút thắt hiện nay là truy hồi hay sinh câu trả lời, và cấu hình nào làm R5. Không đụng TEST.

## 2. Mẫu (khóa)

- Mỗi bộ 48 câu có đáp án + 12 câu âm, seed 42, chỉ lấy từ dev.
- Tệp: `experiments/rag/dev_e2e_sample.json`, sinh bằng `make_dev_sample.py`.
- SHA-256 (xuống dòng LF): `c802c7d70d93adfcdc501e8f8967537ef0f27dd40c5b0e1b0174d538f509586e`. Runner ghi mã này vào `run_info.json`.
- Smoke: 5 câu mỗi bộ (4 có đáp án, 1 âm), nằm trong 60 câu.

## 3. Cấu hình

| Bộ | A | B | C |
|---|---|---|---|
| Qasper | R1 | R3S = R3 + `document_scope` chặt | R3SL = R3S ở 10.000 ký tự / 40 đoạn |
| ConditionalQA | R1 | R3 | R3L = R3 ở 10.000 / 40 |
| MLQA | R1 | R4 | R4L = R4 ở 10.000 / 40 |

Model trả lời `gpt-4o-mini`, qua `litellm-eval-once.yaml` (không retry, không fallback). Cổng 0,67, gate_only. Các bước dùng LLM phụ (viết lại câu hỏi, trí nhớ) tắt.

Smoke tối đa 45 lượt chat, tính trong tổng 540. Chỉ dùng lại câu trả lời khi mã, kho, cấu hình, câu hỏi và model không đổi và lượt đó không lỗi (khóa cache của runner).

## 4. Chỉ số

- **Chính:** tỷ lệ câu trả lời **đúng** do người chấm trên 48 câu có đáp án của mỗi bộ.
- **Phụ:** Context Recall, Context Precision, Answer Recall, F1, False Refusal, Negative Rejection, chi phí mỗi câu, p95.
- So B với A và C với B, ghép cặp theo câu. Chỉ số nhị phân: McNemar chính xác, hiệu chỉnh Holm trong từng bộ. 48 câu chỉ phát hiện được chênh lệch lớn: đây là phép chẩn đoán, không phải kết quả cuối.

## 5. Nhóm lỗi

Mỗi câu có đáp án một nhóm, gán **theo thứ tự**, gặp nhóm nào trước thì dừng:

1. Lỗi kỹ thuật (lượt không có câu trả lời hợp lệ).
2. Cổng chặn (truy hồi có đoạn nhưng cổng không cho đoạn nào vào ngữ cảnh).
3. Thiếu bằng chứng (ngữ cảnh không đủ để suy ra đáp án).
4. Đủ bằng chứng mà từ chối.
5. Đủ bằng chứng mà sai hoặc thiếu ý.
6. Đúng.

- Câu trả lời đúng dù ngữ cảnh thiếu bằng chứng chuẩn được ghi riêng, không tính là lỗi.
- **Bằng chứng tương đương ngoài nhãn:** người chấm xác nhận một đoạn trong ngữ cảnh đủ để suy ra đáp án thì câu đó coi là đủ bằng chứng. Báo cả hai con số (theo nhãn gốc và sau xác nhận). Không sửa nhãn gốc, không sửa Context Recall.

## 6. Chấm mù

- Trộn thứ tự câu trả lời, giấu tên cấu hình; bảng khóa để ở tệp riêng, chỉ mở sau khi chấm xong.
- Bước 1: chấm câu trả lời với đáp án chuẩn (đúng / sai hoặc thiếu ý / từ chối). Bước 2: mới mở ngữ cảnh để gán nhóm 3-5.
- Khoa chấm lại một phần (ít nhất 20% số câu trả lời) để tính Cohen's kappa. Lệch thì hai người thống nhất, ghi cả nhãn ban đầu.
- Nhãn do AI gợi ý, nếu có, không thay nhãn người.

## 7. Chọn R5

Theo từng bộ:

1. Câu âm là chốt an toàn: một cấu hình chỉ được chọn nếu số câu âm bị từ chối không ít hơn A quá 1 trên 12. (12 câu không đủ để kết luận gì thêm.)
2. Trong các cấu hình qua chốt, chọn tỷ lệ đúng cao nhất.
3. Chênh không quá 1 câu: lấy cấu hình rẻ hơn mỗi câu, rồi p95 thấp hơn.
4. Không cấu hình nào hơn R1: giữ R1.

## 7b. Thay đổi so với tasks.md (29/12, trước khi có câu trả lời thật nào)

| Điểm | Quy tắc cũ trong tasks.md | Quy tắc thống nhất |
|---|---|---|
| Tiêu chí chọn R5 trên DEV | Answer Recall tăng | Answer Correctness do người chấm mù |
| Negative Rejection | Không giảm so với R1 | Không ít hơn A (R1) quá 1 câu trên 12 |
| Ứng viên | Bắt đầu từ Context Recall tốt nhất, thay từng bước | Ba cấu hình ở mục 3, thêm bước thì đăng ký bổ sung |
| Kiểm định chính trên TEST | Answer Recall, R5 so với R1 | **Giữ nguyên** |

Lý do: Answer Recall đếm token trùng với đáp án chuẩn nên câu diễn đạt khác bị tính thiếu, câu dài được lợi (trên dev luật, Context Recall +18,0 điểm mà Answer Recall chỉ +1,5). Để chọn cấu hình trên DEV cần biết câu trả lời có đúng không. Negative Rejection nới 1 câu vì với 12 câu, 1 câu đã là 8,3 điểm và không phân biệt được với nhiễu khi sinh câu trả lời.

## 7c. Bổ sung đăng ký 29/12, sau smoke, trước 495 lượt còn lại

Không đổi chỉ số chính, chốt câu âm, thứ tự chọn R5.

- **USD/câu khi chọn R5** = chat + embedding câu hỏi + gợi ý, như `eval_rag_product.py`. Thiếu một phần thì câu đó không có chi phí, không tính là 0. Các cấu hình đang hòa được so trên **cùng tập câu** có đủ chi phí ở mọi cấu hình đó, ghi n. Tập chung dưới 80% số câu (dưới 48/60) thì ghi **chưa phân xử được bằng chi phí**. Lý do có thể thiếu: token gợi ý của lượt từ chối trong 45 lượt smoke không còn.
- **p95:** nội suy tuyến tính trên thời gian đầu-cuối của các lượt không lỗi, như runner.
- **Context Recall** giữ định nghĩa đã đăng ký (đoạn thực sự vào prompt). 495 lượt mới đối chiếu trực tiếp với prompt đã gửi; 45 lượt smoke chỉ xác minh gián tiếp bằng số token. Lượt nào prompt khác retrieval-test thì báo cả hai số; bước 2 chấm mù dùng đoạn trong prompt. Lượt không xác minh được thì tách riêng, không xếp vào nhóm đủ hay thiếu bằng chứng.

## 8. Kết luận nút thắt

Nhóm lỗi nhiều nhất ở cấu hình được chọn: nhóm 2-3 là truy hồi, nhóm 4-5 là sinh câu trả lời. Hai phía chênh không quá 3 câu thì ghi **chưa phân định**.

## 9. Điều kiện dừng

- Chạm trần lượt hoặc trần tiền đã duyệt: dừng trước khi gửi, sổ chi phí lưu cùng cache.
- 3 lỗi liên tiếp, sai model, hoặc câu trả lời không nhận ngữ cảnh dù truy hồi có đoạn: dừng.
