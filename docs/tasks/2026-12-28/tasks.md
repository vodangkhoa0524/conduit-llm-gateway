# Bàn giao RAG cho Khoa · 29/12/2026

> **Cập nhật 03/01/2027.** Hai người đã chốt nhãn DEV. Theo dõi việc mới tại [bảng 03–05/01](../../../task/tasks.md) và [tiêu chí bàn giao trước H3](../2027-01-04/tasks.md). Phần dưới lưu kế hoạch ngày 29/12.

**Khoa phụ trách điều phối RAG từ đây đến H3.** Khoa chọn vấn đề cần giải quyết tiếp theo dựa trên kết quả, đề xuất cách kiểm chứng và chia việc cho hai người. Hùng đang bận, chưa chấm mù. Hùng sẽ nhận từng việc từ Khoa, cùng triển khai và kiểm tra chéo.

**Việc đầu tiên của Khoa là chấm độc lập 108 câu trong `sheet_khoa.csv` do Hùng gửi riêng.** Chưa cần dựng Conduit. Để giữ mù, hãy chốt và gửi lại nhãn trước khi đọc báo cáo, log thực nghiệm hoặc xem cấu hình của từng câu.

## 1. Chấm mù và bàn giao phiếu

Đã chạy xong 540 lượt DEV của Qasper, ConditionalQA và MLQA-vi. Mỗi bộ có 60 câu, mỗi câu chạy 3 cấu hình. **Chưa có Answer Correctness do người chấm, chưa chọn R5, chưa chạy H3 trên TEST.** Không cần chạy lại DEV để chấm.

| Ai | Việc cần làm | Khi nào xong |
|---|---|---|
| Khoa | Mở bản sao `sheet_khoa.csv`, chấm độc lập 36 dòng mỗi bộ. Chỉ điền cột `grade`. | Gửi Hùng `sheet_khoa_da_cham.csv` đủ 108 ID, UTF-8. Ghi chú ca khó trong tệp riêng theo ID. |
| Hùng | Khi rảnh, chấm `sheet.csv` độc lập, có thể chia thành nhiều buổi. Giữ kín phiếu của Khoa đến khi khóa nhãn của mình. | Đủ 540 ID. Lưu bản nhãn gốc của mỗi người trước khi thống nhất. |
| Hùng và Khoa | Tính Cohen’s kappa trên đúng 108 ID chung trước khi thảo luận. Thống nhất các dòng lệch và lưu lý do riêng. | Giữ cả hai bản gốc và một bản đồng thuận. Chỉ sau khi chốt bước 1 mới mở `evidence.csv`. |
| Hùng, Khoa hỗ trợ ca khó | Đọc 432 ngữ cảnh của câu có đáp án. Điền `co` nếu suy ra được đáp án, kể cả bằng chứng tương đương, hoặc `khong` nếu thiếu. | Chốt bước 2 rồi mới mở khóa cấu hình và tính điểm. Không sửa đáp án chuẩn. |

### Quy ước chấm bước 1

- `dung` khi câu trả lời đúng ý và đủ các điều kiện cần thiết. Chấp nhận diễn đạt tương đương.
- `sai` khi trả lời sai, thiếu ý quan trọng, hoặc khẳng định điều chưa có căn cứ. Câu chỉ trả lời một phần và thiếu thông tin quyết định cũng thuộc nhóm này.
- `tu_choi` khi hệ thống nói không đủ thông tin để trả lời. Với câu âm, vẫn ghi `tu_choi` nếu hệ thống từ chối đúng.
- Đọc câu hỏi, đáp án và câu trả lời. Không đoán cấu hình hay dùng AI gán nhãn thay người. Giữ nguyên ID, nội dung, dấu xuống dòng và tên cột. Ca mơ hồ vẫn chọn nhãn theo quy ước rồi ghi riêng để đối chiếu.

Nếu Hùng chưa chấm xong, Khoa có thể chuẩn bị phần Custom, kiểm tra khả năng tái lập hoặc rà soát case study luật. Giữ kín nhận xét về từng câu và thứ hạng cấu hình tới khi cả hai chấm xong.

## 2. Khoa nhận mã và phân công

Mốc mã dùng cho DEV là `e403577` trên nhánh `rag/structured-retrieval`, phát triển từ `0c1ac53` của Khoa. Sau khi chốt phiếu, lấy nhánh từ GitHub và xem [kết quả tổng hợp DEV](../../../experiments/rag/results/dev-e2e-full-20261229/). Đối chiếu thay đổi mới phía Khoa trước khi tích hợp. Kiểm tra trùng migration V18 nếu hai nhánh đều thêm migration.

```bash
git fetch origin rag/structured-retrieval
git log --oneline 0c1ac53..FETCH_HEAD
```

Phiếu đầy đủ và khóa nằm trên máy Hùng tại `experiments/rag/cache/dev-e2e-full-20261229/blind/`. Hùng giữ bản gốc. Không đưa phiếu, khóa, prompt, cache hay DB lên Git. Các lệnh dưới đây chạy trên máy có phiếu, từ `experiments/rag/` với môi trường Python của dự án.

1. Sau khi cả hai chốt nhãn riêng, lưu hai bản trong thư mục chấm dưới tên như sau và kiểm tra đầu ra có `n = 108`.

   ```powershell
   $phieu = "cache/dev-e2e-full-20261229/blind"
   python blind_grading.py kappa --a "$phieu/sheet_hung_goc.csv" --b "$phieu/sheet_khoa_da_cham.csv"
   ```

2. Khi đã thống nhất `sheet.csv` và chấm xong `evidence.csv`, chạy `python blind_grading.py score --dir "$phieu"`. Dùng lại thư mục phiếu ban đầu. Không xuất lại phiếu hoặc đổi ID giữa hai bước.
3. Khoa nhận kết quả tổng hợp từng bộ. Báo cả đủ mẫu và bản loại 15 câu smoke đã xem trước. Ghi rõ Hùng đã thấy một phần kết quả. Áp dụng [đăng ký DEV, mục 4–9](../2026-12-21/dev-e2e-dang-ky.md) cho mẫu đầy đủ.

Khoa gửi Hùng từng việc theo mẫu dưới đây. Hai người cập nhật [log Khoa](../2026-12-21/log-khoa.md) và [log Hùng](../2026-12-21/log-hung.md) sau mỗi đợt.

- **Việc giao Hùng** — [kết quả cần đạt]
- **Căn cứ** — [bộ dữ liệu, nhóm lỗi và số liệu]
- **Cách làm** — [file hoặc module, một thay đổi, đối chứng giữ nguyên]
- **Nghiệm thu** — [test, chỉ số, điều kiện giữ hoặc bỏ, nơi lưu kết quả]
- **Phối hợp** — [Khoa làm phần nào, chi phí dự kiến, thời điểm review]

## 3. Lộ trình Khoa điều phối

### A. Xác định điểm yếu trên DEV

- [ ] Lập 3 bảng riêng. Mỗi cấu hình có 48 câu có đáp án và 12 câu âm. So B với A, C với B trên cùng câu. Chỉ số chính là tỷ lệ người chấm xác nhận trả lời đúng trên 48 câu có đáp án.
- [ ] Theo từng bộ, tách lỗi kỹ thuật, cổng chặn, thiếu bằng chứng, đủ mà từ chối, đủ mà sai hoặc thiếu ý, và trả lời đúng. Báo cả theo nhãn gốc và sau kiểm tra bằng chứng tương đương. Nếu hai nhóm lỗi truy hồi và sinh chênh không quá 3 câu, ghi chưa phân định.
- [ ] Chọn ứng viên theo luật đã khóa. Số câu âm từ chối theo trạng thái hệ thống được thấp hơn R1 tối đa 1/12. Khi số câu đúng chênh tối đa 1, so chi phí trên cùng tập câu đủ dữ liệu theo mục 7c rồi đến p95. Giữ R1 nếu không có ứng viên tốt hơn.

### B. Chỉ cải thiện phần có bằng chứng

| Khi số liệu cho thấy | Khoa đề xuất kiểm tra | Hùng có thể nhận |
|---|---|---|
| Thiếu bằng chứng hoặc cổng chặn | Xác định mất ở bước tìm tài liệu, chọn đoạn, giới hạn ngữ cảnh hay ngưỡng lọc. | Viết phép đo offline, tái hiện lỗi và thử một thay đổi trên DEV. |
| Đủ bằng chứng nhưng từ chối, trả lời thiếu hoặc sai | Phân biệt lỗi ngôn ngữ, quy tắc trả lời và suy luận theo điều kiện. | Kiểm thử prompt, câu âm và chống chèn lệnh nếu sửa cách sinh. |
| Không có lợi ích rõ hoặc chi phí tăng mạnh | Ghi nhận giới hạn, giữ cấu hình đơn giản hơn theo luật. | Kiểm tra chéo và hoàn thiện bảng báo cáo. |

Trước thử nghiệm bổ sung, ghi giả thuyết, mẫu DEV, đối chứng, chỉ số và luật dừng. Ưu tiên offline. Mỗi lần chỉ thay một yếu tố. Khoa có thể đề xuất khóa luôn nếu không có giả thuyết đáng thử. Đợt 540 lượt đã kết thúc, trần cũ không chuyển sang đợt mới. Áp dụng [quy tắc chi phí mục 6](../2026-12-21/tasks.md) và gửi Hùng dự toán trước khi dùng thêm API trả phí.

### C. Hoàn thiện Custom RAG trước H3

- [ ] Từng cấu hình dự kiến đưa vào bảng cuối phải tái tạo được từ UI creator. Kiểm tra lưu, mở lại, nạp tài liệu, thử truy hồi và chat trên cùng cấu hình. Đối chiếu cấu hình thực chạy với runner.
- [ ] Việc độc lập có thể giao ngay cho Hùng là bổ sung `max_chunks` trong [pipeline-editor.tsx](../../../frontend/components/pipeline-editor.tsx). Backend nhận 1–40, mặc định 20. Kiểm tra 5.000 ký tự/20 đoạn và 10.000/40, không tự tăng số đoạn chỉ vì tăng số ký tự. Giữ hành vi agent cũ.
- [ ] Khi thay đổi cách cắt hoặc nội dung embedding, kiểm tra chỉ mục đã nạp lại đúng phiên bản. Ghi rõ biến thể Qasper có tên bài và ConditionalQA có tình huống. Đo các lựa chọn có trong Conduit, ghi riêng các thử nghiệm chỉ chạy offline.

### D. Khóa cấu hình và chạy H3 cuối cùng

- [ ] Khoa đề xuất R5 riêng cho từng bộ và gửi Hùng review. Khóa commit, kho, cấu hình, model, prompt, mẫu và dự toán. Kiểm tra [checklist H3](../2026-12-21/h3-integration-checklist.md), cache, chống retry và cách lưu log trước khi chạy.
- [ ] Chạy TEST giữ lại một lần theo [kế hoạch mục 2–3](../2026-12-21/tasks.md). So chính R5 với R1 bằng Answer Recall. Nếu lỗi hạ tầng, ghi lại và chỉ chạy bù phần thiếu. Không dùng TEST để tinh chỉnh.
- [ ] Xuất riêng bảng Qasper, ConditionalQA và MLQA-vi. Không gộp câu hoặc xếp hạng chung. Giữ [case study Luật Đất đai](../2026-12-21/demo-k4.md) thành phần riêng, có căn cứ và ví dụ kiểm chứng được.

### E. Hoàn thiện Conduit

- [ ] Diễn tập demo creator tạo kho, đổi pipeline, thử lại cùng câu hỏi, chat và kiểm tra nguồn. Hoàn thiện [hướng dẫn chọn cấu hình](../2026-12-21/huong-dan-chon-cau-hinh.md) với chất lượng, p95, USD/câu và giới hạn.
- [ ] Sau H3 mới quyết định preset và Automatic. Automatic hiện dùng R1 cố định. Chỉ đề xuất tự chọn theo đặc điểm kho khi đã kiểm chứng được quy tắc.
