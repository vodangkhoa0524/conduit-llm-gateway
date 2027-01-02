# Conduit RAG · Bảng công việc 03–05/01/2027

**Hạn 22:00 thứ Ba 05/01/2027, giờ Việt Nam (UTC+7).** Bàn giao bản Custom RAG đã kiểm tra, quyết định R5 cho từng bộ và hồ sơ sẵn sàng chạy H3 Final. Đợt này chỉ dùng DEV. H3 trên TEST có lịch chạy và phê duyệt chi phí riêng sau khi khóa.

**Bắt đầu ngay** — Hùng nhận R01 và U01. Khoa nhận G01. Hai người đồng bộ S01 trước khi dùng chung mã và mẫu. [Tiêu chí kỹ thuật, luật dừng và hồ sơ bàn giao](../docs/tasks/2027-01-04/tasks.md).

## Cách cập nhật

- Một dòng là một việc. Giờ trong bảng là hạn bàn giao dự kiến, có thể bắt đầu sớm ngay khi đủ đầu vào. Khoa điều phối thí nghiệm, Hùng điều phối tích hợp. Người đứng đầu mỗi dòng chịu trách nhiệm cập nhật.
- Đổi cột trạng thái giữa **Sẵn**, **Đang làm**, **Chờ**, **Kẹt**, **Xong**, **Bỏ**. Ghi giờ thực và link kết quả, mã commit hoặc lý do kẹt/bỏ vào cột cuối. Đánh dấu Xong sau khi kiểm đầu ra. Khi kẹt ghi rõ ai xử lý và lần kiểm tiếp theo.
- Cột **Cần** liệt kê tất cả đầu vào bắt buộc. Dấu * sau mã cho phép đi tiếp nếu nhánh đó đã ghi Bỏ và công bố cấu hình dự phòng. Nhánh tùy chọn phải có quyết định làm hoặc bỏ trước hạn. Không dùng kết quả chạy dở để chọn cấu hình.
- Sau mỗi phiên AI, cập nhật dòng đang làm và nhật ký bên dưới. Chỉ dẫn tới số tổng hợp trong Git. Phiếu, khóa chấm, prompt, cache và thông tin đăng nhập giữ riêng.

## 03/01 · Khóa cách đo, chạy A, chọn thử nghiệm truy hồi

| ID | Hạn | Chủ trì | Cần | Việc và đầu ra bàn giao | Trạng thái | Giờ thực · bằng chứng |
|---|---|---|---|---|---|---|
| S01 | 08:30 | Khoa + Hùng | — | Đối chiếu phiên bản hai máy, chia file phụ trách, xác nhận Khoa đã có runner, mẫu và nhãn cần thiết. Ghi SHA và người duy nhất gửi từng đợt API. | Sẵn | — |
| R01 | 10:00 | Hùng | — | Kiểm cache và tái lập R4 MLQA, R3S/R3SL Qasper luật chặt. Giao bảng baseline, số câu khớp và danh sách thiếu vector/điểm. | Sẵn | — |
| G01 | 10:00 | Khoa | — | Sửa dự thảo A/B/C, tách quyết định theo bộ, ghi 30 câu trùng A/B, quy tắc STATUS, lỗi và chi phí. Giao bản để Hùng soát. | Sẵn | — |
| S02 | 11:00 | Khoa + Hùng | S01, G01, R01 | Khóa đăng ký bổ sung, mã mẫu, B0, đối chứng rerank, tiêu chí giữ/bỏ, cỡ mẫu chấm và khóa cache. Chốt ai chấm từng phần. | Chờ | — |
| U01 | 13:00 | Hùng | — | Thêm ô max_chunks, kiểm mặc định 20, biên 1–40, lưu/mở lại, agent cũ. Giao bản UI và test 5k/20, 10k/20, 10k/40. | Sẵn | — |
| G02 | 14:00 | Khoa | S01, S02 | Hoàn thiện runner gửi thật, chạy nhà cung cấp giả, kiểm không retry/fallback và chạy tiếp không gửi trùng. Giao log test, count A và xin duyệt A. | Chờ | — |
| R02 | 16:30 | Hùng | S02 | Đo BGE top 50 trên MLQA R4 và Qasper R3S/R3SL. Giao bảng trước/sau cổng, câu thắng/thua, p95, VRAM và phần thiếu. | Chờ | — |
| G03 | 18:00 | Khoa | G02, duyệt A | Smoke trong hạn mức rồi đo 67 câu âm Qasper. Giao hai bảng 67 và 79, kết luận R3S hay R3SL và chi phí thật. | Chờ | — |
| R03 | 19:30 | Hùng | R02 | Nếu có dư địa, so 20/50/100 cùng ngân sách và chọn tối đa một ứng viên mỗi bộ. Giao cấu hình C1 hoặc lý do giữ nguyên. | Chờ | — |
| S03 | 21:00 | Khoa + Hùng | S02, G03*, R03* | Chốt cấu hình Qasper cho B, C1 ưu tiên MLQA, hash đối chứng dùng chung, count B và C1 tách riêng. Chỉ định Khoa chạy B0 một lần, ghi từng yêu cầu duyệt. | Chờ | — |

Nếu A chưa đủ dữ liệu lúc 21:00, dùng R3S cho vòng này. Nếu reranking thiếu bằng chứng, dùng truy hồi cũ. Giữ cố định các lựa chọn này khi B bắt đầu.

## 04/01 · Đo đầu-cuối và chấm mù

| ID | Hạn | Chủ trì | Cần | Việc và đầu ra bàn giao | Trạng thái | Giờ thực · bằng chứng |
|---|---|---|---|---|---|---|
| B00 | 08:30 | Khoa | S03, G02, duyệt B0 | Smoke trong hạn mức, chạy B0 trước, ưu tiên MLQA. Giao Hùng danh sách ID, mã băm và log đối chứng đã kiểm, giữ kín câu trả lời. Tính lượt này trong B. | Chờ | — |
| G04 | 10:30 | Khoa | B00, duyệt B | Hoàn tất smoke 5 câu/model rồi chạy B1/B2 trên ngữ cảnh B0 cố định. Giao phiếu ẩn nhánh, số lỗi, token và log chi phí theo bộ. | Chờ | — |
| R04 | 11:30 | Hùng | B00, R03, duyệt C1 | Nếu chọn được reranker, chạy C1 với generation B0 trên cùng ID, kiểm đối chứng khớp, xuất phiếu riêng. Hùng không gửi lại B0. | Chờ | — |
| U02 | 13:00 | Hùng | R03, U01 | Chỉ khi có ứng viên, làm bản tích hợp thử tắt mặc định. Kiểm thứ tự đoạn, ngưỡng cosine, giới hạn, timeout và quyền truy cập tài liệu. | Chờ | — |
| D01 | 13:00 | Khoa | S01 | Rà 14 ca lệch STATUS và 16 câu ConditionalQA có điều kiện. Giao phụ lục riêng, tình trạng phiếu gốc 108 ID và ví dụ lỗi. Có thể làm từ 03/01. | Chờ | — |
| D02 | 17:30 | Hùng + Khoa | B00, G04*, R04* | Hoàn thành phiếu B và C1 nếu có. Khóa hai bản độc lập, kiểm ID và tính kappa trước thảo luận, sau đó chốt bản đồng thuận. | Chờ | — |
| D03 | 19:00 | Khoa + Hùng | D02, D01 | Tính McNemar–Holm, câu âm, p95 và USD/câu riêng từng bộ. Giao quyết định B0/B1/B2 và giữ/bỏ C1. | Chờ | — |
| S04 | 20:00 | Khoa + Hùng | S03, D03* | Khóa nhánh cần chạy ngày 05, count hồi quy C, C3 và smoke sản phẩm riêng. Ghi nhánh bỏ và dự phòng, xin duyệt từng đợt cần tiền. | Chờ | — |
| U03 | 22:00 | Hùng | U01, U02*, S04 | Giao bản Custom RAG ứng viên và test bật/tắt. Nếu thiếu tích hợp hoặc test, tắt reranking và loại khỏi cấu hình H3. | Chờ | — |

Nếu không kịp chấm đủ, lưu phiếu và giữ B0 cùng cấu hình truy hồi đã xác nhận. Không đổi tiêu chí giữa chừng. Nếu B không chạy, có thể chấm C1 riêng khi có đối chứng B0 hợp lệ theo S02.

## 05/01 · Kiểm tra kết hợp, khóa sản phẩm và bàn giao

| ID | Hạn | Chủ trì | Cần | Việc và đầu ra bàn giao | Trạng thái | Giờ thực · bằng chứng |
|---|---|---|---|---|---|---|
| G05 | 10:30 | Khoa | S04, duyệt C | Khi generation đổi, kiểm ConditionalQA, chống chèn lệnh và DEV luật. Giao so sánh với B0, quyết định giữ hoặc quay lại B0. | Chờ | — |
| R05 | 11:30 | Hùng + Khoa | S04, U03, duyệt C3 | Khi cả hai nhánh thắng trên cùng bộ, chạy, chấm mù và so C3 với C0/C1/C2. Giao bảng tác động từng thay đổi và tổ hợp. | Chờ | — |
| F01 | 12:00 | Khoa + Hùng | S04, U03, G05*, R05* | **Dừng tối ưu.** Chốt một R5 mỗi bộ, model và prompt chung, phương án lùi. Ghi lý do chọn, phần chưa đủ bằng chứng và test cần chạy lại. | Chờ | — |
| F02 | 15:00 | Hùng | F01 | Kiểm từ UI creator tới chat buyer trên đúng bản chốt. Giao ma trận UI ↔ runner cho 3 bộ, log test các module thay đổi, E2E và ví dụ nguồn. | Chờ | — |
| F03 | 16:00 | Khoa | F01 | Giao manifest phiên bản, hash kho, preflight, count smoke DEV, dự toán H3 theo số mẫu đã đăng ký và số dư. Đánh dấu từng khoản đã/chưa duyệt. | Chờ | — |
| F04 | 18:30 | Hùng + Khoa | F02, F03, duyệt smoke nếu phát sinh phí | Kiểm 5 câu DEV mỗi bộ trên bản cuối. Giao đối soát prompt, ngữ cảnh, nguồn, token, p95, chi phí, chạy tiếp và phục hồi cấu hình. | Chờ | — |
| F05 | 20:30 | Khoa + Hùng | F04 | Hai người kiểm chéo hồ sơ H3. Giao ba bảng DEV, danh sách cấu hình, script tái lập, dự toán và kịch bản demo luật 3–5 ví dụ. | Chờ | — |
| F06 | **22:00** | Khoa + Hùng | Mọi trạng thái kể cả Kẹt | Ghi **Sẵn sàng H3** nếu F01–F05 đạt hoặc **Chưa sẵn sàng** kèm lỗi, người xử lý và lần kiểm lại. Gửi nhau đường dẫn bàn giao. | Chờ | — |

Từ 20:30 đến 22:00 dành cho kiểm lại và bàn giao. Nếu thay mã sau F01, cập nhật SHA và chạy lại các phép kiểm bị ảnh hưởng. Thiếu phê duyệt, thiếu bằng chứng hoặc có lỗi bắt buộc thì báo rõ ở F06.

## Nhật ký bàn giao

Thêm dòng khi chuyển người phụ trách, thay đổi phạm vi hoặc có quyết định giữ/bỏ. Ghi số lượt và trần đã duyệt riêng từng đợt trong [sổ chi phí](../docs/tasks/2027-01-04/tasks.md#chi-phi).

| Ngày giờ | ID | Người giao → nhận | Đầu ra, SHA hoặc đường dẫn | Quyết định và việc mở tiếp |
|---|---|---|---|---|
| 03/01 đầu ngày | Mốc cũ | Hùng → Khoa | [540 lượt DEV](../experiments/rag/results/dev-e2e-full-20261229/README.md), nhãn đồng thuận 02/01 nằm trong cache | R3S / R3L / R4 theo thứ tự Qasper / ConditionalQA / MLQA. Mở S01, R01, G01, U01. |
| 03/01 21:00 | S03 | — | — | — |
| 04/01 20:00 | S04 | — | — | — |
| 05/01 12:00 | F01 | — | — | — |
| 05/01 22:00 | F06 | — | — | — |
