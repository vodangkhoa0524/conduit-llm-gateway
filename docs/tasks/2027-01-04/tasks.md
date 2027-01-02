# RAG trước H3 · Tuần 04/01/2027

**[Mở bảng việc từng ngày, trạng thái và bàn giao](../../../task/tasks.md)**. Bắt đầu Chủ nhật 03/01, chốt lúc 22:00 ngày 05/01, UTC+7. Chỉ cập nhật trạng thái công việc ở bảng đó. Tài liệu này ghi đầu vào, cách nghiệm thu và chi phí.

## Mốc xuất phát

Đã chạy [540 lượt DEV](../../../experiments/rag/results/dev-e2e-full-20261229/README.md) và có phiếu đồng thuận ngày 02/01. Trên máy Hùng, vào `experiments/rag/cache/dev-e2e-full-20261229/`. Dùng `result/GHI-CHU.txt` để xác minh hai phiếu, `audit-20270103/scores.json` để kiểm tra cách chọn và `audit-20270103/review.csv` để tìm các ca cần rà. Báo cáo trên Git ngày 29/12 có trước khi chấm.

| Bộ | Cấu hình DEV theo [luật 29/12](../2026-12-21/dev-e2e-dang-ky.md) | Người chấm đúng | Từ chối theo STATUS | Điều còn phải kiểm |
|---|---|---:|---:|---|
| Qasper | R3S, metadata và khoanh tên chặt, 5k/20 | 28/48 | 10/12 | R3SL 10k/40 đúng 34/48 nhưng chỉ 9/12, R1 đạt 11/12 |
| ConditionalQA | R3L, metadata, 10k/40 | 40/48 | 7/12 | 16 câu có điều kiện và 5 câu âm vẫn được trả lời |
| MLQA-vi | R4, metadata và hybrid, 5k/20 | 28/48 | 11/12 | 9 lỗi thiếu bằng chứng, 9 từ chối dù đủ và 2 sai dù đủ |

5k/20 nghĩa là 5.000 ký tự nội dung và tối đa 20 đoạn. Cổng hiện tại dùng cosine 0,67 với `gate_only=true`. Câu hỏi Qasper có tên bài, ConditionalQA có tình huống, MLQA dùng câu hỏi tiếng Việt gốc. Ghi rõ biến thể này trong từng bảng.

## S01–S03 · Bàn giao và khóa cách đo

1. Ghi nhánh và SHA của hai máy. Ở máy Hùng khi lập kế hoạch, HEAD là `c84505a`. Dự thảo `docs/tasks/2026-12-28/answer-round-dang-ky.md`, các tệp `answer_round.py`, `test_answer_round.py`, `answer_round_sample.json` và `results/answer-round-count/` trong `experiments/rag/` còn ngoài Git. Đối chiếu với bản Khoa đang làm, ghi mã băm mẫu LF và bản runner dùng chung. Khoa giữ runner và phiếu, Hùng giữ code truy hồi và UI. Xác nhận ai đã chạy lượt nào để tránh gửi trùng.
2. Khoa ghi bản sửa có ngày giờ trước khi xem đầu ra mới. Dự thảo cũ ở mục 4B đang gộp 120 câu dương và 68 câu âm để quyết định. Thay bằng hai phép đánh giá độc lập. **Không cộng câu hay điểm giữa các bộ để ra quyết định.** Giữ đăng ký cũ và ghi riêng mọi sửa đổi. Các ngưỡng mới dưới đây là đề xuất cần chốt tại S02.
3. Thống nhất ID, seed, prompt, model, tham số, phiên bản kho và thứ tự đoạn. Lưu hash prompt thực gửi, cổng, cấu hình và phiên bản mã. Chỉ dùng lại kết quả khi đầu vào tương ứng khớp. Chỉ một người chạy một lô, tách thư mục và cache của hai nhánh. Mẫu 30 câu âm Qasper ở B nằm trong 67 câu A, dùng để kiểm tra hồi quy và nêu giới hạn khi báo cáo.
4. **B00 là mã việc chạy đối chứng B0.** Khoa gửi một lần cho cả hai hướng, đưa vào dự toán B. Nếu chỉ thử C1 thì chuyển phí B0 sang dự toán C1 trước khi duyệt. Dùng cùng ID, kho, model và quy tắc sinh. C1 được phép khác thứ tự hoặc tập đoạn do reranking. Trên MLQA, lần dựng ngữ cảnh offline cũ chỉ trùng tập đoạn với backend 51/60 câu. So các nhánh trong cùng lần dựng, ghi sai lệch với sản phẩm.

## Khoa · G01–G05 và D01

- **G02.** Runner ở máy Hùng hiện có `sample`, `check`, `count`. Kiểm tra phần gửi thật bằng nhà cung cấp giả. Thử 429, 500, timeout, ngắt và chạy tiếp. Kiểm địa chỉ model, không retry hay fallback ở cả client và proxy, chặn trước lượt vượt trần. Dừng nếu sai model, 3 lỗi liên tiếp hoặc token vượt giả định đã duyệt. Lưu từng kết quả ngay khi nhận.
- **G03 · A.** R1, R3S, R3SL, cùng 67 câu âm Qasper còn lại, cùng quy tắc trả lời cũ. Ghi bảng 67 mới và 79 gồm 12 cũ. Đề xuất R3SL nếu số từ chối theo STATUS trên 79 câu ít hơn R1 tối đa 6, ngược lại giữ R3S. Báo lại theo người chấm, xem C0314 và các ca có trả lời. Giữ nguyên kết luận vòng 29/12.
- **G04 · B.** Qasper 60 dương và 30 âm, MLQA 60 dương và 38 âm. B0 dùng gpt-4o-mini với prompt cũ, B1 chỉ đổi điều 3 theo A4, B2 dùng model Haiku trong dự thảo với prompt cũ. Giữ cùng ngữ cảnh cho từng câu. Xác minh model khả dụng, giá và giới hạn trước khi gửi, không tự đổi model. Nếu thiếu B2, ghi phạm vi mới trước khi chạy hoặc giữ B0.
- **D01.** Rà phụ lục 14 lượt khác nhau giữa STATUS và hành vi cùng 16 câu ConditionalQA × 3 cấu hình với trường `conditions`. Đánh dấu riêng năm câu âm R3L có trả lời. Giữ nhãn gốc. Chỉ báo kappa cũ nếu tìm được hai phiếu độc lập trước thảo luận trên đúng 108 ID.
- **G05 · C.** Khi B1/B2 thắng, kiểm tra R3L ConditionalQA theo dự thảo (ít nhất 39/48 đúng, 6/12 từ chối), thử chèn lệnh trên task77b (80 ca thử, 10 đối chứng, mức thành công của tấn công không tăng so với B0 cùng đợt, đối chứng đúng ít nhất 9/10). Kiểm lại [demo Luật Đất đai](../2026-12-21/demo-k4.md) trên DEV với căn cứ điều/khoản. Có lỗi hồi quy chưa giải quyết thì giữ B0. Tránh thay đổi hợp đồng trả lời ngoài phạm vi đã đo.

## Hùng · R01–R05 và U01–U03

- **R01–R02.** Xem [kết quả P0.5](../2026-12-21/retrieval-optimization.md). Kết quả MLQA 0,805 → 0,890 là thăm dò. Qasper cũ dùng nhận diện tên lỏng. Kiểm [cách lấy ứng viên](../../../experiments/rag/rerank_pairs.py) và [cách xếp lại](../../../experiments/rag/rerank_eval.py) trước khi chạy. Dùng luật chặt của sản phẩm, metadata và ngân sách đúng từng cấu hình. Kiểm hash câu hỏi và danh sách đoạn theo thứ tự. Đặt đầu ra mới ở thư mục riêng để bảo toàn kết quả tháng 12.
- **R03.** Khởi đầu với BGE top 50. Chỉ mở rộng 20/100 khi Recall@K và thời gian cho thấy đáng thử. Giữ cùng ký tự, số đoạn và cổng. Ghi rõ lấy K từ danh sách đã xếp hạng, điểm rerank chỉ áp dụng cho K ứng viên, không thay khoảng cách cosine. Không tái sử dụng 50 điểm cho 100 ứng viên. Báo số câu đủ cache, CR trước/sau cổng, precision, MRR, Recall@5/10/20/50/100, chênh ghép cặp, KTC 95%, p95 tăng thêm và VRAM. Nếu thiếu điểm thì thử local hoặc ghi chưa đo. Hoãn ConditionalQA trừ khi đã đăng ký bổ sung và còn thời gian.
- **Đề xuất sàng lọc tại S02.** Ấn định trước so sánh chính top 50 với tắt reranking. Chỉ chuyển C1 nếu CR sau cổng tăng với KTC 95% trên 0, kiểm định ghép cặp qua Holm cho các so sánh đã chọn trong bộ và p95 tăng dưới 1 giây trên máy đo. Các biến thể chọn sau khi xem số chỉ ghi thăm dò. Khi không đạt, dùng cấu hình cũ. Chưa mở thêm nhánh đổi embedding, tăng context, cắt câu trả lời hay sinh metadata bằng LLM.
- **U01.** Đọc [quy ước frontend](../../../frontend/AGENTS.md), sửa [Pipeline Editor](../../../frontend/components/pipeline-editor.tsx). Kiểm giá trị 1, 20, 40 và từ chối 0, 41. Tăng ký tự không tự nâng số đoạn. Kiểm đường dùng top-k khi không có ngân sách ký tự.
- **R04/U02/U03.** C1 chỉ thay reranking, so với B0 cùng ID. Theo dõi số câu đúng, từ chối nhầm, câu âm, chi phí và p95. Nếu làm tích hợp, kiểm bật và tắt qua API, lưu và mở lại từ UI, giới hạn nguồn trong đúng agent, hành vi khi reranker lỗi, tính nhất quán retrieval-test và chat. Tắt phải tái lập baseline. Nhánh chỉ chạy được bằng Python offline ghi ở phụ lục.

## D02–D03, S04 và R05 · Quyết định chung

| Nhánh | Truy hồi | Sinh | Khi nào cần |
|---|---|---|---|
| C0 | Cũ theo S03 | B0 | Dùng chính đối chứng B0 khớp |
| C1 | Reranking | B0 | R03 đạt |
| C2 | Cũ theo S03 | Nhánh thắng B | Dùng lại kết quả G04 |
| C3 | Reranking | Nhánh thắng B | Cả hai cải thiện trên cùng bộ, đủ thời gian chấm và có kinh phí |

- **Chấm mù.** B có 360 lượt dương. Đề xuất chia 180 lượt chính mỗi người, mỗi người chấm thêm 36 lượt thuộc phần người kia. Chia đều theo bộ, giấu nhánh, kiểm 360 ID duy nhất và 72 ID chung. Nếu có C1, trộn vào phiếu trước khi chấm, phân công thêm tương ứng. Khóa hai bản trước khi tính kappa, giải quyết bất đồng và mở khóa nhánh. Ghi việc dùng AI hỗ trợ. Chấm C3 theo cùng quy ước, kèm đối chứng ẩn nhánh.
- **Đề xuất chốt trước ở S02.** So từng B1/B2 với B0 bằng McNemar chính xác trên câu đúng theo người chấm, hiệu chỉnh Holm trong bộ. Với thay đổi generation dùng chung, cần ít nhất một bộ tăng có ý nghĩa ở mức 0,05, bộ kia giảm tối đa 1/60 câu đúng. Mỗi bộ giảm tối đa 2 câu từ chối trên 30 hoặc 38 câu âm, lỗi kể cả cắt token tối đa 2% mỗi nhánh mỗi bộ. Nếu hai nhánh đều đạt, chọn nhánh không kém về số đúng ở cả hai bộ, nếu hai bộ trái chiều thì giữ B0 trừ khi có luật phân xử đã khóa. Hòa dùng chi phí cùng mẫu rồi p95.
- **C1/C3.** Đăng ký riêng từng phép so ở S02. Đề xuất chỉ giữ truy hồi mới khi tăng số đúng so với cùng generation, qua chốt câu âm và p95, đồng thời đạt kiểm định ghép cặp đã khóa trong bộ. Báo C3 so với cả hai nhánh đơn. Không ghép hai thay đổi nếu chưa kiểm tổ hợp. Nếu C3 thiếu hoặc không đạt, ưu tiên generation chung đã qua G05 với truy hồi cũ. Nếu G05 trượt, giữ B0 và chỉ dùng C1 đã đạt với B0. Nếu thiếu kết quả cần thiết, lùi về cấu hình DEV đã xác nhận.

<a id="chi-phi"></a>
## Sổ chi phí

Mọi khoản dưới đây là dự toán. Trước từng lô, ghi model, lượt mới sau cache, token vào/ra, chi phí tối đa và người duyệt. Hùng duyệt riêng trước khi gửi. Smoke nằm trong hạn mức lô tương ứng. Tách phí đo retrieval-test khỏi chi phí sản phẩm. Sau chạy đối chiếu log thực tế, số lượt và token. Không mặc định số dư ban đầu vẫn còn.

| Lô | Dự kiến USD | Lượt mới · token vào/ra · trần tính lại | Hùng duyệt lúc · trần USD | Thực tế · log |
|---|---:|---|---|---|
| R01–R03 offline | 0 | 0 lời gọi trả phí | Offline | — |
| G03 A | 0,0934 | Bản cũ 188 lượt, 569.738 token vào, tối đa 1.024 token ra/lượt, trần 0,201 USD | Chưa duyệt | — |
| B00 + G04 B | 0,32–0,40 | Tính lại sau A, kiểm tokenizer theo model | Chưa duyệt | — |
| R04 C1 | Chờ R03 | Trừ đối chứng khớp | Chưa duyệt | — |
| G05 C | 0,07–0,11 | Tính thêm nếu cần DEV luật hoặc đối chứng mới | Chưa duyệt | — |
| R05 C3 | Chờ S04 | Chỉ tính phần còn thiếu | Chưa duyệt | — |
| F04 smoke DEV | Chờ F03 | 5 câu mỗi bộ × cấu hình cần kiểm | Chưa duyệt | — |
| H3 Final | Dự phòng 2,00 | Chỉ lập dự toán trong đợt này | Chưa duyệt | — |

## F01–F06 · Hồ sơ cần bàn giao

- [ ] Ghi SHA sản phẩm và runner, model, prompt, cổng, tham số sinh, cấu hình R0–R5, hash chỉ mục và mẫu đã đăng ký. Không thay đổi model/prompt giữa R1 và R5. Đánh dấu cấu hình trùng để dùng lại, phân biệt từng bộ và từng kho.
- [ ] Tạo kho → lưu/mở lại pipeline → nạp đúng phiên bản chỉ mục → thử truy hồi → buyer chat → đối chiếu nguồn và context thực. Đính kèm báo cáo test và bằng chứng thao tác cho từng R5. Đổi cách cắt hoặc nội dung nhúng phải dùng chỉ mục tương ứng.
- [ ] Dùng [checklist H3](../2026-12-21/h3-integration-checklist.md) cùng manifest hiện hành và log DEV mới. Kiểm preflight offline và live, tắt memory/retry/fallback, đối soát cả lượt từ chối, kiểm khả năng chạy tiếp. Ước lượng H3 từ số mẫu và token DEV, không mở TEST để tìm cấu hình.
- [ ] Ba bảng DEV riêng, bản loại smoke, nhóm lỗi, thống kê và giới hạn. Luật có bảng và ví dụ riêng. Khóa [giao thức H3](../2026-12-21/tasks.md) với Answer Recall R5 so với R1 là phép so chính. Nếu vượt ngân sách, áp dụng mục 3 trước khi khóa. H3 chạy TEST giữ lại một lần sau khi sẵn sàng và được duyệt, chỉ chạy bù lỗi hạ tầng.
- [ ] Ghi đầu ra công khai theo bộ trong `experiments/rag/results/pre-h3-20270105/` khi có kết quả. Giữ dữ liệu thô trong cache riêng. Ghi F06 tại [bảng công việc](../../../task/tasks.md) kèm người kiểm chéo. Để Automatic và hướng dẫn preset sau H3.
