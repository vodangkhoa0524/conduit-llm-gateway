# Kiểm tra kiến trúc trước H3 và thử nghiệm truy hồi theo tiêu đề

Ngày 28/12, nền `0c1ac53`. Đây là nhánh thử nghiệm riêng. Chưa đối chiếu mã R5 luật trên máy Khoa. Các tùy chọn dưới đây mặc định tắt và chưa có số đo chất lượng.

## Quyết định về H3

Theo [tasks.md](tasks.md), P0 kiểm tra tích hợp với 5 câu **dev mỗi bộ**. P1 mới khóa R5 và đánh giá trên test. Có thể kiểm tra luồng cũ độc lập với việc Khoa đẩy mã R5 luật. Chưa đủ bằng chứng để áp dụng cùng một cấu hình tự động cho mọi kho.

- [Qasper dev](../../../experiments/rag/results/k3-retrieval-dev-qasper-efs400-20261227/per_question.csv) có 400 câu trả lời được. Với R3, cả 400 câu có tài liệu đúng ở hạng đầu khi câu hỏi đã kèm tên bài. Context Recall trước lọc chỉ 0,5161. Trong 167 câu có `pre_recall = 0`, 62 câu có `pre_precision > 0`, còn 105 câu không có đoạn nào giao với bằng chứng chuẩn. [Hàm tính recall](../../../experiments/rag/eval_chunking_size.py) đòi hợp các đoạn phủ ít nhất 50% ký tự của từng bằng chứng. Thiếu độ phủ theo nhãn chưa đủ để kết luận câu trả lời sai.
- Với 62 câu có giao, kiểm tra biên đoạn rồi thử thêm đoạn liền kề cùng mục trong cùng ngân sách. Với 105 câu còn lại, kiểm tra bằng chứng có vào tập ứng viên trước khi cắt hay không. Nếu có, thử xếp lại trong cùng bài. Nếu thiếu, kiểm tra truy vấn và cách lập chỉ mục. Cả hai hướng chỉ là giả thuyết. Không dùng ID tài liệu chuẩn để định tuyến.
- [ConditionalQA dev](../../../experiments/rag/results/k3-retrieval-dev-conditionalqa-efs400-20261227/summary.csv) đạt 0,9260 với R3 và 0,8809 với R4. [MLQA dev](../../../experiments/rag/results/k3-retrieval-dev-mlqa-efs400-20261227/summary.csv) đạt 0,6550 với R3 và 0,8050 với R4. Khoảng tin cậy R4 trừ R2 của MLQA chứa 0, chưa chứng minh tương đương.
- R3, R3 và R4 là điểm khởi đầu theo bộ. Để đánh giá chế độ tự động, cần một quy tắc chọn sử dụng thông tin thực có khi upload hoặc khi hỏi, khóa quy tắc trước test. Chọn theo tên bộ chỉ minh họa khả năng tùy chỉnh. Khi lập thử nghiệm riêng, so sánh chế độ tự động với cấu hình mặc định thực tế lúc upload và với cấu hình creator đã chọn trên dev.

## Kho mới khi người dùng chỉ upload

[Form cấu hình mới](../../../frontend/components/rag-config-form.tsx) đề xuất `structure` cỡ 500 và ngân sách 5.000 ký tự. [Khi agent chưa lưu cấu hình](../../../backend-gateway/src/main/java/com/conduit/backendgateway/service/KnowledgeBaseIngestionService.java), backend gửi file mà không chỉ định phương pháp. [AI service](../../../ai-service/chunking.py) mặc định dùng `fixed`. [Chat](../../../backend-gateway/src/main/java/com/conduit/backendgateway/service/RagPipeline.java) đi qua luồng cũ khi không có cấu hình và không có tệp hội thoại. Tùy chọn `auto` hiện chỉ chọn cách cắt theo tỉ lệ văn bản có tiêu đề, chưa chọn cách truy hồi.

Ưu tiên kế tiếp cho chế độ tự động là tạo một cấu hình chung cho agent mới, dùng nhất quán khi nạp, thử truy hồi và chat. Kiểm tra bằng cách tạo agent mới, không mở form cấu hình, tải file lên rồi đối chiếu phương pháp thực chạy, thứ tự đoạn và nguồn. Giữ luồng tương thích cho kho cũ. Đo riêng trước khi đổi mặc định vì phương pháp cắt và embedding gắn với dữ liệu đã nạp.

## Thử trên kho vector

Trong Pipeline editor, mở **Retrieve from knowledge base**. Dùng dữ liệu có `chunk_metadata.heading_path` và `context_prefix` từ V17, thường là kho nạp bằng `structure` hoặc `legal`. Kiểm tra đường dẫn tiêu đề qua retrieval-test trước. Kho đã có hai trường này dùng được ngay. Kho cũ thiếu metadata cần nạp lại để có thông tin tương ứng. Bật `metadata_prefix` để thay đổi đầu vào embedding khi lập chỉ mục là thao tác riêng.

| Tùy chọn trong `retrieve.params` | Hành vi và giới hạn |
|---|---|
| `metadata_lookup` | Đọc định danh từ câu gốc, tối đa ba định danh. Đối chiếu đầu từng tiêu đề, ví dụ Điều 1, Chương IV, Mục 2, Section 3.2, Article 5, Chapter IV. Nhiều tài liệu cùng có định danh thì bỏ ưu tiên. Nếu chỉ có một định danh, lấy tối đa hai đoạn. Nếu có hai hoặc ba, lấy một đoạn cho mỗi định danh. |
| `expand_references` | Từ tối đa ba đoạn đầu, thử tối đa hai đích tham chiếu ở cùng bản tải lên, một bước. Loại tham chiếu đến chính mục đó khi nhận ra trong tiền tố, bỏ qua một số mẫu dẫn văn bản khác. Có thể nhầm khi cách dẫn chiếu mơ hồ. |
| `include_location` | Đưa tên tài liệu và đường dẫn tiêu đề có sẵn vào trong đoạn tham khảo, qua cùng bước làm sạch và đánh dấu dữ liệu. Giữ nguyên nội dung gốc và vị trí ký tự. Tiền tố làm tăng token ngoài ngân sách ký tự của nội dung gốc. Không tự xác nhận tính đúng của trích dẫn. |

Chỉ dùng với `kb_type=vector`, có thể kết hợp BM25. Chưa tra riêng khoản, điểm, số trang hoặc tự quy đổi số La Mã. Khi tiêu đề trống, nhánh tra cứu không tìm được mục. Truy vấn dùng lại embedding câu hỏi, tối đa năm truy vấn SQL phụ. Cần đo p95 với kho lớn vì SQL duyệt tiêu đề JSON. Giới hạn số đoạn, ngân sách ký tự và lọc theo cosine vẫn áp dụng. Một mục khớp số có thể bị lọc. Nếu SQL tra tiêu đề lỗi, kiểm tra cảnh báo `Heading lookup failed` trước khi dùng kết quả vì backend trả thứ tự ban đầu.

## Kiểm tra trước khi chi tiền

1. Chạy `KnowledgeBaseChunkPersistenceTest` trên PostgreSQL có pgvector với embedding giả. Kiểm tra phạm vi agent, hai file trùng định danh, thứ tự cosine, đường dẫn và vị trí. Kiểm tra riêng luồng lưu và mở lại ba công tắc trên giao diện.
2. Trên dev có sẵn, giữ nguyên cấu hình, kho và ngân sách. So đối chứng với từng thay đổi riêng. Với câu nêu số mục, đo tỷ lệ trúng đúng tài liệu và mục ở hạng đầu. Với câu dẫn chiếu, đo tỷ lệ lấy đủ hai mục và tỷ lệ kéo nhầm. Thêm câu không có số, số không tồn tại, hai file trùng số và tham chiếu ngoại. Theo dõi Context Recall, Precision, chi phí và p95. Đánh giá `include_location` bằng độ đúng câu trả lời và trích dẫn khi giữ nguyên các đoạn. Không gộp case luật vào ba bộ và không chọn cấu hình dựa trên bảng test luật đã xem.
3. Chạy [preflight](../../../experiments/rag/h3_preflight.py) với manifest dev thật, kiểm tra phiên bản, kho, tài khoản creator và buyer, model, giá và trần chi đã duyệt. K3 và H3 dùng cùng giới hạn 2.000 đơn vị UTF-16. Cache truy hồi rỗng cũ sẽ được hỏi lại. Kiểm tra lỗi backend và số lần gọi trước khi tiếp tục.
4. Khi đã duyệt chi, chạy thử 5 câu dev mỗi bộ. Đối chiếu câu gốc, đoạn trước và sau lọc, nguồn thực gửi vào chat, trạng thái từ chối, token và USD. Dừng và giải thích khi nguồn lệch, không định vị được đoạn, có lỗi truy hồi hoặc số tiền bất thường. Mẫu nhỏ chỉ kiểm tra tích hợp.
5. Chỉ sau khi đạt kiểm tra trên mới so các ứng viên trên dev theo quy tắc R5 trong [tasks.md](tasks.md), khóa cấu hình và cỡ mẫu, rồi chạy test một lần và lập ba bảng riêng. Không đưa thay đổi chưa đăng ký vào kết quả xác nhận.

## Review 28/12

- Lỗi đã sửa: bật riêng `include_location` cùng BM25 làm đổi tập đoạn (khóa gộp RRF khác nhánh thường), khiến phép so từng tùy chọn bị lẫn. Nay dùng cùng khóa.
- Lỗi đã sửa: "các mục vi phạm" bị hiểu là "Mục VI". Số La Mã viết thường nay chỉ nhận sau "chương"/"chapter".
- `KnowledgeBaseChunkPersistenceTest` đã chạy trên pgvector pg16 thật, đạt: phạm vi agent, hai tệp trùng số điều, Điều 1 khác Điều 10.
- Vẫn chưa đo: chất lượng truy hồi của ba tùy chọn, và p95 với kho lớn. "Điều 5 và Điều 6 của Luật X" vẫn có thể kéo nhầm Điều 5 trong tài liệu hiện tại.
