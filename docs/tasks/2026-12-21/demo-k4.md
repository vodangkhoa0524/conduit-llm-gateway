# Kịch bản demo K4 - case study Luật Đất đai

Khoa soạn 27/12 theo tasks.md mục 4 ("Demo trực tiếp bằng hai cấu hình trên cùng câu hỏi"). Số liệu lấy từ lần chạy thật cùng ngày ([log-khoa.md](log-khoa.md), mục 27/12). Thời lượng khoảng 6 phút.

Thông điệp chính: **creator đổi một lựa chọn trên giao diện, kết quả truy hồi và câu trả lời đổi theo, và đổi theo hướng đo được.** Không có cấu hình tốt cho mọi miền: luật hợp cắt theo điều khoản và thêm BM25. Tiêu đề trong embedding giúp ConditionalQA nhưng không giúp luật.

## 1. Chuẩn bị (trước buổi họp)

- Docker (postgres, redis, litellm, seaweedfs), ai-service `:8001`, backend `:8081` với `CHAT_DEFAULT_MODEL=gpt-4o-mini`, frontend `npm run dev`. Máy dễ hết bộ nhớ: tắt bớt ứng dụng khác, **không** chạy thí nghiệm cùng lúc.
- Tài khoản (mật khẩu trong `.env`, không đọc to, không chiếu):
  - creator `k3-eval-creator@conduit.test` (`RAG_EVAL_CREATOR_*`);
  - buyer `k3-eval-buyer@conduit.test` (`RAG_EVAL_BUYER_*`), đã mua 3 agent luật, còn khoảng 1,7 triệu credit.
- Agent đã nạp sẵn (đổi cách cắt phải nạp lại, nên **không** đổi cách cắt ngay trong buổi họp):

  | Agent | Cấu hình | Mã |
  |---|---|---|
  | `K3 eval luat-dat-dai r0` | fixed-1000 | R0 |
  | `K3 eval luat-dat-dai plain` | structure-500 | R1 (R2 khi bật BM25) |
  | `K3 eval luat-dat-dai meta` | structure-500 + tiêu đề trong embedding | R3 |

- Chạy thử cả hai cảnh một lần trước buổi họp. Chụp màn hình từng bước làm phương án dự phòng.
- Chi phí: mỗi câu chat khoảng 0,0007 USD; thử truy hồi khoảng 0,000001 USD.

## 2. Cảnh A - đổi cách cắt: R0 với R1, cùng câu hỏi (chat, tài khoản buyer)

Câu hỏi (LDD-004, tập test):

> Điều 3 Luật Đất đai 2026 định nghĩa "bồi thường về đất" như thế nào?

Căn cứ chuẩn: khoản 1 Điều 3.

1. Đăng nhập buyer, mở chat với `K3 eval luat-dat-dai r0`, gửi câu hỏi.
   - Kết quả lúc chạy thật: **từ chối**, "Tài liệu không có thông tin về định nghĩa 'bồi thường về đất' trong Điều 3…".
   - Nói: cắt cố định 1.000 ký tự làm định nghĩa bị cắt đôi hoặc lẫn với điều khác, nên đoạn tìm được không đủ để trả lời.
2. Mở chat với `K3 eval luat-dat-dai plain`, gửi đúng câu đó.
   - Kết quả lúc chạy thật: **trả lời đúng**, "…việc Nhà nước trả lại giá trị quyền sử dụng đất của diện tích đất thu hồi cho người có đất thu hồi."
   - Dòng "Sources" dưới câu trả lời ghi tệp và số đoạn.
3. Chuyển sang tài khoản creator. Mở trang sửa agent `plain`, ô thử truy hồi, gửi cùng câu hỏi. Chỉ đoạn chứa Điều 3: thứ hạng, đường dẫn tiêu đề (Chương > Điều), vị trí ký tự, khoảng cách cosine.

Số để nói (50 câu test, 43 có đáp án):

| | R0 fixed-1000 | R1 structure-500 |
|---|---:|---:|
| Context Recall | 48,0% | 69,3% |
| Answer Recall | 57,4% | 67,9% |
| Từ chối nhầm | 32,6% | 18,6% |
| Từ chối đúng câu ngoài phạm vi | 7/7 | 7/7 |

Chênh R1 - R0: Context Recall +0,21 [+0,08; +0,35], Answer Recall +0,11 [+0,05; +0,17] (bootstrap ghép cặp, 95%).

## 3. Cảnh B - bật BM25 ngay trên giao diện, không nạp lại (creator)

Câu hỏi (LDD-006, tập dev):

> Theo Luật Đất đai 2026, UBND cấp nào có thẩm quyền cho phép hộ gia đình, cá nhân chuyển mục đích sử dụng đất theo quy tắc chung?

Căn cứ chuẩn: điểm a khoản 3 Điều 18. Câu hỏi không nêu số điều.

1. Trang sửa agent `K3 eval luat-dat-dai plain`. Ở bước **Retrieve from knowledge base**, "Add keyword search (BM25)" đang tắt. Ô thử truy hồi, gửi câu hỏi.
   - Lúc đo: 12 đoạn, **không đoạn nào chứa Điều 18**. Nói: tìm theo nghĩa kéo về các điều nói chung về chuyển mục đích.
2. Bật "Add keyword search (BM25)", bấm lưu. Ô thử truy hồi chạy theo cấu hình **đã lưu**, nên phải lưu trước. Gửi lại câu hỏi.
   - Lúc đo: đoạn chứa điểm a khoản 3 Điều 18 lên **hạng 7**. Loại khoảng cách đổi sang `rrf`.
   - Nói: BM25 khớp đúng cụm từ "hộ gia đình, cá nhân", "chuyển mục đích"; điểm hai bên được ghép bằng RRF. Cổng liên quan vẫn xét bằng khoảng cách cosine.
3. (Tùy thời gian) bật thêm "Keyword search also matches document title and headings" (R2h), lưu, thử lại: đoạn bằng chứng lên hạng 6.
4. **Sau demo: tắt BM25, lưu lại** để agent về đúng cấu hình R1 của bảng test.

Số để nói (32 câu dev luật, truy hồi thuần):

| | R1 | R2 (+BM25) | R2h | R3 (+tiêu đề trong embedding) |
|---|---:|---:|---:|---:|
| Context Recall | 0,588 | 0,750 | 0,775 | 0,604 |
| Câu không tìm được bằng chứng | 8 | 2 | 2 | 8 |

R2 - R1 = +0,16 [+0,05; +0,29]. Luật chọn cấu hình đã đăng ký trước chỉ xét các ứng viên vector, nên bảng test dùng R1, không phải R2. Thêm R2 vào bảng test là đề xuất sau khi xem dev, chờ Hùng quyết.

## 4. Nói rõ khi bị hỏi

- **Kết quả theo miền, không suy rộng** (dev, Context Recall so với R1):

  | Bộ | BM25 (R2) | Tiêu đề trong embedding (R3) |
  |---|---|---|
  | Luật | tăng rõ | không đổi |
  | MLQA tiếng Việt | tăng rõ | giảm |
  | ConditionalQA | giảm | tăng rõ |
  | Qasper | không đổi | tăng mạnh |

  Số K1 đang đo lại sau khi sửa `ef_search`; dùng số mới khi có.
- **Lỗi đã tìm và sửa khi đo:** chỉ mục HNSW dùng chung làm rơi đoạn khi DB có nhiều kho (một câu nhận 0 đoạn). Đã nâng `ef_search` lên 400, test hồi quy, chậm thêm khoảng 3,5 ms.
- **Chưa đo:**
  - Citation Accuracy (đang chấm tay, bảng `citation_review.csv`);
  - Faithfulness, Answer Correctness theo nhóm câu.
  - Số ở bảng test là chấm tự động, chưa kiểm tay. Bộ câu hỏi do AI soạn, Hùng đang kiểm chéo đáp án.
- **Trích dẫn trong chat** hiện chỉ ghi tệp và số đoạn, chưa ghi tên điều. Đường dẫn Chương > Điều xem được ở ô thử truy hồi.
