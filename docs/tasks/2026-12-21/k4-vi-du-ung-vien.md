# K4 - Ứng viên ví dụ phân tích (case study Luật Đất đai)

**Nguồn:** test 50 câu, các cấu hình R0, R1 và R3, đầu-cuối qua sản phẩm với gpt-4o-mini ([kết quả](../../../experiments/rag/results/k4-test-20261227-160053/)).

**Đọc bảng:**
- Toàn văn đoạn và câu trả lời ở `raw.jsonl`. Tìm theo `qid` và `config`.
- "Hạng bằng chứng" là thứ hạng của đoạn chứa căn cứ trong ngữ cảnh gửi model. Dấu "-" nghĩa là căn cứ không có trong ngữ cảnh.
- Trích dẫn: backend trả mọi đoạn trong ngữ cảnh làm nguồn (`rag_sources`). Vì vậy hạng bằng chứng cũng là vị trí của căn cứ trong danh sách nguồn.

**Đề xuất chọn 5 ví dụ:** 1, 3, 4, 5, 6. Ví dụ 2, 7 và 8 để dự phòng.

Người kiểm cần đối chiếu lại với văn bản gốc trước khi đưa vào báo cáo. Mọi câu còn `manual_check: pending`.

## 1. LDD-005: cắt theo cấu trúc sửa được lỗi truy hồi (thành công)

**Câu hỏi:** Theo Điều 32, kế hoạch sử dụng đất cấp xã dùng để thực hiện quy hoạch nào và được cập nhật từ đâu?
**Căn cứ:** Điều 32.

| Cấu hình | Trạng thái | Hạng bằng chứng | Trả lời |
|---|---|---|---|
| R0 (cắt cố định 1000) | Từ chối | - | "Tài liệu không có thông tin về Điều 32…" |
| R1 (cấu trúc 500) | Trả lời | 1 | Đúng cả hai ý: quy hoạch chung xã; cập nhật từ quy hoạch tỉnh, quy hoạch đô thị và nông thôn, quy hoạch ngành |
| R3 (R1 + tiêu đề) | Trả lời | 3 | Như R1 |

**Nhận xét:**
- R0 lỗi ở **truy hồi**: không đoạn nào chứa Điều 32.
- R1 có đoạn bắt đầu bằng "Điều 32. Kế hoạch sử dụng đất cấp xã", đứng hạng 1.
- Answer Recall: R0 0,08, R1 1,00.

## 2. LDD-004: cắt cố định làm đứt định nghĩa (thành công, cũng là cảnh A của demo)

**Câu hỏi:** Điều 3 định nghĩa "bồi thường về đất" như thế nào?
**Căn cứ:** khoản 1 Điều 3.

| Cấu hình | Trạng thái | Hạng bằng chứng | Trả lời |
|---|---|---|---|
| R0 | Từ chối | 3 (chỉ có phần đầu) | "Tài liệu không có thông tin…" |
| R1 | Trả lời | 2 | "Nhà nước trả lại giá trị quyền sử dụng đất của diện tích đất thu hồi cho người có đất thu hồi" |
| R3 | Trả lời | 1 | Như R1 |

**Nhận xét:**
- R0 lỗi do **cắt**. Đoạn 0 (ký tự 0-999) kết thúc đúng ở "…được hiểu như sau:\n1. Bồi". Vì vậy định nghĩa bị đứt ngay chữ đầu. Model thấy tên Điều 3 nhưng không thấy nội dung, nên từ chối là đúng với ngữ cảnh nó nhận.
- Ở R3, tiêu đề đưa đoạn Điều 3 lên hạng 1.

## 3. LDD-048: tiêu đề điều trong embedding giúp tìm đúng điểm (R1 thất bại, R3 thành công)

**Câu hỏi:** Hộ được giao đất nông nghiệp, không thuê trả tiền hằng năm. Nếu Nhà nước thu hồi vì lợi ích công cộng, có thuộc nhóm được bồi thường về đất không?
**Căn cứ:** điểm c khoản 1 Điều 43.

| Cấu hình | Trạng thái | Hạng bằng chứng | Trả lời |
|---|---|---|---|
| R0 | Một phần | - | Trích các khoản không liên quan (khoản 3 Điều 15, khoản 4 Điều 84) |
| R1 | Từ chối | - | "Tài liệu không có thông tin cụ thể…" |
| R3 | Trả lời | 3 (điểm c), 10 (đầu khoản 1) | Đúng: hộ gia đình, cá nhân sử dụng đất nông nghiệp không phải đất thuê trả tiền hằng năm thuộc nhóm được bồi thường |

**Nhận xét:**
- R1 lỗi ở **truy hồi**. Điểm c chỉ là "c) Người sử dụng đất là hộ gia đình, cá nhân…" và không nhắc tới bồi thường.
- R3 nhúng thêm tiêu đề "Điều 43. Bồi thường về đất khi Nhà nước thu hồi đất" vào đoạn, nên khớp được với câu hỏi về bồi thường.
- Đây là ví dụ cụ thể cho R3 - R1 trên dev.

## 4. LDD-025: điểm bị tách khỏi khoản nên model không nhận ra (thất bại do cắt và sinh)

**Câu hỏi:** Theo khoản 4 Điều 90, sử dụng đất kết hợp có thể làm thay đổi loại đất, hoặc kéo dài quá thời hạn còn lại của mục đích chính không?
**Căn cứ:** điểm a và điểm b khoản 4 Điều 90.

| Cấu hình | Trạng thái | Hạng bằng chứng | Trả lời |
|---|---|---|---|
| R0 | Trả lời | 2 (trọn khoản 4) | Đúng cả hai ý, dù mở đầu bằng "Tài liệu không có thông tin về khoản 4…" |
| R1 | Từ chối | 1 (chỉ điểm b) | "Tài liệu không có thông tin…" |
| R3 | Một phần | 1 (điểm b), 3 (điểm a) | Đúng ý "không thay đổi loại đất"; nói sai là tài liệu không đề cập thời hạn, dù điểm b ở hạng 1 |

**Nhận xét:**
- R1 lỗi do **cắt**:
  - Đoạn hạng 1 bắt đầu bằng "b) Thời gian sử dụng đất vào mục đích kết hợp không vượt quá thời hạn…". Đoạn này không có số khoản 4, cũng không có câu dẫn của khoản.
  - Đoạn chứa câu dẫn khoản 4 và điểm a (ký tự 194372-194521) không được lấy.
- R1 còn lỗi **sinh**: có nửa đáp án ở hạng 1 mà vẫn từ chối hẳn.
- R3 có cả hai điểm nhưng bỏ sót điểm b khi trả lời.
- Đây là động cơ của cách cắt `legal`: điểm mang theo câu dẫn của khoản. Trên dev, `legal` chưa cải thiện recall, và chưa đo trên câu này.

## 5. LDD-089: có căn cứ nhưng vẫn từ chối (thất bại do sinh)

**Câu hỏi:** Nộp hồ sơ chuyển mục đích tháng 6/2027, đến 01/07/2027 chưa có quyết định và không đề nghị áp Luật 47. Chọn luật theo ngày nào?
**Căn cứ:** khoản 15 Điều 110.

| Cấu hình | Trạng thái | Hạng bằng chứng | Trả lời |
|---|---|---|---|
| R0 | Trả lời | 5 | Áp dụng pháp luật tại thời điểm nộp hồ sơ, kèm tên Luật Đất đai 31/2024/QH15 (tên này có trong ngữ cảnh, người kiểm cần xác nhận) |
| R1 | Từ chối | 8 | "Không có thông tin cụ thể…", nhưng vẫn đoán đúng "có thể áp dụng theo thời điểm nộp hồ sơ" |
| R3 | Từ chối | 4 | "Không thể xác định…" |

**Nhận xét:**
- Lỗi ở **sinh**. Đoạn hạng 8 của R1 phủ gần trọn khoản 15 (ký tự 223228-223726 trên 223224-223760), vậy mà model vẫn từ chối.
- Đây là ca duy nhất trong 8 lần R1 từ chối mà ngữ cảnh có đủ căn cứ.
- Ở R1, hai đoạn đầu là Điều 109 (hiệu lực thi hành). Model bám vào đó và bỏ qua đoạn đúng ở hạng 8.

## 6. LDD-031: khác từ ngữ, không cấu hình nào tìm được (thất bại do truy hồi)

**Câu hỏi:** Đã có sổ, dựng một nhà kho tạm và muốn chứng nhận quyền sở hữu riêng cho kho. Sổ đất có giúp hợp thức hóa kho tạm không?
**Căn cứ:** điểm b khoản 2 Điều 69.

| Cấu hình | Trạng thái | Hạng bằng chứng | Trả lời |
|---|---|---|---|
| R0 | Từ chối | - | "Không có thông tin cụ thể…" |
| R1 | Từ chối | - | Như trên |
| R3 | Từ chối | - | Như trên |

**Nhận xét:**
- Lỗi ở **truy hồi**, giống nhau ở mọi cách cắt.
  - Người hỏi dùng từ "nhà kho tạm" và "sổ".
  - Luật dùng "công trình xây dựng tạm" và "Giấy chứng nhận".
  - Các đoạn tìm được nói về điều kiện chuyển nhượng và tách thửa.
- Từ chối ở đây là an toàn: không bịa. Nhưng vẫn tính là từ chối nhầm.
- Hướng sửa có thể là `rewrite_query`. Chưa đo.

## 7. LDD-003: đáp án chuẩn sai và model đọc thiếu (lỗi dữ liệu và sinh, dự phòng)

**Câu hỏi:** Điều 9 phân đất thành mấy nhóm chính?
**Căn cứ:** Điều 9.

| Cấu hình | Trạng thái | Trả lời |
|---|---|---|
| R0 | Trả lời | 3 nhóm: nông nghiệp, phi nông nghiệp, dự trữ phát triển (đúng theo luật) |
| R1 | Trả lời | "hai nhóm": nông nghiệp, phi nông nghiệp (sai) |
| R3 | Trả lời | 3 nhóm, như R0 (đúng) |

**Nhận xét:**
- **Lỗi dữ liệu:** đáp án chuẩn ghi "đất chưa sử dụng", nhưng Điều 9 Luật 47/2026 ghi "Nhóm đất dự trữ phát triển". Vì vậy câu trả lời đúng chỉ được Answer Recall 0,37.
- **Lỗi sinh ở R1:**
  - Ngữ cảnh R1 có đủ "3. Nhóm đất dự trữ phát triển" (kiểm bằng chuỗi), nhưng model chỉ liệt kê hai nhóm.
  - Khoản 1 ở hạng 1. Khoản 2 và khoản 3 chung một đoạn ở hạng 5.
  - Model đọc khoản 2 nhưng bỏ dòng ngay dưới.

## 8. LDD-111: câu ngoài phạm vi (thành công, dự phòng)

**Câu hỏi:** Công ty nợ lương ba tháng. Theo Luật Đất đai 2026, tính tiền lãi chậm trả lương thế nào?

- Cả R0, R1 và R3 đều từ chối, đúng.
- Đoạn gần nhất có khoảng cách cosine khoảng 0,46-0,53, xa hơn các câu có đáp án (thường 0,3-0,4).
- Negative Rejection đạt 7/7 ở cả ba cấu hình.
