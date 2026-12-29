# P0.4a: chế độ Automatic và Custom

- **Một nguồn cấu hình.** `agents.rag_config` luôn chứa cấu hình đầy đủ; nạp, thử truy hồi và chat đều đọc từ đó. Cột mới `agents.rag_mode` (Flyway V18) chỉ ghi ai chọn: `automatic`, `custom`, hoặc NULL (agent cũ chưa cấu hình).
- **Automatic = R1** ([AutomaticRagConfig.java](../../../backend-gateway/src/main/java/com/conduit/backendgateway/domain/rag/AutomaticRagConfig.java)): vector, structure-500, ngân sách 5.000 ký tự, cổng 0,67. Chụp vào agent lúc tạo, nên đổi mặc định sau này không âm thầm đổi agent cũ. Không gọi LLM, chưa tự chọn theo tài liệu (P0.4b).
- **`mode` nằm ngoài `rag_config`** vì runner băm `rag_config` làm khóa cache; đưa vào trong sẽ làm hỏng cache K3.

| Trường hợp | Hành vi |
|---|---|
| Agent mới | Automatic ngay khi tạo |
| Agent cũ đã có cấu hình | `custom`, cấu hình giữ nguyên |
| Agent cũ chưa có cấu hình | NULL, nạp và truy hồi như trước tới khi creator chọn |
| Đổi chế độ khi kho đã có tài liệu | Chỉ đổi cấu hình, không cắt hay embedding lại. Giao diện đánh dấu tệp nạp bằng cấu hình khác |
| Tệp đính kèm hội thoại | Không đổi (`CONVERSATION_FILE_CONFIG`) |

API: `PUT /agents/{id}/rag-config/automatic` (không body); `GET`/`PUT /rag-config` trả thêm `mode`.

Lỗi giao diện đã sửa: nút "Disable RAG" không tắt RAG (tài liệu đã nạp vẫn được truy hồi theo cách cũ), nay đổi tên và nói rõ. Form làm mất `min_size` khi lưu lại, nay giữ.

Phối hợp: migration dùng số **V18**. Nếu nhánh R5 của Khoa cũng có V18 thì một bên phải đổi số trước khi merge.
