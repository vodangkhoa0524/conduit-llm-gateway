# Smoke test thật trên DEV (29/12)

45 lượt chat gpt-4o-mini, 5 câu mỗi bộ (4 có đáp án, 1 âm). **Quá ít để so cấu hình.** Số trong thư mục này là số
tổng hợp theo cấu hình.

| Tệp | Nội dung |
|---|---|
| `<bộ>/summary.csv`, `secondary.csv` | Số tổng hợp. `cost_usd_per_q` = chat + embedding câu hỏi + gợi ý, để trống khi thiếu token gợi ý; chat riêng ở `cost_chat_usd_per_q` |
| `costs_by_dataset.json` | Chi phí lúc hỏi theo bộ (chính xác), retrieval-test của đánh giá để riêng |
| `context_audit_summary.json` | `audit_context.py`: mức xác minh và khớp ngữ cảnh theo cấu hình (45/45 gián tiếp, khớp), Context Recall của retrieval-test và ngữ cảnh thực, khoảng cách lúc chat so với log |
| `reuse_check.json` | `check_reuse.py`: 45/45 lượt còn lấy được từ cache |
| `<bộ>/repro.json` | qid, cấu hình thực chạy, dấu vân tay kho |
| `<bộ>/run_info.json` | Phiên bản mã, SHA-256 mẫu, sổ cộng dồn |
| `usage_by_kind.json` | Yêu cầu, token, USD theo loại lời gọi (log LiteLLM) |

Câu trả lời thô không commit (nằm ở `experiments/rag/cache/`, chỉ máy Hùng) để chấm mù. Đăng ký trước:
`docs/tasks/2026-12-21/dev-e2e-dang-ky.md`.
