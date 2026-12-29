# Bằng chứng chạy giả trước smoke test (29/12, 0 USD)

Toàn bộ qua backend, ai-service và LiteLLM thật, nhà cung cấp là `fake_provider.py`. **Câu trả lời là giả: các cột
chất lượng (F1, Answer Recall, từ chối) và token trong thư mục này không phải kết quả đo.**

| Tệp | Nội dung |
|---|---|
| `fault_injection.txt` | `check_eval_calls.py`: 429, 500, timeout ở embedding, chat, gợi ý. 9/9, mỗi loại lời gọi tới nhà cung cấp đúng 1 lần |
| `qasper/`, `conditionalqa/`, `mlqa/` | 15 lượt mỗi bộ, chung một kho cache và một sổ (`run_info.json` là số cộng dồn) |
| `usage_by_kind.json` | Đếm theo loại lời gọi từ log LiteLLM trong đợt 45 lượt. Một dòng `suggestion` lỗi là ca timeout của bài tiêm lỗi ghi log muộn; nhà cung cấp giả không nhận suggestion nào trong đợt này |
| `rerun_requests.txt` | Số yêu cầu tới nhà cung cấp khi chạy lại trên cùng kho: 0 chat, 2 embedding ở Qasper (câu bị cổng chặn) |

Không commit `raw.jsonl`, manifest local và kho SQLite.
