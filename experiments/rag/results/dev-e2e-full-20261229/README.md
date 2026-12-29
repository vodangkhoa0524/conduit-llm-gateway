# Đánh giá đầu-cuối trên DEV, đủ mẫu (29/12)

540 lượt chat gpt-4o-mini (45 lượt smoke dùng lại + 495 lượt mới), 60 câu mỗi bộ (48 có đáp án, 12 âm), 3 cấu hình.
**Chưa có nhãn người** nên chưa có chỉ số chính và chưa chọn R5. Câu trả lời, prompt và phiếu chấm
nằm ở `experiments/rag/cache/dev-e2e-full-20261229/` (chỉ máy Hùng).

| Tệp | Nội dung |
|---|---|
| `<bộ>/summary.csv`, `secondary.csv` | Số tổng hợp theo cấu hình |
| `<bộ>/run_info.json` | Phiên bản mã, dấu vân tay mẫu và số lượt cộng dồn tới hết bộ đó. Không cộng các sổ với nhau. |
| `context_audit_summary.json` | 495 lượt đối chiếu trực tiếp với prompt đã gửi, 45 lượt gián tiếp, 0 không đối soát được |
| `usage_by_kind.json` | Log LiteLLM của 495 lượt mới (smoke ở `../dev-e2e-smoke-20261229/`) |

`cost_usd_per_q` để trống ở cấu hình còn lượt smoke thiếu token gợi ý. Khi mô tả từng cấu hình, dùng `cost_usd_per_q_complete` kèm `cost_complete_n`. Khi chọn R5, so chi phí trên cùng tập câu theo [mục 7c của đăng ký DEV](../../../../docs/tasks/2026-12-21/dev-e2e-dang-ky.md).
