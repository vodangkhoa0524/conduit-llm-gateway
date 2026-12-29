"""Callback của LiteLLM cho đánh giá: mỗi lời gọi tới nhà cung cấp in một dòng JSON ra log của container.
Dòng in ra chỉ có loại lời gọi, model, số token, trần đầu ra và trạng thái: KHÔNG prompt, câu trả lời hay khóa.

Đặt EVAL_CALL_LOG=<tệp trong thư mục mount> thì ghi thêm vào tệp đó đúng những gì đã gửi nhà cung cấp (messages hoặc
input), để audit_context.py kiểm trực tiếp ngữ cảnh đã vào prompt. Tệp này chứa nội dung tài liệu: chỉ để ở
experiments/rag/cache/ (không commit), chỉ dùng cho dữ liệu đánh giá công khai.
Mount cạnh config.yaml (/app/litellm_usage_log.py)."""
import json
import os

from litellm.integrations.custom_logger import CustomLogger


class UsageLog(CustomLogger):
    def _line(self, status, kwargs, response, start_time):
        usage = getattr(response, "usage", None)
        optional = kwargs.get("optional_params") or {}
        row = {
            "status": status, "call_type": kwargs.get("call_type"), "model": kwargs.get("model"),
            "max_tokens": optional.get("max_tokens") or optional.get("max_completion_tokens"),
            "prompt_tokens": getattr(usage, "prompt_tokens", None),
            "completion_tokens": getattr(usage, "completion_tokens", None),
            "start": start_time.timestamp() if start_time else None,
        }
        print("EVAL_USAGE " + json.dumps(row), flush=True)
        path = os.environ.get("EVAL_CALL_LOG")
        if path:
            sent = kwargs.get("messages") or kwargs.get("input")
            with open(path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(row | {"sent": sent}, ensure_ascii=False) + "\n")

    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):
        self._line("success", kwargs, response_obj, start_time)

    async def async_log_failure_event(self, kwargs, response_obj, start_time, end_time):
        self._line("failure", kwargs, None, start_time)


instance = UsageLog()
