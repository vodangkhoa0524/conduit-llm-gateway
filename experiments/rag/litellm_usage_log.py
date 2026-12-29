"""Callback của LiteLLM cho đánh giá: mỗi lời gọi tới nhà cung cấp in một dòng JSON ra log của container.
Chỉ ghi loại lời gọi, model, số token, trần đầu ra và trạng thái. KHÔNG ghi prompt, câu trả lời hay khóa.
Mount cạnh config.yaml (/app/litellm_usage_log.py); đọc lại bằng usage_report.py."""
import json

from litellm.integrations.custom_logger import CustomLogger


class UsageLog(CustomLogger):
    def _line(self, status, kwargs, response):
        usage = getattr(response, "usage", None)
        optional = kwargs.get("optional_params") or {}
        print("EVAL_USAGE " + json.dumps({
            "status": status, "call_type": kwargs.get("call_type"), "model": kwargs.get("model"),
            "max_tokens": optional.get("max_tokens") or optional.get("max_completion_tokens"),
            "prompt_tokens": getattr(usage, "prompt_tokens", None),
            "completion_tokens": getattr(usage, "completion_tokens", None),
        }), flush=True)

    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):
        self._line("success", kwargs, response_obj)

    async def async_log_failure_event(self, kwargs, response_obj, start_time, end_time):
        self._line("failure", kwargs, None)


instance = UsageLog()
