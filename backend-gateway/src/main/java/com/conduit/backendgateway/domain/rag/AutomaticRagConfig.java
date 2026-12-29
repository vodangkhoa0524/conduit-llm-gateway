package com.conduit.backendgateway.domain.rag;

import java.util.List;
import java.util.Map;

/**
 * P0.4a: cau hinh cua che do Automatic = R1 cua danh gia RAG (docs/tasks/2026-12-21/tasks.md): kho vector, structure-500,
 * ngan sach 5.000 ky tu, cong lien quan 0,67. Mot cau hinh co dinh cho moi tai lieu, KHONG goi LLM va KHONG tu chon theo
 * tai lieu (viec do la P0.4b).
 *
 * <p>Duoc CHUP vao agents.rag_config luc tao agent / luc chon Automatic, khong tinh lai moi lan doc: doi hang so nay ve
 * sau khong am tham doi cach truy hoi cua agent da nap tai lieu. Nguong ghi tuong minh vi cung ly do (bien moi truong
 * RAG_RELEVANCE_* khong doi duoc no).
 */
public final class AutomaticRagConfig {

    private AutomaticRagConfig() {
    }

    public static RagConfig create() {
        return new RagConfig(
                KbType.vector,
                new RagConfig.Chunking("structure", Map.of("chunk_size", 500, "overlap", 0, "min_size", 200)),
                RagConfigOptions.TOP_K_DEFAULT,
                List.of(
                        step("detect_language", false, Map.of()),
                        step("rewrite_query", false, Map.of()),
                        step("recall_memory", false, Map.of()),
                        step("retrieve", true, Map.of("context_chars", 5000)),
                        step("filter_relevance", true, Map.of("max_distance", 0.67, "gate_only", true)),
                        step("build_context", true, Map.of()),
                        step("web_search", true, Map.of()),
                        step("call_llm", true, Map.of())));
    }

    private static RagConfig.PipelineStep step(String name, boolean enabled, Map<String, Object> params) {
        return new RagConfig.PipelineStep(name, enabled, params);
    }
}
