package com.conduit.backendgateway.dto.agent;

import com.conduit.backendgateway.domain.rag.RagConfig;
import com.conduit.backendgateway.domain.rag.RagMode;
import com.fasterxml.jackson.annotation.JsonProperty;
import java.util.UUID;

/**
 * rag_config = null (va mode = null) khi agent cu chua co cau hinh. mode dung NGOAI rag_config: runner thi nghiem
 * bam rag_config lam khoa cache. index_method chi doc: do he thong chon cho ca cot
 * kb_chunks.embedding (pgvector khong index rieng theo agent).
 */
public record RagConfigResponse(
        @JsonProperty("agent_id") UUID agentId,
        RagMode mode,
        @JsonProperty("rag_config") RagConfig ragConfig,
        @JsonProperty("index_method") String indexMethod) {
}
