package com.conduit.backendgateway.domain.rag;

/**
 * P0.4a (Flyway V18, cot agents.rag_mode): ai chon cau hinh trong agents.rag_config. Ca hai che do luu cau hinh DAY DU
 * vao rag_config va chay chung mot pipeline; mode chi de giao dien biet dang o che do nao.
 * NULL = agent tao truoc V18 chua co cau hinh (hoac da xoa cau hinh): giu hanh vi cu.
 */
public enum RagMode {
    automatic,
    custom
}
