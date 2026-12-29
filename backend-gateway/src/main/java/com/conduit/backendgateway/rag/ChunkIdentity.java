package com.conduit.backendgateway.rag;

import com.conduit.backendgateway.repository.KnowledgeBaseRepository.RetrievedChunk;

/**
 * Dinh danh mot doan khi gop cac nhanh truy hoi va khi loc: (knowledge_base_id, so doan). Hai tep trung ten la hai
 * upload khac nhau nen khong bi nham. Nguon khong co id (ai-service cu) lui ve (ten tep, so doan, noi dung). Doan tu
 * tep dinh kem cua hoi thoai co tien to rieng.
 */
public final class ChunkIdentity {

    private ChunkIdentity() {
    }

    public static String of(RetrievedChunk c) {
        return c.getKnowledgeBaseId() == null ? byContent(c)
                : origin(c) + c.getKnowledgeBaseId() + "\0" + c.getChunkIndex();
    }

    /** Khoa khong dung id: de noi mot doan thieu id voi cung doan do o nhanh khac. */
    public static String byContent(RetrievedChunk c) {
        return origin(c) + c.getSourceFile() + "\0" + c.getChunkIndex() + "\0" + c.getChunkText();
    }

    private static String origin(RetrievedChunk c) {
        return c instanceof AttachmentChunk ? "attachment:" : "";
    }
}
