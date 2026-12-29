package com.conduit.backendgateway.service;

import com.conduit.backendgateway.rag.AiServiceClient;
import com.conduit.backendgateway.rag.DocumentScope;
import com.conduit.backendgateway.rag.QueryEmbedding;
import com.conduit.backendgateway.rag.ReferenceContext;
import com.conduit.backendgateway.rag.RetrievalUnavailableException;
import com.conduit.backendgateway.rag.RrfFusion;
import com.conduit.backendgateway.rag.StructuredRetrieval;
import com.conduit.backendgateway.repository.KnowledgeBaseRepository;
import com.conduit.backendgateway.repository.KnowledgeBaseRepository.RetrievedChunk;
import java.util.List;
import java.util.UUID;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.stereotype.Service;

/**
 * TASK-57b: truy hoi top-k doan cua DUNG agent cua hoi thoai, tra ve khoi "ngu canh tham khao".
 *
 * - Agent khong co tai lieu ready -> tra null, KHONG goi embedding: agent thuong va agent thi
 *   nghiem gui request y het truoc day, khong ton them phi.
 * - Truy hoi loi (ai-service/LiteLLM/DB) -> nem RetrievalUnavailableException: khong duoc tra loi nhu khong co tai lieu.
 */
@Service
public class KnowledgeRetrievalService {

    private static final Logger log = LoggerFactory.getLogger(KnowledgeRetrievalService.class);

    private final KnowledgeBaseRepository knowledgeBaseRepository;
    private final AiServiceClient aiServiceClient;
    private final int topK;

    // TASK-77b: nhu RagPipeline (duong legacy khi agent chua co rag_config).
    @Value("${app.rag.hardened-context:false}")
    private boolean hardenedContext;

    public KnowledgeRetrievalService(
            KnowledgeBaseRepository knowledgeBaseRepository,
            AiServiceClient aiServiceClient,
            @Value("${app.rag.top-k:4}") int topK) {
        this.knowledgeBaseRepository = knowledgeBaseRepository;
        this.aiServiceClient = aiServiceClient;
        this.topK = topK;
    }

    /** Agent co tai lieu san sang (vector hoac graph) khong; loi DB thi coi nhu khong (chat van chay). */
    public boolean hasDocuments(UUID agentId) {
        try {
            return agentId != null && knowledgeBaseRepository.hasReadyKnowledgeBase(agentId);
        } catch (RuntimeException e) {
            log.warn("RAG hasDocuments failed for agent={}", agentId, e);
            return false;
        }
    }

    public String referenceContextFor(UUID agentId, String question) {
        return ReferenceContext.format(retrieve(agentId, question, null), hardenedContext);
    }

    /** K2a: ung vien hai nhanh cho truy hoi lai, xep hang rieng (chua gop). */
    public record HybridCandidates(List<RetrievedChunk> vector, List<RetrievedChunk> bm25) {
        static final HybridCandidates EMPTY = new HybridCandidates(List.of(), List.of());
    }

    private QueryEmbedding embed(String question) {
        QueryEmbedding query = aiServiceClient.embedQuery(question);
        if (query == null || query.embedding() == null
                || query.embedding().size() != KnowledgeBaseIngestionService.EMBEDDING_DIMENSIONS) {
            throw new IllegalStateException("ai-service returned an invalid query embedding");
        }
        return query;
    }

    /** Use the rewritten query for similarity, but only the user's own words for explicit identifiers. */
    public List<RetrievedChunk> retrieveStructured(UUID agentId, String original, String question, int limit,
            boolean bm25, boolean withContext, StructuredRetrieval options) {
        if (agentId == null || question == null || question.isBlank() || limit <= 0
                || !knowledgeBaseRepository.hasReadyChunks(agentId)) {
            return List.of();
        }
        QueryEmbedding query = embed(question);
        String vector = KnowledgeBaseIngestionService.toVectorLiteral(query.embedding());
        int depth = bm25 ? RagPipeline.BM25_DEPTH : limit;
        List<RetrievedChunk> base = knowledgeBaseRepository.findNearestChunks(agentId, vector, depth);
        if (bm25) {
            List<RetrievedChunk> lexical = List.copyOf(knowledgeBaseRepository.findBm25Chunks(
                    agentId, question, vector, depth, withContext));
            base = RrfFusion.fuseKeepingDistance(base, lexical, limit, true);
        }
        log.info("RAG structured retrieval: agent={} model={} prompt_tokens={}", agentId, query.model(),
                query.promptTokens());
        try {
            return options.rank(original, base, limit, (document, pattern, count) ->
                    knowledgeBaseRepository.findHeadingChunks(agentId, document, pattern, vector, count));
        } catch (RuntimeException e) {
            log.warn("Heading lookup failed for agent={}, retaining original ranking", agentId, e);
            return base;
        }
    }

    /**
     * P0.5C: tim trong MOT tai lieu. {@code documentId} != null = nguoi dung chon ro; null = nhan dien theo ten trong cau
     * hoi goc, {@code null} tra ve nghia la khong nhan dien duoc -> ben goi tim toan kho nhu cu. Cau hoi dem embedding
     * khong con ten tai lieu: ten giup tim dung bai nhung lam lech thu hang trong bai (retrieval-optimization.md).
     * Trong pham vi mot tai lieu chi dung vector, dung nhu cau hinh da do; BM25 van ap cho cau khong khoanh pham vi.
     */
    public List<RetrievedChunk> retrieveInDocument(UUID agentId, UUID documentId, String original, String query, int limit,
            StructuredRetrieval options) {
        if (agentId == null || query == null || query.isBlank() || limit <= 0
                || !knowledgeBaseRepository.hasReadyChunks(agentId)) {
            return null;
        }
        List<DocumentScope.Titles> titles;
        try {
            titles = knowledgeBaseRepository.findDocumentTitles(agentId).stream()
                    .filter(t -> documentId == null || documentId.equals(t.getId()))
                    .map(t -> DocumentScope.Titles.of(t.getId(), t.getFileName(), t.getTitle())).toList();
        } catch (RuntimeException e) {
            if (documentId != null) {
                throw e; // nguoi dung da chon tai lieu: khong am tham tim sang tai lieu khac
            }
            log.warn("RAG document title lookup failed for agent={}, searching all documents", agentId, e);
            return null;
        }
        DocumentScope.Match match = DocumentScope.find(original, titles);
        if (documentId == null && match == null) {
            return null;
        }
        UUID scope = documentId != null ? documentId : match.document();
        // Cau da qua rewrite_query: chi bo ten neu ban viet lai van goi ten tai lieu do.
        DocumentScope.Match inQuery = query.equals(original) ? match : DocumentScope.find(query, titles);
        QueryEmbedding embedding = embed(inQuery == null ? query : inQuery.query());
        String vector = KnowledgeBaseIngestionService.toVectorLiteral(embedding.embedding());
        List<RetrievedChunk> hits = List.copyOf(
                knowledgeBaseRepository.findChunksInDocument(agentId, scope, vector, limit));
        log.info("RAG document scope: agent={} document={} explicit={} chunks={} model={} prompt_tokens={}", agentId, scope,
                documentId != null, hits.size(), embedding.model(), embedding.promptTokens());
        try {
            return options.rank(original, hits, limit, (document, pattern, count) ->
                    knowledgeBaseRepository.findHeadingChunks(agentId, scope, pattern, vector, count));
        } catch (RuntimeException e) {
            log.warn("Heading lookup failed for agent={}, retaining original ranking", agentId, e);
            return hits;
        }
    }

    /**
     * K2a: {@code depth} doan dau cua nhanh vector va cua nhanh BM25, embedding cau hoi MOT lan (dung cho ca khoang cach
     * cosine cua doan chi khop tu khoa). Loi thi nem nhu {@link #retrieve}.
     */
    public HybridCandidates retrieveHybrid(UUID agentId, String question, int depth) {
        return retrieveHybrid(agentId, question, depth, false);
    }

    // K2b: withContext = BM25 tim tren tien to metadata + noi dung (retrieve.params.bm25_metadata). Vector khong doi.
    public HybridCandidates retrieveHybrid(UUID agentId, String question, int depth, boolean withContext) {
        if (agentId == null || question == null || question.isBlank() || depth <= 0) {
            return HybridCandidates.EMPTY;
        }
        try {
            if (!knowledgeBaseRepository.hasReadyChunks(agentId)) {
                return HybridCandidates.EMPTY;
            }
            QueryEmbedding query = embed(question);
            String vector = KnowledgeBaseIngestionService.toVectorLiteral(query.embedding());
            List<RetrievedChunk> dense = knowledgeBaseRepository.findNearestChunks(agentId, vector, depth);
            List<RetrievedChunk> bm25 = List.copyOf(knowledgeBaseRepository.findBm25Chunks(agentId, question, vector, depth,
                    withContext));
            log.info("RAG hybrid retrieval: agent={} vector={} bm25={} bm25_metadata={} model={} prompt_tokens={}",
                    agentId, dense.size(), bm25.size(), withContext, query.model(), query.promptTokens());
            return new HybridCandidates(dense, bm25);
        } catch (RuntimeException e) {
            log.warn("RAG hybrid retrieval failed: agent={}", agentId, e);
            throw new RetrievalUnavailableException("Knowledge base retrieval failed", e);
        }
    }

    // TASK-80: truy hoi top-k doan (topKOverride = rag_config.top_k cua agent, null -> app.rag.top-k).
    // Rong khi khong co tai lieu san sang; loi thi nem RetrievalUnavailableException.
    public List<RetrievedChunk> retrieve(UUID agentId, String question, Integer topKOverride) {
        int k = topKOverride != null ? topKOverride : topK;
        if (agentId == null || question == null || question.isBlank() || k <= 0) {
            return List.of();
        }
        try {
            if (!knowledgeBaseRepository.hasReadyChunks(agentId)) {
                return List.of();
            }
            QueryEmbedding query = embed(question);
            List<RetrievedChunk> chunks = knowledgeBaseRepository.findNearestChunks(
                    agentId, KnowledgeBaseIngestionService.toVectorLiteral(query.embedding()), k);
            // Chi phi embedding cau hoi hien chi ghi log (giong luc nap tai lieu) - xem log-khoa.
            log.info("RAG retrieval: agent={} chunks={} model={} prompt_tokens={} distances={}",
                    agentId, chunks.size(), query.model(), query.promptTokens(),
                    chunks.stream().map(RetrievedChunk::getDistance).toList());
            return chunks;
        } catch (RuntimeException e) {
            log.warn("RAG retrieval failed: agent={}", agentId, e);
            throw new RetrievalUnavailableException("Knowledge base retrieval failed", e);
        }
    }
}
